# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy",
#   "scipy",
#   "opencv-python-headless==5.1.0.95",
# ]
# ///
"""Builds the face regions of the face-gradient DR (FaceRegions.bytes) from MediaPipe's canonical face mesh.

Usage (from the repository root): uv run Models/Face/build_face_regions.py [--work DIR]

The face DR works in the texture (UV) layout of MediaPipe's canonical face model, a frontal unwrap of the 468-vertex face mesh.
Every pixel of a face in the camera image gets its UV coordinate from the landmark mesh (barycentric interpolation inside the
triangle that covers it). This script
 1. downloads canonical_face_model.obj (UVs, 898 triangles) and face_mesh_connections.py (feature contours) at a pinned commit,
 2. divides the face into regions: eyes, brows, nose and mouth are their contours widened by a margin, the remaining skin is
    split into forehead (above the brows), chin (below the lower lip) and the cheeks (left and right of the midline),
 3. stores one signed distance field per region (negative inside, in UV units) at ATLAS x ATLAS texels, plus the inradius of each
    region, the UV of the 478 landmarks and the triangles.
It writes preview images to the work directory: the regions, and the DR field for "Mouth = 1, others 0" at fade 1 and 0.3.

File layout (little endian): "MFR1", int32 regions, vertices, triangles, atlas size; per region: uint8 name length + UTF-8 name;
float32 inradius per region; float32 (u, v) per vertex; uint16 x 3 per triangle; int16 distances [y][x][region] in 1/16384 UV units.
UV here is the atlas space: u to the image right, v downwards, the person faces the viewer (person's left on the right).
"""

import argparse
import ast
import hashlib
import struct
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

COMMIT = "1313d1e34434306e9ec2a6446684924b2e29b637"
BASE = f"https://raw.githubusercontent.com/google-ai-edge/mediapipe/{COMMIT}/mediapipe/"
FILES = {
    "canonical_face_model.obj": (
        "modules/face_geometry/data/canonical_face_model.obj",
        "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
    ),
    "face_mesh_connections.py": (
        "python/solutions/face_mesh_connections.py",
        "cc7171e44d0612db38720cb2fd2516c395992cdd7457efe341543be6f3c22d87",
    ),
}
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "MIRAGE Unity/Assets/Resources/Models/Face/FaceRegions.bytes"

# Order and names must match FaceRegions.RegionNames (C#); names are stored in presets
REGIONS = [
    "Forehead",
    "Left brow",
    "Right brow",
    "Left eye",
    "Right eye",
    "Nose",
    "Left cheek",
    "Right cheek",
    "Mouth",
    "Chin",
]
RASTER = 1024  # working resolution of the region masks
ATLAS = 128  # stored distance field resolution
DISTANCE_SCALE = 16384  # int16 units per UV unit of the stored distances
LANDMARKS = 478
RIGHT_IRIS_CENTRE, LEFT_IRIS_CENTRE = 468, 473
# Margins around the feature contours, as fractions of the distance between the outer eye corners (landmarks 33 and 263)
MARGIN = {"eye": 0.09, "brow": 0.06, "nose": 0.03, "mouth": 0.08}
CHIN_LINE = 0.4  # chin starts this far from the lower lip (landmark 17) to the chin tip (landmark 152)


def download(work: Path) -> dict[str, Path]:
    work.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (path, sha) in FILES.items():
        target = work / name
        if not target.exists():
            urllib.request.urlretrieve(BASE + path, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != sha:
            raise SystemExit(f"FAIL: {target} has SHA-256 {digest}, expected {sha}")
        paths[name] = target
    return paths


def read_obj(path: Path):
    uvs, faces = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "vt":
            uvs.append((float(parts[1]), float(parts[2])))
        elif parts[0] == "f":
            faces.append(
                [tuple(int(i) - 1 for i in p.split("/")[:2]) for p in parts[1:]]
            )
    vertex_uv = np.full((468, 2), np.nan)
    for face in faces:
        for vertex, uv in face:
            if not np.isnan(vertex_uv[vertex, 0]) and not np.allclose(
                vertex_uv[vertex], uvs[uv]
            ):
                raise SystemExit(f"FAIL: vertex {vertex} has several UVs")
            vertex_uv[vertex] = uvs[uv]
    if np.isnan(vertex_uv).any():
        raise SystemExit("FAIL: vertices without UV")
    triangles = np.array([[v for v, _ in face] for face in faces], dtype=np.int64)
    return vertex_uv, triangles


def read_connections(path: Path) -> dict[str, list[tuple[int, int]]]:
    sets = {}
    for node in ast.parse(path.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and node.value.args
        ):
            name = node.targets[0].id
            argument = node.value.args[0]
            if isinstance(argument, ast.List):
                sets[name] = [tuple(edge) for edge in ast.literal_eval(argument)]
    return sets


def paths_of(edges) -> list[list[int]]:
    """Connected components of an edge set as ordered vertex paths (closed loops repeat no vertex)"""
    neighbours: dict[int, list[int]] = {}
    for a, b in edges:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    seen, result = set(), []
    starts = [v for v, n in neighbours.items() if len(n) == 1] + list(neighbours)
    for start in starts:
        if start in seen:
            continue
        path, previous, current = [start], None, start
        seen.add(start)
        while True:
            following = [
                n for n in neighbours[current] if n != previous and n not in seen
            ]
            if not following:
                break
            previous, current = current, following[0]
            path.append(current)
            seen.add(current)
        result.append(path)
    return result


def boundary_loops(triangles) -> list[list[int]]:
    count: dict[tuple[int, int], int] = {}
    for t in triangles:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            count[key] = count.get(key, 0) + 1
    return paths_of([edge for edge, n in count.items() if n == 1])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work", type=Path, default=Path(tempfile.gettempdir()) / "mirage-face-regions"
    )
    args = parser.parse_args()
    paths = download(args.work)
    uv, triangles = read_obj(paths["canonical_face_model.obj"])
    connections = read_connections(paths["face_mesh_connections.py"])

    # Atlas space: v downwards; checked with the forehead (10) above the chin (152) and the person's left eye (263) on the right
    uv = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])
    if not (uv[10, 1] < uv[152, 1] and uv[263, 0] > uv[33, 0]):
        raise SystemExit("FAIL: unexpected UV orientation of the canonical face model")

    # The mesh covers the eyes and the mouth opening; its only boundary is the face oval (36 vertices)
    loops = boundary_loops(triangles)
    if [len(loop) for loop in loops] != [36]:
        raise SystemExit(
            f"FAIL: expected one boundary loop (face oval), found loops of {[len(loop) for loop in loops]}"
        )
    # The 10 iris landmarks (468-477) are not mesh vertices; they get the UV of the centre of their eye contour
    vertex_uv = np.zeros((LANDMARKS, 2))
    vertex_uv[:468] = uv
    eyes = {
        side: paths_of(connections[f"FACEMESH_{side}_EYE"])[0]
        for side in ("LEFT", "RIGHT")
    }
    vertex_uv[RIGHT_IRIS_CENTRE : RIGHT_IRIS_CENTRE + 5] = uv[eyes["RIGHT"]].mean(
        axis=0
    )
    vertex_uv[LEFT_IRIS_CENTRE : LEFT_IRIS_CENTRE + 5] = uv[eyes["LEFT"]].mean(axis=0)
    all_triangles = triangles

    # Raster of the face in atlas space (square, the canonical UVs lie in [0, 1])
    scale = RASTER
    shift = 4  # sub-pixel bits of cv2.fillPoly

    def poly(points, mask=None, value=1):
        mask = np.zeros((RASTER, RASTER), np.uint8) if mask is None else mask
        cv2.fillPoly(
            mask,
            [np.round(np.asarray(points) * scale * (1 << shift)).astype(np.int32)],
            value,
            cv2.LINE_8,
            shift,
        )
        return mask

    face = np.zeros((RASTER, RASTER), np.uint8)
    for t in all_triangles:
        poly(vertex_uv[t], face)
    face = face > 0
    p = vertex_uv * scale  # landmark positions in raster pixels
    eye_span = np.linalg.norm(p[263] - p[33])

    def feature(points, margin):
        mask = poly(points) > 0
        return ndimage.distance_transform_edt(~mask), margin * eye_span

    lips_outer = next(c for c in paths_of(connections["FACEMESH_LIPS"]) if 61 in c)

    def brow(side):
        a, b = paths_of(connections[f"FACEMESH_{side}_EYEBROW"])
        if np.linalg.norm(p[a[-1]] - p[b[-1]]) > np.linalg.norm(p[a[-1]] - p[b[0]]):
            b = b[::-1]
        return a + b[::-1]

    nose_vertices = sorted({v for edge in connections["FACEMESH_NOSE"] for v in edge})
    nose_hull = cv2.convexHull(vertex_uv[nose_vertices].astype(np.float32))[:, 0]
    mouth_points = np.vstack([vertex_uv[lips_outer]])
    features = {
        "Left eye": feature(vertex_uv[eyes["LEFT"]], MARGIN["eye"]),
        "Right eye": feature(vertex_uv[eyes["RIGHT"]], MARGIN["eye"]),
        "Left brow": feature(vertex_uv[brow("LEFT")], MARGIN["brow"]),
        "Right brow": feature(vertex_uv[brow("RIGHT")], MARGIN["brow"]),
        "Nose": feature(nose_hull, MARGIN["nose"]),
        "Mouth": feature(mouth_points, MARGIN["mouth"]),
    }
    labels = np.full((RASTER, RASTER), -1, np.int64)
    best = np.full((RASTER, RASTER), np.inf)
    for name, (distance, margin) in features.items():
        relative = distance / margin
        claim = face & (relative <= 1.0) & (relative < best)
        labels[claim] = REGIONS.index(name)
        best[claim] = relative[claim]

    # Skin: forehead above the line through the brow tops (and between the brows down to the nose bridge), chin below the chin line,
    # cheeks left and right of the midline
    ys, xs = np.mgrid[0:RASTER, 0:RASTER] + 0.5
    brow_tops = [
        p[brow(side)][np.argmin(p[brow(side)][:, 1])] for side in ("RIGHT", "LEFT")
    ]
    (x0, y0), (x1, y1) = brow_tops
    brow_line = y0 + (y1 - y0) * (xs - x0) / (x1 - x0)
    inner_brows = sorted([p[brow("RIGHT")][:, 0].max(), p[brow("LEFT")][:, 0].min()])
    glabella = (xs >= inner_brows[0]) & (xs <= inner_brows[1]) & (ys <= p[168, 1])
    chin_line = p[17, 1] + CHIN_LINE * (p[152, 1] - p[17, 1])
    midline = p[[168, 1, 152], 0].mean()
    skin = face & (labels < 0)
    labels[skin & ((ys <= brow_line) | glabella)] = REGIONS.index("Forehead")
    labels[skin & (labels < 0) & (ys >= chin_line)] = REGIONS.index("Chin")
    rest = skin & (labels < 0)
    left_side = p[263, 0] > midline
    labels[rest & ((xs > midline) == left_side)] = REGIONS.index("Left cheek")
    labels[rest & ((xs > midline) != left_side)] = REGIONS.index("Right cheek")
    for index, name in enumerate(REGIONS):
        if not (labels == index).any():
            raise SystemExit(f"FAIL: region {name} is empty")

    # Signed distance per region in UV units (negative inside), inradius = deepest point of each region
    sdf = np.zeros((len(REGIONS), RASTER, RASTER), np.float32)
    for index in range(len(REGIONS)):
        inside = labels == index
        # Pixel centres: the zero crossing lies on the pixel edges between the region and its surroundings
        outside_distance = ndimage.distance_transform_edt(~inside) - 0.5
        inside_distance = ndimage.distance_transform_edt(inside) - 0.5
        sdf[index] = np.where(inside, -inside_distance, outside_distance) / scale
    inradius = -sdf.reshape(len(REGIONS), -1).min(axis=1)
    atlas = np.stack(
        [cv2.resize(s, (ATLAS, ATLAS), interpolation=cv2.INTER_AREA) for s in sdf],
        axis=-1,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        f.write(b"MFR1")
        f.write(struct.pack("<4i", len(REGIONS), LANDMARKS, len(all_triangles), ATLAS))
        for name in REGIONS:
            encoded = name.encode("utf-8")
            f.write(struct.pack("<B", len(encoded)) + encoded)
        f.write(inradius.astype("<f4").tobytes())
        f.write(vertex_uv.astype("<f4").tobytes())
        f.write(all_triangles.astype("<u2").tobytes())
        f.write(
            np.round(np.clip(atlas, -1.9, 1.9) * DISTANCE_SCALE).astype("<i2").tobytes()
        )
    print(
        f"saved {OUT} ({OUT.stat().st_size / 1e3:.0f} kB): {len(REGIONS)} regions, {len(all_triangles)} triangles, atlas {ATLAS}x{ATLAS}"
    )
    for name, radius in zip(REGIONS, inradius, strict=True):
        print(
            f"  {name:12s} area {np.mean(labels == REGIONS.index(name)) * 100:5.1f}% of the atlas, inradius {radius:.3f}"
        )
    preview(labels, vertex_uv, all_triangles, args.work)
    field_preview(atlas, inradius, args.work)


COLOURS = [
    (180, 120, 60),
    (60, 180, 220),
    (60, 140, 220),
    (60, 200, 60),
    (40, 150, 40),
    (200, 80, 200),
    (90, 90, 230),
    (60, 60, 190),
    (40, 40, 240),
    (200, 200, 60),
]


def preview(labels, vertex_uv, triangles, work: Path):
    image = np.full((RASTER, RASTER, 3), 30, np.uint8)
    for index, colour in enumerate(COLOURS):
        image[labels == index] = colour
    for t in triangles:
        cv2.polylines(
            image,
            [np.round(vertex_uv[t] * RASTER).astype(np.int32)],
            True,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    for index, name in enumerate(REGIONS):
        ys, xs = np.nonzero(labels == index)
        cv2.putText(
            image,
            name,
            (int(xs.mean()) - 40, int(ys.mean())),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    cv2.imwrite(str(work / "face_regions.png"), image)
    print("preview:", work / "face_regions.png")


def evaluate(distances, inradius, values, fade, softness):
    """Python twin of FaceRegions.Evaluate (C#) for one channel; distances (..., regions)"""
    own = np.argmin(distances, axis=-1)
    own_distance = np.take_along_axis(distances, own[..., None], axis=-1)[..., 0]
    others = distances.copy()
    np.put_along_axis(others, own[..., None], np.inf, axis=-1)
    outside = np.maximum(others, 0.0)
    nearest = outside.min(axis=-1)
    weights = np.exp(-(outside - nearest[..., None]) / softness)
    np.put_along_axis(weights, own[..., None], 1.0, axis=-1)
    joint = (weights * values).sum(axis=-1) / weights.sum(axis=-1)
    # Ramp depth: half the gap to the nearest other region's distance, 0 exactly where the owning region changes
    depth = np.maximum(0.0, 0.5 * (others.min(axis=-1) - own_distance))
    u = np.minimum(1.0, depth / inradius[own])
    x = np.minimum(1.0, u / max(0.1, fade))
    ramp = x * (2.0 - x)
    return joint + (values[own] - joint) * ramp


def field_preview(atlas, inradius, work: Path):
    size = 512
    grid = np.stack(
        [
            cv2.resize(atlas[..., r], (size, size), interpolation=cv2.INTER_LINEAR)
            for r in range(atlas.shape[-1])
        ],
        -1,
    )
    values = np.zeros(len(REGIONS))
    values[REGIONS.index("Mouth")] = 1.0
    face = grid.min(axis=-1) <= 1.0 / ATLAS
    for fade in (1.0, 0.3):
        dr = evaluate(grid, inradius, values, fade, 0.02)
        image = np.where(face, np.clip(dr * 255, 0, 255), 40).astype(np.uint8)
        cv2.imwrite(str(work / f"face_field_mouth_fade{fade:.1f}.png"), image)
    print(
        "field previews:",
        work / "face_field_mouth_fade1.0.png",
        work / "face_field_mouth_fade0.3.png",
    )


if __name__ == "__main__":
    main()
