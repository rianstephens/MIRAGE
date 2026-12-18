# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "onnx==1.23.2",
#   "onnxruntime==1.32.0",
#   "opencv-python-headless==5.1.0.95",
#   "numpy",
# ]
# ///
"""Fetches the RTMW-m whole-body pose ONNX model (133 keypoints, 21 per hand) for the MIRAGE hand and foot bones and checks it.

Source: OpenMMLab MMPose, RTMW project, ONNX SDK export rtmw-dw-l-m_simcc-cocktail14_270e-256x192 (Apache-2.0). RTMW: Jiang et al.,
"RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation", arXiv:2407.08634. The model is top-down: it takes one person
crop of 192 x 256 (box centre, 1.25 x the box, aspect 3:4), RGB normalized with the ImageNet mean and std, and returns SimCC
distributions (N, 133, 384) for x and (N, 133, 512) for y at 2 bins per pixel. Keypoints 17-19 are the left big toe, small toe
and heel, 20-22 the right ones, 91-111 the left hand and 112-132 the right hand (COCO-WholeBody order, left/right of the depicted
person).

Usage (from the repository root; uv installs the pinned dependencies):
    uv run Models/Pose/fetch_rtmw_onnx.py [--out PATH] [--work DIR]

Steps:
 1. Downloads the archive, verifies its SHA-256 and extracts end2end.onnx.
 2. Checks the graph (onnx checker, tensor shapes, op list) and copies it to the Unity project.
 3. Runs onnxruntime on the person in test.jpg and on random input; prints the hand and foot ends that MIRAGE computes
    (Skeleton.HandEnd, Skeleton.FootEnd), draws the keypoints to <work>/rtmw_check.png and writes them to <work>/rtmw_reference.json
    for the Unity check (MIRAGE > Validate > Whole-body keypoints).
 4. Runs split_rtmw_convs.py on the copy (split-K of the head's 7x7 convolutions for the Unity GPU backend).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
    "rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip"
)
SHA256 = "a6d08a575c9d8b8da7ce6c13e1c7341047fca35594a6d35de04b739eba51139c"
WIDTH, HEIGHT, PADDING = 192, 256, 1.25
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
FEET, LEFT_HAND, RIGHT_HAND = 17, 91, 112
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO / "MIRAGE Unity/Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx"
)
TEST_IMAGE = REPO / "MIRAGE Unity/Assets/Resources/Videos/test.jpg"


def download(work: Path) -> Path:
    archive = work / Path(URL).name
    if not archive.exists():
        work.mkdir(parents=True, exist_ok=True)
        print("download", URL)
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"FAIL: {archive} has SHA-256 {digest}, expected {SHA256}")
    print(f"ok   sha256 {digest}")
    path = work / "end2end.onnx"
    with zipfile.ZipFile(archive) as z:
        path.write_bytes(z.read("end2end.onnx"))
    return path


def inspect(path: Path):
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)

    def shape(value):
        return [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]

    print(
        "opset:",
        ", ".join(f"{o.domain or 'ai.onnx'} {o.version}" for o in model.opset_import),
    )
    for value in model.graph.input:
        print("input:", value.name, shape(value))
    for value in model.graph.output:
        print("output:", value.name, shape(value))
    print("ops:", " ".join(sorted({node.op_type for node in model.graph.node})))


def crop(image, box):
    """Affine crop of a person box like TopDownGetBboxCenterScale + TopDownAffine (no rotation). Returns crop and inverse map."""
    import cv2

    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * PADDING, (y1 - y0) * PADDING
    if w * HEIGHT > h * WIDTH:
        h = w * HEIGHT / WIDTH
    else:
        w = h * WIDTH / HEIGHT
    scale = WIDTH / w
    m = np.array(
        [[scale, 0, WIDTH / 2 - scale * cx], [0, scale, HEIGHT / 2 - scale * cy]],
        np.float32,
    )
    out = cv2.warpAffine(image, m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    return out, (cx, cy, w)


def hand_end(points, scores, wrist, threshold=0.3):
    """Hand bone end (Skeleton.HandEnd): wrist + 2 (confidence-weighted centroid of the hand points 1-20 - wrist)."""
    w = np.where(scores[1:] >= threshold, scores[1:], 0)
    if w.sum() <= 0:
        return None
    centroid = (points[1:] * w[:, None]).sum(0) / w.sum()
    return wrist + 2 * (centroid - wrist)


def foot_end(points, scores, threshold=0.3):
    """Foot bone end (Skeleton.FootEnd): confidence-weighted mean of the big and small toe."""
    w = np.where(scores[:2] >= threshold, scores[:2], 0)
    if w.sum() <= 0:
        return None
    return (points[:2] * w[:, None]).sum(0) / w.sum()


def check(path: Path, work: Path):
    import cv2
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def run(rgb):
        x = ((rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        sx, sy = session.run(None, {name: x})
        px, py = sx[0].argmax(-1) / 2.0, sy[0].argmax(-1) / 2.0
        score = np.minimum(sx[0].max(-1), sy[0].max(-1))
        return np.stack([px, py], -1), score

    _, random_score = run(np.random.default_rng(0).integers(0, 256, (HEIGHT, WIDTH, 3)))
    image = cv2.cvtColor(cv2.imread(str(TEST_IMAGE)), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    patch, (cx, cy, cw) = crop(image, (0, 0, w, h))
    points, score = run(patch)
    s = cw / WIDTH
    image_points = np.stack(
        [(points[:, 0] - WIDTH / 2) * s + cx, (points[:, 1] - HEIGHT / 2) * s + cy], -1
    )
    view = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # Keypoints used by MIRAGE in WholeBodyRunner order: 6 foot points (17-22), then 42 hand points (91-132)
    used = np.r_[FEET : FEET + 6, LEFT_HAND : RIGHT_HAND + 21]
    ok = bool(np.isfinite(points).all()) and float(random_score[used].mean()) < float(
        score[used].mean()
    )
    ends = []
    limbs = (
        ("left hand", LEFT_HAND, 21, 9),
        ("right hand", RIGHT_HAND, 21, 10),
        ("left foot", FEET, 3, 15),
        ("right foot", FEET + 3, 3, 16),
    )
    for label, first, count, joint in limbs:
        lp, ls = image_points[first : first + count], score[first : first + count]
        end = hand_end(lp, ls, image_points[joint]) if count == 21 else foot_end(lp, ls)
        print(
            f"{label}: mean score {float(ls.mean()):.3f} (random input {float(random_score[first : first + count].mean()):.3f}), "
            f"joint {image_points[joint].round(1)}, end {None if end is None else end.round(1)}"
        )
        ends.append(
            [
                *image_points[joint].round(3).tolist(),
                *(end.round(3).tolist() if end is not None else [0.0, 0.0]),
            ]
        )
        for x, y in lp.astype(int):
            cv2.circle(
                view,
                (int(x), int(y)),
                2,
                (0, 255, 0) if "left" in label else (255, 0, 0),
                -1,
            )
        if end is not None:
            cv2.line(
                view,
                tuple(image_points[joint].astype(int)),
                tuple(end.astype(int)),
                (0, 0, 255),
                2,
            )
    # Reference for the Unity check (WholeBodyGpuValidation), image pixels of the whole-image box:
    # per limb (left hand, right hand, left foot, right foot) the body joint x, y and the bone end; the 48 used keypoints x, y, score
    reference = {
        "box": [0, 0, w, h],
        "ends": ends,
        "points": np.concatenate([image_points[used], score[used, None]], 1)
        .round(3)
        .tolist(),
    }
    (work / "rtmw_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    print("reference for Unity:", work / "rtmw_reference.json")
    picture = work / "rtmw_check.png"
    cv2.imwrite(str(picture), view)
    print("hand and foot keypoints drawn:", picture)
    if not ok:
        raise SystemExit(
            "FAIL: the model output is not finite or does not separate the person from random input"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="where to copy the ONNX file"
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=Path(tempfile.gettempdir()) / "mirage-rtmw",
        help="download and check directory (keep it apart from source code)",
    )
    args = parser.parse_args()
    path = download(args.work)
    inspect(path)
    check(path, args.work)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, args.out)
    print(f"PASS: copied to {args.out}")
    # The head's 7x7 convolutions are split over their input channels for the Unity GPU backend (same output, 2.5 ms faster)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("split_rtmw_convs.py")),
            "--model",
            str(args.out),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
