# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "onnx==1.23.2",
#   "onnxruntime==1.32.0",
#   "opencv-python-headless==5.1.0.95",
#   "numpy",
# ]
# ///
"""Fetches the MediaPipe Face Landmarker ONNX model (478 3D landmarks incl. irises) for MIRAGE and checks it.

Source: yakhyo/mediapipe-face-mesh-onnx, release "weights" (Apache-2.0). The ONNX graph is a PyTorch port of Google's
face_landmarks_detector.tflite (Face Landmarker, float16 weights read as float32); the repository reports 6e-4 px
agreement with the TFLite model.

Usage (from the repository root; uv installs the pinned dependencies):
    uv run Models/Face/fetch_face_onnx.py [--out PATH] [--work DIR]

Steps:
 1. Downloads face_landmarker_Nx3x256x256.onnx and verifies its SHA-256.
 2. Checks the graph (onnx checker, tensor shapes, op list) and copies it to the Unity project.
 3. Runs onnxruntime on the face in test.jpg and on random input; draws the landmarks to <work>/face_check.png.
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_landmarker_Nx3x256x256.onnx"
SHA256 = "111795f8703cdeb6d0c68a9f3cc966a0f23f8786bb00f4577a11f461fc4276ac"
SIZE = 256
LANDMARKS = 478
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "MIRAGE Unity/Assets/Resources/Models/Face/face_landmarker_Nx3x256x256.onnx"
TEST_IMAGE = REPO / "MIRAGE Unity/Assets/Resources/Videos/test.jpg"
# Face in test.jpg (412 x 612): square around the head with a margin, like MediaPipe's face ROI (1.5x the face box)
TEST_BOX = (88, 22, 192, 126)


def download(work: Path) -> Path:
    path = work / Path(URL).name
    if not path.exists():
        work.mkdir(parents=True, exist_ok=True)
        print("download", URL)
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"FAIL: {path} has SHA-256 {digest}, expected {SHA256}")
    print(f"ok   sha256 {digest}")
    return path


def inspect(path: Path):
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)

    def shape(value):
        return [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]

    print("opset:", ", ".join(f"{o.domain or 'ai.onnx'} {o.version}" for o in model.opset_import))
    for value in model.graph.input:
        print("input:", value.name, shape(value))
    for value in model.graph.output:
        print("output:", value.name, shape(value))
    print("ops:", " ".join(sorted({node.op_type for node in model.graph.node})))
    print("initializer types:", " ".join(sorted({onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer})))


def check(path: Path, work: Path):
    import cv2
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def run(rgb01):  # (H, W, 3) RGB in [0, 1] -> landmarks (478, 3) in input pixels, presence probability
        landmarks, logit = session.run(None, {name: rgb01.transpose(2, 0, 1)[None].astype(np.float32)})
        return landmarks.reshape(LANDMARKS, 3), float(1.0 / (1.0 + np.exp(-float(np.ravel(logit)[0]))))

    _, random_score = run(np.random.default_rng(0).random((SIZE, SIZE, 3)))
    image = cv2.cvtColor(cv2.imread(str(TEST_IMAGE)), cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = TEST_BOX
    crop = cv2.resize(image[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    landmarks, face_score = run(crop / 255.0)

    inside = float(np.mean((landmarks[:, :2] >= 0) & (landmarks[:, :2] < SIZE)))
    eyes = np.linalg.norm(landmarks[473, :2] - landmarks[468, :2])  # iris centres (right, left)
    finite = bool(np.isfinite(landmarks).all())
    ok = finite and face_score > 0.5 and random_score < 0.5 and inside == 1.0 and eyes > 0.15 * SIZE
    print(
        f"{'ok  ' if ok else 'FAIL'} face in test.jpg: presence {face_score:.4f} (random input {random_score:.4f}), "
        f"{inside:.0%} of landmarks inside the crop, iris distance {eyes:.1f} px of {SIZE}"
    )

    view = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (2 * SIZE, 2 * SIZE))
    for i, (x, y) in enumerate(np.rint(2 * landmarks[:, :2]).astype(int)):
        color = (0, 0, 255) if i >= 468 else (0, 255, 0)  # 468..477: irises
        cv2.circle(view, (int(x), int(y)), 2, color, -1)
    picture = work / "face_check.png"
    cv2.imwrite(str(picture), view)
    print("landmarks drawn:", picture)
    if not ok:
        raise SystemExit("FAIL: the model does not find the face in test.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to copy the ONNX file")
    parser.add_argument(
        "--work",
        type=Path,
        default=Path(tempfile.gettempdir()) / "mirage-face-onnx",
        help="download and check directory (keep it apart from source code)",
    )
    args = parser.parse_args()
    path = download(args.work)
    inspect(path)
    check(path, args.work)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, args.out)
    print(f"PASS: copied to {args.out}")


if __name__ == "__main__":
    main()
