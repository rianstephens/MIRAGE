"""Extract evenly spaced frames of a test video as PNG for Mirage.Validation.DetectionValidation.

Usage: uvx --with opencv-python-headless python Models/YOLO/extract_test_frames.py [video] [count]
Default video: MIRAGE Unity/Assets/Resources/Videos/taiChi.mp4, 6 frames, written to %TEMP%/mirage-detect/frame_<i>.png.
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    video = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else root / "MIRAGE Unity/Assets/Resources/Videos/taiChi.mp4"
    )
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    out = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "mirage-detect"
    out.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(count):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / count))
        ok, frame = capture.read()
        if not ok:
            sys.exit(f"could not read frame {i} of {video.name}")
        cv2.imwrite(str(out / f"frame_{i}.png"), frame)
    print(f"{count} frames of {video.name} ({total} frames) in {out}")


if __name__ == "__main__":
    main()
