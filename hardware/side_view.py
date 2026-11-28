"""Capture the fixed side view for inspecting the arm's path before a movement."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from hardware.camera import open_camera
from hardware.release_trial import CAMERAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cam", default=CAMERAS["side"])
    args = parser.parse_args()
    cap = open_camera(args.cam)
    views = []
    next_frame = time.monotonic() + 0.45
    try:
        while len(views) < 3:
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("侧相机未返回图像")
            now = time.monotonic()
            if now >= next_frame:
                stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                cv2.putText(image, stamp, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                views.append(image)
                next_frame = now + 0.4
    finally:
        cap.release()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), np.vstack(views)):
        raise OSError(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
