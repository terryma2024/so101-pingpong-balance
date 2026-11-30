"""Compare empty-fan images in the gripper and wrist-camera frames of reference.

The archive stores 0.46 s temporal median grayscale crops, with full-image
origins (218, 28) for side and (289, 17) for wrist. Times are relative to the
first saved side frame in each video. Image shifts use native camera pixels.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def tracked(a, b, rect):
    x, y, right, bottom = rect
    mask = np.zeros_like(a)
    mask[y:bottom, x:right] = 255
    src = cv2.goodFeaturesToTrack(a, 150, .012, 3, mask=mask)
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, src, None)
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, dest, None)
    valid = ok[:, 0].astype(bool) & reverse_ok[:, 0].astype(bool)
    valid &= np.linalg.norm((src - back)[:, 0], axis=1) < .5
    return src[valid, 0], dest[valid, 0]


def horizontal_shift(a, b, y):
    # Average adjacent rows and compare intensity gradients to reduce exposure sensitivity.
    strips = [np.gradient(im[y-6:y+7].mean(axis=0)) for im in (a, b)]
    x = np.arange(8, len(strips[0]) - 8)
    shifts = np.linspace(-5, 5, 201)
    scores = [np.corrcoef(strips[0][x], np.interp(x + d, np.arange(a.shape[1]), strips[1]))[0, 1]
              for d in shifts]
    i = np.argmax(scores)
    return shifts[i], scores[i]


def compare(z, i, j):
    a, b = z["side"][[i, j]]
    src, dst = tracked(a, b, (6, 8, 96, 49))
    fan, moved = tracked(a, b, (74, 60, 210, 113))
    mat, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=.65)
    projected = fan @ mat[:, :2].T + mat[:, 2]
    wrist_a, wrist_b = z["wrist"][[i, j]]
    bands = {"distal": [32, 52, 72, 92], "near_starting_ball_height": [168, 178, 188, 198],
             "near_pad": [305, 315, 325, 335]}
    strips = {name: np.median([horizontal_shift(wrist_a, wrist_b, y-17) for y in ys], axis=0).tolist()
              for name, ys in bands.items()}
    return dict(sessions=z["session"][[i, j]].tolist(), seconds=z["seconds"][[i, j]].tolist(),
                gripper_inliers=int(inliers.sum()), gripper_tracks=len(src), fan_tracks=len(fan),
                fan_shift_px=np.median(moved - fan, axis=0).tolist(),
                fan_residual_after_gripper_similarity_px=np.median(moved - projected, axis=0).tolist(),
                wrist_shift_px_and_correlation=strips)


def main():
    with np.load(ROOT / "nov30-clamp-reference.npz") as z:
        pairs = {"same_setup": [(0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (7, 8)],
                 "restaged_before_touch": [(0, 3), (1, 4), (2, 3)],
                 "across_touch": [(3, 5), (4, 6), (3, 7), (4, 8)]}
        result = {name: [compare(z, i, j) for i, j in cases] for name, cases in pairs.items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
