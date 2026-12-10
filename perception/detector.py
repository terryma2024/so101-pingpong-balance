"""Orange-ball colour detector, the same code in sim and on the real camera.

detect(rgb uint8 (96, 128, 3)) -> float32 [x, y, r, visible]
    x, y     blob centre, -1..1 across the image
    r        sqrt(area / pi) / 10 px (~0.8 with the ball at the blade centre)
    visible  1 if a ball-like blob was found, else 0 (and x = y = r = 0)
"""
from __future__ import annotations

import cv2
import numpy as np

LO, HI = np.array([3, 110, 110], np.uint8), np.array([22, 255, 255], np.uint8)  # HSV, OpenCV units (H 0-180)
KERNEL = np.ones((3, 3), np.uint8)
MIN_AREA, MAX_AREA = 40, 1200  # px; the ball is ~180 px at the blade centre. 40 rejects small orange specks in the background


def _orange_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(cv2.inRange(hsv, LO, HI), cv2.MORPH_OPEN, KERNEL)


def mask(rgb: np.ndarray) -> np.ndarray:
    """Orange pixels, with a 3x3 opening to remove speckle."""
    return _orange_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))


def detect(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    n, labels, st, cen = cv2.connectedComponentsWithStats(_orange_mask(hsv), connectivity=8)
    if n <= 1:
        return np.zeros(4, np.float32)
    a, bw, bh = st[1:, cv2.CC_STAT_AREA], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    # ball-like: size in range, fills its bounding box (a disc fills pi/4), not a long stripe (e.g. the red band on the gripper)
    ok = (a >= MIN_AREA) & (a <= MAX_AREA) & (a / (bw * bh) > 0.45) & (np.maximum(bw, bh) <= 2.5 * np.minimum(bw, bh))
    # Brown wood passes the broad mask. Require a patch of vivid orange inside
    # each candidate, while retaining the full silhouette for radius and centre.
    # The wrist camera sees the real ball redder than the simulated ball.
    red_orange = cv2.inRange(hsv, (3, 150, 110), (12, 255, 255))
    saturated_orange = cv2.inRange(hsv, (3, 205, 120), (22, 255, 255))
    core_pixels = np.bincount(labels[(red_orange | saturated_orange) != 0], minlength=n)[1:]
    ok &= core_pixels >= 0.20 * a
    if not ok.any():
        return np.zeros(4, np.float32)
    k = 1 + int(np.argmax(np.where(ok, a, -1)))  # largest ball-like blob
    area = st[k, cv2.CC_STAT_AREA]
    h, w = rgb.shape[:2]
    cx, cy = cen[k]
    return np.array([(cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2), np.sqrt(area / np.pi) / 10, 1.0], np.float32)


class TrackedOrange:
    """Continue an established ball track across the observed exposure change."""
    def __init__(self):
        self.previous = None

    def __call__(self, rgb):
        result = detect(rgb)
        if not result[3] and self.previous is not None:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            n, labels, st, cen = cv2.connectedComponentsWithStats(_orange_mask(hsv), connectivity=8)
            if n > 1:
                area, w, h = st[1:, 4], st[1:, 2], st[1:, 3]
                bright = cv2.inRange(hsv, (6, 140, 200), (20, 255, 255))
                support = np.bincount(labels[bright != 0], minlength=n)[1:]
                radius = np.sqrt(area / np.pi)
                scale = np.array(rgb.shape[1::-1]) / 2.
                prev_xy = (self.previous[:2] + 1.) * scale
                dist = np.linalg.norm(cen[1:] - prev_xy, axis=1)
                prev_r = 10. * self.previous[2]
                valid = ((area >= MIN_AREA) & (area <= MAX_AREA) & (support >= .60 * area)
                         & (area > .58 * w * h) & (np.maximum(w,h) < 1.65 * np.minimum(w,h))
                         & (radius >= .7 * prev_r) & (radius <= 1.32 * prev_r) & (dist <= .8 * prev_r))
                if valid.any():
                    k = int(np.argmin(np.where(valid, dist, np.inf)))
                    result = np.asarray([*(cen[1+k]/scale-1.), radius[k]/10., 1.], dtype=np.float32)
        # No position extrapolation: every success has a visible orange component.
        self.previous = result.copy() if result[3] else None
        return result
