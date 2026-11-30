"""Locate the orange ball in the fixed side-camera tray region. Coordinates are pixels."""

import cv2
import numpy as np


def upper_arc(shape, contour):
    """Fit the top of the sphere when its lower outline merges with a shadow."""
    component = cv2.drawContours(np.zeros(shape, dtype=np.uint8), [contour], 0, 255, -1)
    x = np.where(component.any(axis=0))[0]
    y = np.argmax(component[:, x], axis=0)
    keep = y < y.min()+14
    x, y = x[keep], y[keep]
    for _ in range(2):
        if len(x) < 16 or np.ptp(x) < 16:
            return None
        design = np.column_stack([2*x, 2*y, np.ones(len(x))])
        cx, cy, c = np.linalg.lstsq(design, x*x+y*y, rcond=None)[0]
        radius = np.sqrt(max(0., c+cx*cx+cy*cy))
        keep = abs(np.hypot(x-cx, y-cy)-radius) < 1.2
        x, y = x[keep], y[keep]
    if len(x) < 16 or not 17 < radius < 30:
        return None
    return np.array([cx, cy])


def side_ball(frame):
    hsv = cv2.cvtColor(frame[38:170, 250:495], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 110, 130), (26, 255, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    balls = [c for c in contours if 750 < cv2.contourArea(c) < 2200]
    if len(balls) == 1:
        (x, y), radius = cv2.minEnclosingCircle(balls[0])
        if 15 < radius < 29:
            return np.array([x+250., y+38.])
    candidates = [upper_arc(mask.shape, c) for c in contours if 850 < cv2.contourArea(c) < 2600]
    centers = [c for c in candidates if c is not None]
    return centers[0] + [250, 38] if len(centers) == 1 else np.full(2, np.nan)
