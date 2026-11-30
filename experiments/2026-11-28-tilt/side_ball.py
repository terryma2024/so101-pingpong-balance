"""Locate the orange ball in the fixed side-camera tray region. Coordinates are pixels."""

import cv2
import numpy as np


def side_ball(frame):
    hsv = cv2.cvtColor(frame[38:170, 250:495], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 110, 130), (26, 255, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    balls = [c for c in contours if 750 < cv2.contourArea(c) < 2200]
    if len(balls) != 1:
        return np.full(2, np.nan)
    (x, y), radius = cv2.minEnclosingCircle(balls[0])
    return np.array([x + 250.0, y + 38.0]) if 15 < radius < 29 else np.full(2, np.nan)
