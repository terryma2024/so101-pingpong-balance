"""Estimate a ball's center and apparent radius from the full-resolution wrist image."""
import cv2
import numpy as np


def sphere_image(bgr, detection):
    """Refine a coarse orange detection using the outer arc, ignoring printed markings."""
    if detection[3] <= 0:
        return None
    height, width = bgr.shape[:2]
    seed = (np.asarray(detection[:2]) + 1) * [width / 2, height / 2] + [2, 2]
    # On this wrist camera all calibrated radii are between 35 and 80 pixels.
    x, y = np.rint(seed).astype(int)
    x0, y0 = max(x - 100, 0), max(y - 100, 0)
    crop = bgr[y0:min(y+101, height), x0:min(x+101, width)]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (1, 85, 55), (29, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    local_seed = seed - [x0, y0]
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    circle = fit_arc(contour, local_seed, cx, cy, radius)
    if circle is None:
        gray = cv2.medianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 5)
        candidates = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=55,
                                      param1=50, param2=25, minRadius=35, maxRadius=80)
        if candidates is not None:
            circle = fit_arc(contour, local_seed, *candidates[0, 0])
    if circle is not None:
        circle[:2] += [x0, y0]
    return circle


def fit_arc(contour, local_seed, cx, cy, radius):
    if not 35 < radius < 80:
        return None
    center = np.array([cx, cy], dtype=float)
    if np.linalg.norm(center - local_seed) > .55 * radius:
        return None
    points = contour[:, 0].astype(float)
    if cv2.contourArea(contour) < .45 * np.pi * radius**2:
        return None
    for tolerance in (3., 2.):
        delta = points - center
        ring = delta[abs(np.linalg.norm(delta, axis=1) - radius) <= tolerance]
        if len(ring) < 24:
            return None
        sectors = np.floor((np.arctan2(ring[:, 1], ring[:, 0]) + np.pi) * 12 / (2*np.pi))
        if len(np.unique(sectors % 12)) < 7:
            return None
        design = np.column_stack([2 * ring, np.ones(len(ring))])
        a, b, c = np.linalg.lstsq(design, (ring**2).sum(axis=1), rcond=None)[0]
        center += [a, b]
        radius = np.sqrt(c + a*a + b*b)
    return np.r_[center, radius]


class SessionBallObserver:
    """The local affine calibration and the physical center from a recorded static release."""

    def __init__(self, calibration, validation):
        if calibration["selected_by_training_points"] != "center":
            raise ValueError("The live projection requires the validated center-pixel affine model")
        self.weights = np.asarray(calibration["models"]["center"]["weights"])
        self.zero = np.asarray(validation["session_zero_model_mm"])
        if self.weights.shape != (3, 2) or self.zero.shape != (2,) or not np.isfinite(self.weights).all() or not np.isfinite(self.zero).all():
            raise ValueError("Invalid wrist camera calibration")

    def observe(self, frame, detection):
        circle = sphere_image(frame, detection)
        if circle is None:
            return np.full(2, np.nan), None
        return np.r_[circle[:2], 1.] @ self.weights - self.zero, circle

    def pixel(self, xy_mm):
        return np.linalg.solve(self.weights[:2].T, np.asarray(xy_mm) + self.zero - self.weights[2])
