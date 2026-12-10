"""Localize the visible arc of the 40 mm ball in the full-size BGR wrist frame."""
import cv2
import numpy as np


# Use exactly the same deterministic consensus hypotheses in replay and on the arm.
TRIPLES = np.random.default_rng(847).integers(96, size=(3, 180))


def project_features(circle):
    x, y, radius = circle
    return np.array([x - 320., y - 240., 50.]) / radius


def sphere_pixels(frame, detection):
    missing = np.full(3, np.nan)
    if not detection[3] or frame.shape[:2] != (480,640):
        return missing
    guess = (detection[:2] + 1.) * [320., 240.]
    radius_guess = detection[2] * 50.
    reach = round(radius_guess * 1.8)
    x, y = np.rint(guess).astype(int)
    left, top = max(0, x - reach), max(0, y - reach)
    roi = frame[top:y + reach + 1, left:x + reach + 1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # A hand touching the ball can join its orange silhouette. If the outer
    # contour cannot support a circle, try the brighter ball surface alone.
    for lower in ((3, 104, 100), (3, 125, 150)):
        mask = cv2.inRange(hsv, lower, (25, 255, 255))
        circle = _fit_arc(mask, left, top, guess, radius_guess)
        if circle is not None:
            return circle
    return missing


def _fit_arc(mask, left, top, guess, radius_guess):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or len(contour) < 24:
        return None
    points = contour[:,0].astype(float) + [left, top]
    samples = points[np.linspace(0, len(points)-1, 96).astype(int)]
    a,b,c = samples[TRIPLES]
    ab, ac = b-a, c-a
    cross = 2 * (ab[:,0]*ac[:,1] - ab[:,1]*ac[:,0])
    valid = abs(cross) > 20
    cross[~valid] = 1.
    ab2, ac2 = (ab*ab).sum(axis=1), (ac*ac).sum(axis=1)
    centers = a + np.column_stack((ab2*ac[:,1]-ac2*ab[:,1], ac2*ab[:,0]-ab2*ac[:,0])) / cross[:,None]
    radii = np.linalg.norm(centers-a, axis=1)
    valid &= ((radii > .76*radius_guess) & (radii < 1.55*radius_guess)
              & (np.linalg.norm(centers-guess, axis=1) < .6*radius_guess))
    if not valid.any():
        return None
    centers, radii = centers[valid], radii[valid]
    residual = abs(np.linalg.norm(centers[:,None]-samples, axis=2) - radii[:,None])
    score = np.maximum(0., 1. - (residual / 2.3)**2).sum(axis=1)
    index = np.argmax(score)
    if score[index] < 24:
        return None
    center, radius = centers[index], radii[index]
    for _ in range(3):
        delta = points - center
        distance = np.linalg.norm(delta, axis=1)
        inliers = abs(distance-radius) < 2.5
        if inliers.sum() < 12:
            return None
        design = np.c_[delta[inliers] / distance[inliers,None], np.ones(inliers.sum())]
        update = np.linalg.lstsq(design, distance[inliers]-radius, rcond=None)[0]
        center, radius = center + update[:2], radius + update[2]
    if not .72*radius_guess <= radius <= 1.6*radius_guess:
        return None
    return np.r_[center, radius]


class SpherePosition:
    """Bridge a fragmented ball outline with its concurrently visible orange component."""
    def __init__(self):
        self.anchor = None
        self.source = 'missing'

    def update(self, circle_mm, centroid_mm, detection, frame_s):
        centroid_mm = np.asarray(centroid_mm)
        visible = detection[3] and np.isfinite(centroid_mm).all()
        if visible and circle_mm is not None and np.isfinite(circle_mm).all():
            self.anchor = (frame_s, np.asarray(circle_mm).copy(), centroid_mm.copy(), detection[2])
            self.source = 'arc'
            return circle_mm
        if visible and self.anchor is not None:
            stamp, position, center, radius = self.anchor
            shift = centroid_mm - center
            if (0 <= frame_s - stamp <= .40 and np.linalg.norm(shift) <= 12.
                    and .85*radius <= detection[2] <= 1.15*radius):
                self.source = 'visible_centroid'
                return position + shift
        self.source = 'missing'
        return np.full(2,np.nan)
