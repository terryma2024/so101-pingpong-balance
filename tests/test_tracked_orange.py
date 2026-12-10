import unittest

import cv2
import numpy as np

from perception.detector import TrackedOrange, detect


def frame(hsv=(15, 165, 252), x=64, radius=11, shape='ball'):
    im = np.zeros((96, 128, 3), np.uint8)
    if shape == 'ball':
        cv2.circle(im,(x,45),radius,hsv,-1)
    else:
        cv2.rectangle(im,(x-radius,40),(x+radius,49),hsv,-1)
    return cv2.cvtColor(im, cv2.COLOR_HSV2RGB)


class TrackedOrangeTests(unittest.TestCase):
    def test_bright_ball_requires_preceding_detection_and_matching_geometry(self):
        tracker = TrackedOrange()
        self.assertFalse(detect(frame())[3])
        self.assertFalse(tracker(frame())[3])
        self.assertTrue(tracker(frame(hsv=(10,225,225)))[3])
        self.assertTrue(tracker(frame(x=67))[3])
        self.assertFalse(tracker(frame(x=99))[3])
        self.assertFalse(tracker(frame(x=67))[3])

    def test_shadowed_wood_and_rectangular_highlights_do_not_continue_track(self):
        for candidate in (frame(hsv=(15,165,133)),frame(shape='stripe')):
            tracker=TrackedOrange()
            self.assertTrue(tracker(frame(hsv=(10,225,225)))[3])
            self.assertFalse(tracker(candidate)[3])
