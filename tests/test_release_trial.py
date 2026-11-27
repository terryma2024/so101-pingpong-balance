import importlib.util
import unittest
import numpy as np

if importlib.util.find_spec("lerobot"):
    from hardware import release_trial


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class ReleaseTrialTest(unittest.TestCase):
    def test_stationary_release_accepts_first_marker_without_optical_center(self):
        trial = release_trial.Trial(stationary=True)
        self.assertTrue(trial.mark(10.))
        self.assertIsNone(trial.center)
        self.assertFalse(trial.mark(11.))
        self.assertEqual(trial.marked, 10.)

    def test_trim_invalidates_previous_center_and_blocks_mark_until_reconfirmed(self):
        trial = release_trial.Trial()
        trial.confirm(10., np.array([1., 2.]))
        trial.trimmed(12.)
        self.assertIsNone(trial.center)
        self.assertFalse(trial.mark(13.))
        trial.confirm(15., np.array([3., 4.]))
        self.assertTrue(trial.mark(16.))
        self.assertFalse(trial.mark(17.))

    def test_center_requires_recent_settled_visible_frames_since_trim(self):
        times = np.arange(24) / 10
        detections = np.tile([0., 0., 1., 1.], (24, 1))
        h = np.eye(3)
        rows = list(zip(times, [None]*24, detections))
        release_trial.center_samples(rows, 2.31, 0., h)
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 2., h)
        detections[-1, 0] = .8
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 0., h)
        detections[-1, 3] = 0.
        with self.assertRaises(ValueError):
            release_trial.center_samples(rows, 2.31, 0., h)
