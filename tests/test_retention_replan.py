import unittest

import numpy as np

from sim.retention_replan import FEATURES, ReleaseDisplacement, VisualReplan


class ReplanTest(unittest.TestCase):
    @staticmethod
    def state(age, x, valid=True, velocity=0):
        obs = np.zeros(16)
        obs[[0, 2, 8, 9]] = [x / 40, velocity / 80, age, valid]
        return obs

    def test_cold_release_uses_two_distinct_post_release_frames(self):
        split = {
            "feature": FEATURES.index("fast_right_mm_s"),
            "threshold": 10,
            "left": {"action": 11},
            "right": {"action": 10},
        }
        ctrl = VisualReplan({"ticks": [2, 2, 8], "tree": split})

        def step(tick, stamp, x, **kwargs):
            return ctrl.apply(
                tick, self.state(tick / 30 - stamp, x, **kwargs), np.array([0.0, 1.0])
            )

        step(0, -0.04, -9)
        step(1, 0.01, 1)
        np.testing.assert_equal(step(2, 0.01, 1), [0, 1])
        step(3, 0.08, 3)
        np.testing.assert_equal(step(4, 0.08, 3), [0.5, 1])
        self.assertAlmostEqual(ctrl.last_view[5], 2 / 0.07)
        step(5, 0.14, 1)
        np.testing.assert_equal(step(6, 0.14, 1), [-0.5, 1])
        np.testing.assert_equal(step(7, 0.14, 1, valid=False), [0, 1])
        np.testing.assert_equal(step(8, 0.19, 2), [0, 1])
        self.assertIsNone(ctrl.last_view)

    def test_stale_or_moving_first_view_and_stale_decision(self):
        for age, v, valid in [(0.21, 0, True), (0.04, 3, True), (0.04, 0, False)]:
            ctrl = VisualReplan({"ticks": [2, 2, 10], "tree": {"action": 1}})
            ctrl.apply(0, self.state(age, 0, valid, v), [0, 0])
            for tick in range(1, 8):
                self.assertEqual(
                    ctrl.apply(tick, self.state(0.01, tick), [0, 0]), [0, 0]
                )
        ctrl = VisualReplan({"ticks": [2, 2, 10], "tree": {"action": 1}})
        for t, stamp in enumerate([0, 0, 0.06, 0.06]):
            ctrl.apply(t, self.state(t / 30 - stamp, t), [0, 0])
        self.assertEqual(ctrl.command, 1)
        self.assertEqual(ctrl.apply(4, self.state(0.21, 4), [0, 0]), [0, 0])
        self.assertIsNone(ctrl.last_view)

    def test_release_displacement_waits_for_a_post_release_frame_and_expires(self):
        cfg = {"right_mm": 0.6, "duration_ticks": 3, "left_right": [0, -1]}
        for velocity, expected in [(0, -1), (15, 0)]:
            ctrl = ReleaseDisplacement(cfg)
            ctrl.apply(0, self.state(0.06, 10, velocity=velocity), [0, 0])
            self.assertEqual(ctrl.apply(1, self.state(0.05, 12), [0, 0]), [0, 0])
            self.assertEqual(ctrl.apply(2, self.state(0.05, 10.5), [0, 0]), [0, 0])
            for tick in (3, 4, 5):
                self.assertEqual(
                    ctrl.apply(tick, self.state(0.05, 10.8), [0, 1]), [expected, 1]
                )
            self.assertEqual(ctrl.apply(6, self.state(0.05, 15), [0, 1]), [0, 1])
        ctrl = ReleaseDisplacement(cfg)
        ctrl.apply(0, self.state(0.06, 10), [0, 0])
        ctrl.apply(1, self.state(0.21, 12), [0, 0])
        self.assertEqual(ctrl.apply(3, self.state(0.05, 14), [0, 0]), [0, 0])
