import unittest

import numpy as np

from sim.retention_replan import (
    FEATURES,
    PositionOpening,
    PreparedReturnGate,
    ReleaseDisplacement,
    VisualReplan,
)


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

    def test_first_view_selects_and_expires_after_eight_ticks(self):
        tree = {
            "feature": 0,
            "threshold": 5,
            "left": {"action": 0},
            "right": {"action": 9},
        }
        for x, selected in [(4, False), (6, True)]:
            ctrl = PositionOpening(tree)
            for tick in range(9):
                result = ctrl.apply(
                    tick, self.state(0.05, x if tick == 0 else -x), [1, -1]
                )
                self.assertEqual(result, [0, 0] if selected and tick < 8 else [1, -1])
        for age, v, valid in [(0.21, 0, True), (0.03, 3, True), (0.03, 0, False)]:
            ctrl = PositionOpening(tree)
            ctrl.apply(0, self.state(age, 8, valid, v), [1, -1])
            self.assertEqual(ctrl.apply(1, self.state(0.02, 8), [1, -1]), [1, -1])
        with self.assertRaises(ValueError):
            PositionOpening(dict(tree, feature=2))

    def test_opening_releases_selected_axis_on_first_later_displacement(self):
        ctrl = PositionOpening({"action": 9}, axes=[1], motion_mm=[0.6, 1.2])
        for tick, age, x, expected in [
            (0, 0.06, 10, 0),
            (1, 0.06, 14, 0),
            (2, 0.03, 10.4, 0),
            (3, 0.04, 11, -1),
            (4, 0.04, 10, -1),
        ]:
            self.assertEqual(
                ctrl.apply(tick, self.state(age, x), [1, -1]), [1, expected]
            )

    def test_prepared_return_gate_uses_motion_and_recovers_original_target(self):
        cfg = {"axes": ["return", "free"], "threshold_mm": 0, "lead_s": 0.25}
        obs = self.state(0.05, -3)
        obs[11] = 8 / 3
        obs[5] = -8 / 12
        g = PreparedReturnGate(cfg)
        self.assertEqual(g.apply(0, obs, [1, 1]), [0, 1])
        obs[2] = -0.2
        obs[6] = 2 / 32
        self.assertEqual(g.apply(1, obs, [1, 1]), [1, 1])
        obs[2] = 0.2
        self.assertEqual(g.apply(2, obs, [1, 1]), [-1, 1])
        for v, pitch, travel in [(0, 0, -8), (4, 8, -8), (0, 8, -2)]:
            first = self.state(0.05, -3, velocity=v)
            first[[11, 5]] = [pitch / 3, travel / 12]
            fresh = PreparedReturnGate(cfg)
            self.assertEqual(fresh.apply(0, first, [1, 1]), [1, 1])
            self.assertEqual(fresh.apply(1, obs, [1, 1]), [1, 1])
