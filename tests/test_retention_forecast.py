import unittest

import numpy as np

from sim.retention_feedback import INITIAL, Feedback
from sim.retention_forecast import ForecastFeedback


class FrameForecastTest(unittest.TestCase):
    def actor(self, weight, radius=0):
        return ForecastFeedback(
            {
                "parameters": INITIAL,
                "window": 3,
                "shrink": 1.0,
                "forecast_control": [weight, 0.2, radius],
            }
        )

    def test_estimate_uses_distinct_postrelease_frame_times(self):
        actor = self.actor(1.0)
        obs = np.zeros(48, np.float32)
        for tick, stamp in enumerate((-0.1, -0.1, 0.0, 0.0, 0.1, 0.1)):
            obs[8] = tick / 30 - stamp
            obs[:2] = np.array([12.0 * stamp, -32.0 * stamp]) / 40
            actor.step(obs)
        self.assertEqual(len(actor.frames), 2)
        np.testing.assert_allclose(actor.speed, [12, -32], atol=1e-5)

    def test_disabled_predictor_matches_parent_even_when_frame_repeats(self):
        actor = self.actor(0.0, 24)
        parent = Feedback(INITIAL)
        rng = np.random.default_rng(23)
        obs = np.zeros(48, np.float32)
        for tick in range(45):
            obs[:8] = rng.normal(0, 0.3, 8)
            obs[8] = 0.04 + (tick % 3) / 30
            np.testing.assert_array_equal(actor.step(obs), parent.step(obs))

    def test_only_decisively_slowing_central_motion_can_coast(self):
        for offset, expected in ((0.0, True), (30.0, False)):
            actor = self.actor(1.0, 24)
            obs = np.zeros(48, np.float32)
            for tick in range(13):
                t = tick / 30
                obs[0] = (offset + 20 * t - 18 * t * t) / 40
                action = actor.step(obs)
            self.assertEqual(actor.coast, expected)
            if expected:
                np.testing.assert_array_equal(action, [0, 0])
