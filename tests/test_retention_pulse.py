import unittest

import numpy as np

from sim.retention_env import DATA
from sim.retention_pulse import LOADED_PULSE, PulseEnv


class LoadedPulseTest(unittest.TestCase):
    def setUp(self):
        self.env = PulseEnv()
        self.addCleanup(self.env.close)
        self.options = {
            "group": "nominal",
            "grade_deg": [0, 0],
            "start_mm": [0, 0],
            "velocity_mm_s": [0, 0],
            "hold_counts": [2093, 2315],
            "horizon": 4,
        }
        self.env.reset(seed=4, options=self.options)

    def test_waveform_matches_recording_and_cannot_repeat(self):
        with np.load(DATA / "nov30-middle-visual-real.npz") as record:
            targets = record["pitch_goal"]
            low = np.flatnonzero(targets < 2314)
            np.testing.assert_array_equal(targets[low[0] : low[-1] + 2], LOADED_PULSE)
        applied = []
        for tick in range(len(LOADED_PULSE)):
            self.env.step([0, 1], start_pulse=tick == 0)
            applied.append(self.env.goal[1])
        self.assertEqual(tuple(applied), LOADED_PULSE)
        self.assertEqual(self.env.low_ticks, 9)
        with self.assertRaises(ValueError):
            self.env.step([0, 0], start_pulse=True)
        for _ in range(12):
            self.env.step([0, -1])
            self.assertGreaterEqual(self.env.goal[1], 2314)
        self.assertFalse(self.env.latched_low)

    def test_low_entry_is_reserved_for_waveform_after_launch(self):
        obs, _ = self.env.reset(
            seed=4, options=dict(self.options, hold_counts=[2093, 2312])
        )
        self.assertEqual(self.env.hold_reason, "launch_window")
        self.assertEqual(obs[9], 0)
        self.env.step([1, 1], start_pulse=True)
        self.assertIsNone(self.env.pulse_start)
        self.assertEqual(list(self.env.goal), [2093, 2312])

    def test_dropout_mid_pulse_latches_and_is_scored(self):
        self.env.reset(seed=4, options=dict(self.options, occlusion=(0.10, 0.25)))
        for tick in range(15):
            self.env.step([0, 0], start_pulse=tick == 0)
            if tick == 2:
                latched = self.env.goal.copy()
            if tick > 2:
                np.testing.assert_array_equal(self.env.goal, latched)
        self.assertTrue(self.env.latched_low)
        self.assertEqual(self.env.hold_reason, "missing")
        self.assertGreater(self.env.low_ticks, 9)

    def test_fresh_launch_with_delay_clears_queue_and_pulse(self):
        self.env.reset(seed=4, options=dict(self.options, pitch_delay_ticks=2))
        for tick in range(5):
            self.env.step([0, 0], start_pulse=tick == 0)
        self.assertNotEqual(list(self.env.pitch_queue), [2315, 2315])
        self.env.reset(seed=4, options=dict(self.options, pitch_delay_ticks=2))
        self.assertEqual(list(self.env.pitch_queue), [2315, 2315])
        self.assertIsNone(self.env.pulse_start)
        self.assertFalse(self.env.latched_low)
        self.assertEqual(self.env.low_ticks, 0)


class RobustStartTest(unittest.TestCase):
    def test_high_start_count_vetoes_pulse(self):
        from sim.retention_pulse import ROBUST_START, RobustPulseController

        policy = RobustPulseController(ROBUST_START)
        obs = np.zeros(48, dtype=np.float32)
        obs[3] = 1.0
        obs[7] = (2315 - 2354) / 32
        obs[9] = 1.0
        obs[11] = (2354 - 2344) / 3
        for _ in range(14):
            self.assertEqual(policy.step(obs)[1], 0.0)
        self.assertIsNone(policy.started)

    def test_in_range_count_allows_observed_trigger(self):
        from sim.retention_pulse import ROBUST_START, RobustPulseController

        policy = RobustPulseController(ROBUST_START)
        obs = np.zeros(48, dtype=np.float32)
        obs[3] = 0.2
        obs[7] = (2315 - 2344) / 32
        obs[9] = 1.0
        for _ in range(14):
            policy.step(obs)
        self.assertIsNotNone(policy.started)
