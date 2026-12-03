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


class SequenceDecisionTest(unittest.TestCase):
    @staticmethod
    def policy(pitch, decision_ticks=None, opening=None):
        from sim.retention_pulse import LAUNCH_START
        from sim.retention_sequence import FEATURES, OpeningPolicy, SequencePolicy

        bias = np.zeros(8)
        bias[1] = bias[4 + pitch] = 3.0
        config = {
            "base_gains": LAUNCH_START,
            "layers": [
                (np.zeros((2, FEATURES)), np.zeros(2)),
                (np.zeros((8, 2)), bias),
            ],
        }
        if decision_ticks is not None:
            config["decision_ticks"] = decision_ticks
        if opening is not None:
            return OpeningPolicy(
                {"parent": config, "trees": [{"action": a} for a in opening]}
            )
        return SequencePolicy(config)

    def test_opening_choice_uses_the_common_prefix_before_requesting_pitch(self):
        schedule = (0, 3, 5, 6)
        parent = self.policy(1, schedule)
        branches = [
            self.policy(1, schedule, branch) for branch in ((0, 1), (1, 0), (1, 1))
        ]
        obs = np.zeros(48, dtype=np.float32)
        obs[7], obs[9] = (2315 - 2344) / 32, 1.0
        for tick in range(7):
            baseline = parent.step(obs)
            unchanged, late_network, late_pulse = [p.step(obs) for p in branches]
            np.testing.assert_array_equal(unchanged, baseline)
            if tick < 5:
                np.testing.assert_array_equal(late_network, late_pulse)
        self.assertIsNone(branches[0].opening_inputs[1])
        self.assertEqual(branches[1].opening_inputs[1], branches[2].opening_inputs[1])
        self.assertIsNone(branches[1].started)
        self.assertEqual(branches[2].started, 5)

    def test_checkpoint_controls_first_tick_after_wait(self):
        from sim.retention_sequence import DECISIONS

        obs = np.zeros(48, dtype=np.float32)
        obs[7], obs[9] = (2315 - 2344) / 32, 1.0
        for schedule, expected in ((DECISIONS, 6), (sorted((*DECISIONS, 5)), 5)):
            policy = self.policy(1, schedule)
            for tick in range(7):
                policy.step(obs, choice=(1, 1 if tick < 5 else 2))
            self.assertEqual(policy.started, expected)

    def test_stage_waits_and_learned_trigger_uses_real_predecessor(self):
        policy = self.policy(2)
        obs = np.zeros(48, dtype=np.float32)
        obs[7] = (2319 - 2344) / 32
        obs[9] = 1.0
        first = policy.step(obs)
        self.assertEqual(tuple(first), (0.5, -1.0))
        self.assertIsNone(policy.started)
        obs[7] = (2315 - 2344) / 32
        policy.step(obs)
        self.assertEqual(policy.started, 1)
        # The same policy must refuse at an incompatible initial encoder position.
        policy = self.policy(2)
        obs[7] = (2315 - 2354) / 32
        obs[11] = (2354 - 2344) / 3
        for _ in range(15):
            self.assertEqual(policy.step(obs)[1], 0)
        self.assertIsNone(policy.started)

    def test_hold_option_suppresses_feedback_trigger(self):
        policy = self.policy(1)
        obs = np.zeros(48, dtype=np.float32)
        obs[3], obs[7], obs[9] = 0.3, (2315 - 2344) / 32, 1.0
        for _ in range(20):
            policy.step(obs)
        self.assertIsNone(policy.started)


class OutwardPulseTest(unittest.TestCase):
    def test_camera_trigger_requires_fresh_outward_motion_at_the_staged_pitch(self):
        from sim.retention_pulse import ROBUST_START
        from sim.retention_rolling_window import OutwardPulseController

        config = {
            "base": ROBUST_START,
            "weights": np.zeros(14),
            "outward_pulse_min_mm_s": 4.0,
            "outward_pulse_start_pitch_counts": [2344],
        }
        for age, radial, pitch_goal, expected in (
            (0.05, 12, 2315, True),
            (0.17, 12, 2315, False),
            (0.05, -12, 2315, False),
            (0.05, 12, 2316, False),
        ):
            with self.subTest(age=age, radial=radial, pitch_goal=pitch_goal):
                policy = OutwardPulseController(config)
                obs = np.zeros(48, dtype=np.float32)
                obs[7:10] = [(2315 - 2344) / 32, 0.05, 1]
                for _ in range(32):
                    policy.step(obs)
                self.assertIsNone(policy.started)
                obs[[0, 2, 7, 8]] = [5 / 40, radial / 80, (pitch_goal - 2344) / 32, age]
                policy.step(obs)
                self.assertEqual(policy.started is not None, expected)

    def test_uncalibrated_pose_uses_incumbent_with_original_observations(self):
        from sim.retention_pulse import ROBUST_START
        from sim.retention_rolling_window import (
            OutwardPulseController,
            RollingController,
        )

        original = {"base": ROBUST_START, "weights": np.ones(14)}
        candidate = OutwardPulseController(
            dict(
                original,
                motion_reference_mm=[6, -12],
                motion_reference_start_pitch_counts=[2354, 2356],
                outward_pulse_min_mm_s=4.0,
                outward_pulse_start_pitch_counts=[2344],
            )
        )
        ref = RollingController(original)
        obs = np.zeros(48, dtype=np.float32)
        obs[[3, 7, 8, 9, 11]] = [0.3, (2315 - 2348) / 32, 0.05, 1, (2348 - 2344) / 3]
        for t in range(60):
            obs[0] = 0.3 * np.sin(t * 0.2)
            raw = obs.copy()
            np.testing.assert_allclose(candidate.step(obs), ref.step(obs))
            np.testing.assert_array_equal(obs, raw)
            self.assertEqual(candidate.started, ref.started)
