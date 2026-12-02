import unittest

import numpy as np

from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_feedback import INITIAL, Feedback
from sim.retention_pulse import LOADED_PULSE


class EdgePulseTest(unittest.TestCase):
    def actor(self, enabled=True):
        return EdgePulseFeedback(
            {
                "parameters": INITIAL.tolist(),
                "pulse_gate": [10, 0.35, 4, -2],
                "enabled": enabled,
            }
        )

    def obs(self):
        x = np.zeros(48, dtype=np.float32)
        x[:2] = [0.22, 0.18]
        x[2:4] = [25 / 80, 18 / 80]
        x[8] = 0.05
        x[11] = (2348 - 2344) / 3
        x[7] = (2314 - 2348) / 32
        return x

    def test_stages_from_2314_before_triggering_once(self):
        actor = self.actor()
        obs = self.obs()
        self.assertEqual(actor.step(obs)[1], 0.5)
        self.assertIsNone(actor.started)
        obs[7] += 1 / 32
        actor.step(obs)
        self.assertEqual(actor.started, 1)
        for _ in range(20):
            actor.step(obs)
        self.assertEqual(actor.started, 1)

    def test_clearance_and_tracking_are_required_at_trigger(self):
        for i, value in ((0, 0.95), (5, 2 / 12), (3, -0.3)):
            actor = self.actor()
            obs = self.obs()
            obs[7] += 1 / 32
            obs[i] = value
            actor.step(obs)
            self.assertIsNone(actor.started)

    def test_roll_target_is_used_only_for_selected_pulse_ticks(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "enabled": True,
        }
        learned = EdgePulseFeedback(dict(cfg, roll_during_pulse=[-8, 2]))
        parent = EdgePulseFeedback(cfg)
        obs = self.obs()
        obs[7] += 1 / 32
        for tick in range(4):
            original = parent.step(obs)
            actual = learned.step(obs)
            if tick < 2:
                self.assertEqual(actual[0], -1)
            else:
                np.testing.assert_array_equal(actual, original)

    def test_bias_uses_initial_encoder_and_is_applied_once(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "enabled": False,
            "prepared_bias_scale": [0.5, 2],
        }
        actor = EdgePulseFeedback(cfg)
        obs = self.obs()
        obs[4:6] = [-6 / 12, -5 / 12]
        actor.step(obs)
        np.testing.assert_array_equal(actor.brake.p[10:12], [-3, -10])
        obs[4:6] = [1, 1]
        actor.step(obs)
        np.testing.assert_array_equal(actor.brake.p[10:12], [-3, -10])
        self.assertEqual(cfg["parameters"], INITIAL.tolist())
        with self.assertRaisesRegex(ValueError, "prepared wrist bias"):
            EdgePulseFeedback(dict(cfg, prepared_bias_scale=[1]))

    def test_projected_roll_uses_distinct_recent_frames_and_respects_pulse_stage(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "enabled": False,
            "projected_roll": [0.2, 1, 3, 8],
            "roll_during_pulse": [-8, 6],
        }
        actor = EdgePulseFeedback(cfg)
        obs = self.obs()
        obs[6] = 0
        for tick in range(13):
            stamp = (tick // 3) * 0.1
            obs[8] = tick / 30 - stamp
            obs[0] = (10 + stamp * 10) / 40
            obs[9] = 1
            action = actor.step(obs)
            if tick < 12:
                self.assertIsNone(actor.roll_motion)
        np.testing.assert_allclose(actor.roll_motion, [10, 0], atol=1e-3)
        self.assertEqual(action[0], 1)
        actor.started = actor.tick
        self.assertEqual(actor.step(obs)[0], -1)
        with self.assertRaisesRegex(ValueError, "projected-roll"):
            EdgePulseFeedback(dict(cfg, projected_roll=[-0.1, 1, 3, 8]))

    def test_return_brake_requires_fresh_outward_motion_after_waveform(self):
        cfg = {
            "enabled": False,
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
        }
        for phase, age, live, velocity, active in (
            (-1, 0.1, 1, 20, False),
            (0, 0.1, 1, 20, True),
            (1, 0.24, 1, 20, False),
            (1, 0.1, 0, 20, False),
            (1, 0.0, 1, -10, False),
            (5, 0.1, 1, 20, False),
        ):
            parent = EdgePulseFeedback(cfg)
            actor = EdgePulseFeedback(dict(cfg, return_brake=[5, 0.15, 3, -12, 2336]))
            obs = self.obs()
            obs[2:4] = [velocity / 80, 0]
            obs[8:10] = [age, live]
            for control in (actor, parent):
                control.started = 0
                control.tick = len(LOADED_PULSE) + phase
            expected = parent.step(obs)
            np.testing.assert_array_equal(
                actor.step(obs), [-1, 1] if active else expected
            )
        with self.assertRaisesRegex(ValueError, "post-pulse"):
            EdgePulseFeedback(dict(cfg, return_brake=[5, 0.15, 3, -12, 2307]))

    def test_disabled_policy_matches_velocity_brake(self):
        actor = self.actor(False)
        base = Feedback(INITIAL)
        for _ in range(8):
            obs = self.obs()
            np.testing.assert_array_equal(actor.step(obs), base.step(obs))
            self.assertIsNone(actor.started)

    def test_frame_gate_excludes_prerelease_and_repeated_observations(self):
        actor = self.actor()
        actor.require_motion_frames = True
        obs = self.obs()
        obs[7] += 1 / 32
        for tick, stamp in enumerate(
            (-0.08, -0.04, 0.01, 0.01, 0.08, 0.08, 0.08, 0.16)
        ):
            obs[8] = tick / 30 - stamp
            obs[0] = (8 + 12 * stamp) / 40
            actor.step(obs)
            self.assertEqual(actor.started, 7 if tick == 7 else None)
