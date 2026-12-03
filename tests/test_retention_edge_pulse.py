import unittest

import numpy as np

from sim.retention_edge_pulse import EdgePulseFeedback, GuardApproach
from sim.retention_feedback import INITIAL, Feedback
from sim.retention_pulse import LOADED_PULSE
from sim.retention_wrist_response import STROKES, WristResponse


class EdgePulseTest(unittest.TestCase):
    def test_pitch_rise_limit_applies_after_the_cold_opening(self):
        cfg = {
            "enabled": False,
            "pulse_gate": [10, 0.35, 4, -2],
            "parameters": INITIAL.tolist(),
            "position_opening": {"action": 5},
            "ordinary_pitch_rise_limit": 12,
        }
        for gap, expected in [(10, 1), (11, 0.5), (12, 0), (13, -0.5)]:
            obs = np.zeros(48)
            obs[7], obs[9], obs[11] = gap / 32, 1, (2316 - 2344) / 3
            actor = EdgePulseFeedback(cfg)
            np.testing.assert_equal(actor.step(obs), [1, expected])
        with self.assertRaises(ValueError):
            EdgePulseFeedback(dict(cfg, ordinary_pitch_rise_limit=13))

    def test_leftward_entry_keeps_original_brake_on_each_tick(self):
        base = {
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "parameters": INITIAL.tolist(),
        }
        config = dict(
            base,
            leftward_entry_brake=True,
            wrist_response={
                "ticks": [1, 5],
                "first": {"action": 1},
                "second": [{"action": 1} for _ in STROKES],
            },
        )
        for vx, age, admit in (
            (-20, 0.05, True),
            (-1, 0.05, False),
            (-20, 0.22, False),
            (20, 0.05, False),
        ):
            actor = EdgePulseFeedback(config)
            old = EdgePulseFeedback(base)
            obs = self.obs()
            obs[2] = vx / 80
            obs[8:10] = [age, 1]
            for tick in range(3):
                if tick:
                    obs[2], obs[8] = 25 / 80, 0.05
                a, b = actor.step(obs), old.step(obs)
                self.assertEqual(actor.entry_brake, admit)
                if admit:
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(actor.started, old.started)
        with self.assertRaisesRegex(TypeError, "leftward entry"):
            EdgePulseFeedback(dict(config, leftward_entry_brake=1))

    def test_ready_entry_releases_pitch_hold_but_waits_for_guarded_motion_frames(self):
        cfg = {
            "enabled": True,
            "pulse_gate": [10, 0.32, 8, 0],
            "parameters": INITIAL.tolist(),
            "prefer_ready_pulse": True,
            "require_motion_frames": True,
            "ordinary_axis_hold": {
                "axis": "pitch",
                "ticks": 22,
                "coordinate": "right",
                "min_mm": -100,
                "max_mm": 100,
            },
        }
        obs = self.obs()
        obs[:4] = [0, 0, 20 / 80, 15 / 80]
        obs[8:10] = [0, 1]
        actor = EdgePulseFeedback(cfg)
        self.assertTrue(actor.ready_pulse_entry(obs))
        actor.step(obs)
        self.assertTrue(actor.pulse_entry)
        self.assertIsNone(actor.started)
        for j, value in (
            (2, -0.4),
            (3, 0),
            (0, 1),
            (8, 0.22),
            (5, -10 / 12),
            (7, -25 / 32),
        ):
            changed = obs.copy()
            changed[j] = value
            self.assertFalse(actor.ready_pulse_entry(changed))
        fresh = EdgePulseFeedback(cfg)
        obs[2] = 0
        fresh.step(obs)
        obs[2] = 20 / 80
        fresh.step(obs)
        self.assertFalse(fresh.pulse_entry)
        with self.assertRaisesRegex(TypeError, "pulse entry preference"):
            EdgePulseFeedback(dict(cfg, prefer_ready_pulse="false"))

    def test_directional_entry_is_decided_only_from_first_fresh_rightward_velocity(
        self,
    ):
        old = {
            "ticks": [1, 3],
            "first": {"action": 2},
            "second": [{"action": 2} for _ in STROKES],
        }
        right = dict(
            old,
            first={"action": 1},
            second=[{"action": 1} for _ in STROKES],
            entry_speed_mm_s=5,
        )
        cfg = {
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "parameters": INITIAL.tolist(),
            "wrist_response": old,
            "rightward_wrist_response": right,
        }
        for vx, age, expected in (
            (20, 0.05, 1),
            (-20, 0.05, -1),
            (0, 0.05, -1),
            (20, 0.21, -1),
        ):
            actor = EdgePulseFeedback(cfg)
            obs = np.zeros(48, dtype=np.float32)
            obs[2] = vx / 80
            obs[8:10] = [age, 1]
            actor.step(obs)
            obs[2], obs[8] = 25 / 80, 0.05
            self.assertEqual(actor.step(obs)[0], expected)

    def test_roll_stage_targets_measured_travel_with_directional_slack(self):
        for direction, encoder_delta, expected in ((1, 1, 10), (2, -1, -12)):
            cfg = {
                "ticks": [2, 12],
                "first": {"action": 0},
                "second": [{"action": direction} for _ in STROKES],
                "roll_travel_counts": 4,
            }
            actor = WristResponse(cfg)
            obs = np.zeros(48, dtype=np.float32)
            obs[9] = 1
            actor.apply(0, obs, np.zeros(2))
            obs[4] = encoder_delta / 12
            action = actor.apply(2, obs, np.zeros(2))
            self.assertEqual(action[0], np.sign(expected))
            obs[6] = expected / 32
            self.assertEqual(actor.apply(3, obs, np.ones(2))[0], 0)
            self.assertEqual(actor.apply(12, obs, np.ones(2))[0], 1)
        with self.assertRaisesRegex(ValueError, "stage roll travel"):
            WristResponse(dict(cfg, roll_travel_counts=-1))

    def test_pitch_interception_needs_two_distinct_frames_and_an_approaching_ball(self):
        cfg = {
            "enabled": True,
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "pitch_intercept": [0.4, 8, 6],
        }
        for y, expected in ((-4, 1), (4, 0), (-0.8, 0)):
            actor = EdgePulseFeedback(cfg)
            obs = np.zeros(48, dtype=np.float32)
            obs[9] = 1
            obs[7] = -10 / 32
            self.assertEqual(actor.step(obs)[1], 0)
            obs[8] = 1 / 30
            self.assertEqual(actor.step(obs)[1], 0)
            obs[8] = 0
            obs[1] = y / 40
            self.assertEqual(actor.step(obs)[1], expected)
            obs[8] = 0.23
            self.assertEqual(actor.step(obs)[1], 0)
        with self.assertRaisesRegex(ValueError, "interception"):
            EdgePulseFeedback(dict(cfg, pitch_intercept=[0, 0, 20]))

    def test_two_wrist_decisions_use_the_observed_encoder_response(self):
        second = [{"action": 0} for _ in STROKES]
        second[1] = {
            "feature": 10,
            "threshold": 1,
            "left": {"action": 4},
            "right": {"action": 3},
        }
        cfg = {"ticks": [6, 21], "first": {"action": 1}, "second": second}
        ordinary = np.array([-1.0, 0.0])
        for moved, pitch in ((0, -1), (3, 1)):
            gate = WristResponse(cfg)
            obs = self.obs()
            obs[8:10] = [0.1, 1]
            np.testing.assert_array_equal(gate.apply(0, obs, ordinary.copy()), [1, 0])
            obs[4] += moved / 12
            np.testing.assert_array_equal(
                gate.apply(6, obs, ordinary.copy()), [-1, pitch]
            )
            self.assertEqual(gate.readings[1][10], moved)
            np.testing.assert_array_equal(
                gate.apply(21, obs, ordinary.copy()), ordinary
            )
        gate = WristResponse(cfg)
        obs[8] = 0.24
        np.testing.assert_array_equal(gate.apply(0, obs, ordinary.copy()), ordinary)
        self.assertIsNone(gate.readings[0])
        pulse = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
        }
        actor = EdgePulseFeedback(dict(pulse, wrist_response=cfg))
        ref = EdgePulseFeedback(pulse)
        actor.started = ref.started = 0
        obs[8] = 0.1
        np.testing.assert_array_equal(actor.step(obs), ref.step(obs))
        self.assertIsNone(actor.wrist_response.readings[0])

    def test_response_admission_is_decided_only_from_the_first_velocity(self):
        config = {
            "entry_speed_mm_s": 5.0,
            "ticks": [6, 21],
            "first": {"action": 1},
            "second": [{"action": 1} for _ in STROKES],
        }
        for age, speed, expected in (
            (0.05, 0.0, False),
            (0.22, 8.0, False),
            (0.05, 8.0, True),
        ):
            gate = WristResponse(config)
            obs = self.obs()
            obs[2:4] = [speed / 80, 0]
            obs[8:10] = [age, 1]
            raw = np.array([-1.0, 0.0])
            first = gate.apply(0, obs, raw.copy())
            obs[8], obs[2] = 0.05, 0.5
            second = gate.apply(6, obs, raw.copy())
            self.assertEqual(gate.admitted, expected)
            self.assertEqual(first[0], 1 if expected else -1)
            self.assertEqual(second[0], first[0])

    def test_approach_freezes_measured_target_only_after_a_fresh_outward_observation(
        self,
    ):
        gate = GuardApproach(
            {
                "lead_s": 0.5,
                "ticks": 3,
                "feature": "pitch_encoder",
                "threshold": -6,
                "offsets": [[None, 0], None],
            }
        )
        obs = np.zeros(12)
        obs[:4] = [10 / 40, 0, 70 / 80, 0]
        obs[5] = -6 / 12
        obs[7] = -20 / 32
        obs[9] = 1
        original = np.array([1.0, -1.0])
        for tick, (age, speed) in enumerate(((0.24, 70), (0, -70), (0, 10))):
            obs[8], obs[2] = age, speed / 80
            np.testing.assert_array_equal(
                gate.apply(tick, obs, original.copy()), original
            )
            self.assertIsNone(gate.at)
        obs[2] = 70 / 80
        np.testing.assert_array_equal(gate.apply(3, obs, original.copy()), [1, 1])
        self.assertEqual(gate.at, 3)
        obs[5] = 1
        obs[7] = -6 / 32
        np.testing.assert_array_equal(gate.apply(4, obs, original.copy()), [1, 0])
        np.testing.assert_array_equal(gate.apply(6, obs, original.copy()), original)

    def test_approach_keeps_started_pitch_waveform_and_clips_roll_target(self):
        options = {
            "lead_s": 0.3,
            "ticks": 12,
            "feature": "right_mm",
            "threshold": 0,
            "offsets": [None, [30, None]],
        }
        obs = self.obs()
        obs[:4] = [30 / 40, 0, 60 / 80, 0]
        obs[6] = 17 / 32
        obs[8:10] = [0, 1]
        obs[10] = 0
        gate = GuardApproach(options)
        self.assertEqual(
            gate.apply(0, obs, np.ones(2))[0], 0
        )  # 2089 + 17 is the high limit
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
        }
        actor = EdgePulseFeedback(dict(cfg, guard_approach=options))
        ref = EdgePulseFeedback(cfg)
        actor.started = ref.started = 0
        np.testing.assert_array_equal(actor.step(obs), ref.step(obs))
        self.assertIsNone(actor.guard_approach.at)

    def test_axis_hold_uses_first_visible_prediction_and_releases_on_schedule(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "lateral_stroke": [4, 5, 0.2, 8, 16, 2354, 5, 0, 2330],
        }
        rule = {
            "axis": "pitch",
            "ticks": 2,
            "coordinate": "right",
            "min_mm": 11,
            "max_mm": 15,
        }
        obs = self.obs()
        obs[9] = 1
        actor = EdgePulseFeedback(dict(cfg, ordinary_axis_hold=rule))
        ref = EdgePulseFeedback(cfg)
        for tick in range(3):
            expected = ref.step(obs)
            actual = actor.step(obs)
            self.assertNotEqual(expected[1], 0)
            if tick < 2:
                np.testing.assert_array_equal(actual, [expected[0], 0])
            else:
                np.testing.assert_array_equal(actual, expected)
        gated = dict(rule, settled_roll_only=True)
        for enc, goal, expected in ((1, 6, 1), (1, 7, None), (2, 2, None)):
            actor = EdgePulseFeedback(dict(cfg, ordinary_axis_hold=gated))
            reading = obs.copy()
            reading[4], reading[6] = enc / 12, goal / 32
            actor.step(reading)
            self.assertEqual(actor.hold_axis, expected)
        stale = obs.copy()
        stale[8] = 0.22
        actor = EdgePulseFeedback(dict(cfg, ordinary_axis_hold=rule))
        actor.step(stale)
        actor.step(obs)
        self.assertIsNone(actor.hold_axis)

    def test_first_return_stroke_uses_visible_prediction_and_encoder_lead_once(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "lateral_stroke": [10, 15, 0.6, 5, 1, 2330, 5, 0, 2354],
            "return_first_strokes": {
                "split_mm": 22,
                "min_lead_counts": 6,
                "max_lead_counts": 8,
                "projected_range_mm": [16, 24],
                "strokes": [None, [0.1, 0.1, 0.05, 8, 16, 2338, 4, -9, 2314]],
            },
        }
        obs = self.obs()
        obs[:4] = [20 / 40, 8 / 40, 40 / 80, 0]
        obs[8:10] = [0.10, 1]
        obs[4] = 0
        obs[6] = 6 / 32
        actor = EdgePulseFeedback(cfg)
        actor.step(obs)
        self.assertIs(actor.lateral, actor.return_strokes[1])
        self.assertEqual(actor.lateral.started, 0)
        for idx, value in (
            (0, 15 / 40),
            (2, -0.5),
            (6, 5 / 32),
            (6, 9 / 32),
            (0, 21 / 40),
            (8, 0.21),
            (9, 0),
        ):
            other = obs.copy()
            other[idx] = value
            actor = EdgePulseFeedback(cfg)
            initial = actor.lateral
            actor.step(other)
            actor.step(obs)
            self.assertIs(actor.lateral, initial)

    def test_recorded_approach_uses_visible_outward_motion_and_bounded_wrist_targets(
        self,
    ):
        from sim.retention_edge_pulse import RecordedApproach

        cfg = {
            "path": [[0, 1, 25, 0, 2089], [40, 1, 25, 0, 2089]],
            "gains": [10, 0.1, 1, 1, 0, 0, -10],
        }
        route = RecordedApproach(cfg)
        obs = np.zeros(48)
        obs[:4] = [0.25, 0.5, 40 / 80, 0]
        obs[9] = 1
        np.testing.assert_array_equal(route.action(obs), [1, -1])
        obs[6:8] = [15 / 32, -19 / 32]
        np.testing.assert_array_equal(route.action(obs), [0, 0])
        for index, value in ((0, -0.1), (0, 1.1), (2, -1), (8, 0.21), (9, 0)):
            altered = obs.copy()
            altered[index] = value
            self.assertIsNone(route.action(altered))

    def test_first_look_brake_uses_fresh_initial_position_only(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "enabled": True,
            "lateral_first_look": True,
            "lateral_stroke": [18, 12, 0.8, 8, -24, 2320, 8, 0, 2354],
        }
        obs = self.obs()
        obs[:4] = [0.65, 0.15, 0, 0]
        obs[9] = 1
        actor = EdgePulseFeedback(cfg)
        actor.step(obs)
        self.assertEqual(actor.lateral.started, 0)
        for initial in ([0.65, 0.15, -0.5, 0], [0.3, 0.65, 0, 0]):
            actor = EdgePulseFeedback(cfg)
            obs[:4] = initial
            actor.step(obs)
            obs[:4] = [0.65, 0.15, 0.5, 0]
            actor.step(obs)
            self.assertIsNone(actor.lateral.started)

    def test_outward_register_lead_requires_matching_direction(self):
        from sim.retention_edge_pulse import LateralStroke

        for direction in (-1, 1):
            stroke = LateralStroke([4, 8, 0.65, 4, 12, 2330, 5, 0, 2354], roll_lead=6)
            obs = self.obs()
            obs[:4] = [0.3 * direction, 0.1, 0.4 * direction, 0]
            obs[9] = 1
            obs[4] = 2 * direction / 12
            obs[6] = 7 * direction / 32
            self.assertIsNone(stroke.action(0, obs))
            obs[6] = 8 * direction / 32
            self.assertIsNotNone(stroke.action(1, obs))
            self.assertEqual(stroke.direction, direction)

    def test_settled_first_stroke_checks_both_initial_wrist_registers(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "lateral_stroke": [5, 8, 0.8, 4, 0, 2320, 4, 0, 2354],
            "settled_first_stroke": [18, 12, 0.8, 8, -24, 2320, 8, 0, 2354],
        }
        for encoder, tracking, expected in ((1, 5, True), (2, 4, False), (0, 6, False)):
            obs = self.obs()
            obs[4] = encoder / 12
            obs[6] = (encoder + tracking) / 32
            actor = EdgePulseFeedback(cfg)
            actor.step(obs)
            self.assertEqual(actor.lateral is actor.settled_first, expected)
            obs[4:7] = 0
            actor.step(obs)
            self.assertEqual(actor.lateral is actor.settled_first, expected)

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

    def test_guarded_pulse_precedes_new_cold_release_decisions(self):
        config = {
            "parameters": INITIAL.tolist(),
            "pulse_gate": [10, 0.35, 4, -2],
            "enabled": True,
        }
        parent = EdgePulseFeedback(config)
        actor = EdgePulseFeedback(
            dict(
                config,
                position_opening={"action": 9},
                visual_replan={"ticks": [2, 2, 10], "tree": {"action": 5}},
                release_displacement={
                    "right_mm": 0.6,
                    "duration_ticks": 6,
                    "left_right": [-1, 1],
                },
            )
        )
        obs = self.obs()
        obs[2:4] = 0
        obs[8:10] = [0, 1]
        for tick in range(7):
            if tick == 2:
                obs[0] += 0.05
                obs[2:4] = [25 / 80, 18 / 80]
                obs[7] += 1 / 32
            np.testing.assert_array_equal(actor.step(obs), parent.step(obs))
        self.assertEqual(parent.started, 2)
        self.assertEqual(actor.started, parent.started)
        self.assertIsNone(actor.release_displacement.triggered)
        self.assertIsNone(actor.visual_replan.last_view)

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

    def test_lateral_stroke_conditions_sequence_and_reflection(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "lateral_stroke": [16, 12, 1.5, 2, 16, 2354, 1, -12, 2314],
        }
        for direction in (-1, 1):
            actor = EdgePulseFeedback(cfg)
            obs = self.obs()
            obs[0] = direction * 0.55
            obs[2:4] = [direction * 0.4, 0.05]
            obs[7] = (2324 - 2348) / 32
            obs[9] = 1
            obs[8] = 0.25
            actor.step(obs)
            self.assertIsNone(actor.lateral.started)
            obs[8] = 0.08
            for expected in ([direction, 1], [direction, 1], [-direction, -1]):
                np.testing.assert_equal(actor.step(obs), expected)
            self.assertIsNone(actor.started)
            self.assertIsNone(actor.lateral.action(actor.tick, obs))
        for ix, value in ((9, 0), (0, 0.1), (2, -0.4), (3, 0.9)):
            actor = EdgePulseFeedback(cfg)
            obs = self.obs()
            obs[[0, 2, 3, 9]] = [0.55, 0.4, 0.05, 1]
            obs[ix] = value
            actor.step(obs)
            self.assertIsNone(actor.lateral.started)
        with self.assertRaisesRegex(ValueError, "lateral stroke"):
            EdgePulseFeedback(
                dict(cfg, lateral_stroke=[16, 12, 1.5, 2, 16, 2307, 1, -12, 2314])
            )

    def test_lateral_decision_uses_only_the_chosen_tick_then_stays_latched(self):
        cfg = {
            "parameters": INITIAL.tolist(),
            "enabled": True,
            "pulse_gate": [10, 0.35, 4, -2],
            "lateral_stroke": [16, 12, 1.1, 3, -12, 2314, 2, -12, 2314],
            "lateral_decision": {
                "tick": 2,
                "feature": 3,
                "threshold": 12,
                "above": True,
            },
        }
        for vy, admitted in ((8, False), (16, True)):
            actor = EdgePulseFeedback(cfg)
            obs = self.obs()
            obs[[0, 2, 3, 7, 8, 9]] = [0.65, 0.48, 20 / 80, (2324 - 2348) / 32, 0.07, 1]
            actor.step(obs)
            actor.step(obs)
            self.assertIsNone(actor.lateral.started)
            obs[3] = vy / 80
            actor.step(obs)
            self.assertAlmostEqual(actor.lateral.decision_values[3], vy, places=4)
            obs[3] = (8 if admitted else 16) / 80
            actor.step(obs)
            self.assertEqual(actor.lateral.started, 2 if admitted else None)
        with self.assertRaisesRegex(ValueError, "decision threshold"):
            EdgePulseFeedback(
                dict(
                    cfg,
                    lateral_decision={
                        "tick": 2,
                        "feature": 8,
                        "threshold": 1,
                        "above": True,
                    },
                )
            )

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
