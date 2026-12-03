import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.retention_env import COUNT
from sim.retention_pulse import LOADED_PULSE, PulseEnv


class EmptyWristPreparationTest(unittest.TestCase):
    def setUp(self):
        self.env = PulseEnv()
        self.addCleanup(self.env.close)
        self.options = {
            "group": "combined",
            "profile": "right-low",
            "pitch_delay_ticks": 2,
            "start_mm": [4.5, -7.5],
            "velocity_mm_s": [24, -38],
            "spin_ratio": 0.65,
            "start_counts": [2089, 2344],
        }

    def test_optical_roll_gain_changes_orientation_and_preserves_motor_readback(self):
        env = self.env
        opt = dict(self.options, group="nominal", empty_release_roll=2079)
        paths = []
        for gain in (1.0, 0.92):
            env.reset(seed=42, options=dict(opt, roll_angle_gain=gain))
            path = []
            for tick in range(12):
                path.append((env.enc.copy(), env.d.qpos[env.q_adr].copy() - env.q0))
                env.step([1, 0])
            paths.append(path)
        for (motor, nominal), (other, scaled) in zip(*paths, strict=True):
            np.testing.assert_array_equal(motor, other)
            self.assertAlmostEqual(scaled[4], 0.92 * nominal[4], places=7)
            self.assertAlmostEqual(scaled[3], nominal[3], places=7)
        self.assertGreater(abs(paths[0][0][1][4]), COUNT)
        self.assertGreater(abs(paths[0][-1][0][0] - paths[0][0][0][0]), 2)

    def test_rolling_delay_holds_two_samples_and_resets_at_next_release(self):
        options = dict(
            self.options,
            group="nominal",
            start_counts=[2103, 2352],
            hold_counts=[2097, 2352],
            roll_delay_ticks=2,
            roll_motor_fit=[8, 8, 5, 7, 0.45],
        )
        for _ in range(2):
            self.env.reset(seed=2, options=options)
            for _ in range(2):
                self.env.step([-1, 0])
                self.assertEqual(self.env.enc[0], 2103)
            self.env.step([-1, 0])
            self.assertAlmostEqual(self.env.enc[0], 2103 - 0.45)
            self.assertEqual(self.env.goal[0], 2091)

    def test_roll_waypoint_changes_the_readback_before_a_matched_goal(self):
        opt = dict(
            self.options,
            group="nominal",
            start_counts=[2103, 2352],
            hold_counts=[2097, 2352],
            empty_release_roll=2099,
        )
        self.env.reset(seed=8, options=opt)
        first = self.env.enc.copy()
        self.env.reset(seed=8, options=dict(opt, empty_roll_waypoint=2085))
        self.assertEqual(self.env.goal[0], 2099)
        self.assertLess(self.env.enc[0], first[0] - 3)
        self.assertAlmostEqual(self.env.enc[1], first[1])
        with self.assertRaises(ValueError):
            self.env.reset(
                seed=8,
                options=dict(
                    opt, empty_wrist_directions=[-1, 0], empty_roll_waypoint=2085
                ),
            )

    def ball_state(self):
        e = self.env
        c, n, u, w = e.blade_frame()
        basis = np.stack([u, w, n])
        j, v = e.ball_qadr, e.ball_vadr
        return np.concatenate(
            [
                basis @ (e.d.qpos[j : j + 3] - c),
                basis @ e.d.qvel[v : v + 3],
                basis @ e.d.qvel[v + 3 : v + 6],
            ]
        )

    def test_preparation_moves_the_actual_wrist_and_preserves_local_release(self):
        e = self.env
        obs, _ = e.reset(seed=42, options=self.options)
        reference = self.ball_state()
        original_pose = e.d.qpos[e.q_adr].copy()
        original_quat = e.m.body_quat[e.base].copy()
        original_cam = (e.frame, e.next_frame)
        for mode in itertools.product((-1, 0, 1), repeat=2):
            with self.subTest(mode=mode):
                prepared, _ = e.reset(
                    seed=42, options=dict(self.options, empty_wrist_directions=mode)
                )
                np.testing.assert_allclose(
                    self.ball_state(), reference, rtol=0, atol=2e-12
                )
                np.testing.assert_array_equal(e.m.body_quat[e.base], original_quat)
                np.testing.assert_array_equal(e.start, [2089, 2344])
                np.testing.assert_array_equal(e.goal, [2093, 2319])
                np.testing.assert_allclose(
                    e.d.qpos[e.q_adr[[4, 3]]] - original_pose[[4, 3]],
                    COUNT * (e.enc - e.start),
                    rtol=0,
                    atol=1e-12,
                )
                np.testing.assert_array_equal(np.sign(np.rint(e.enc) - e.start), mode)
                np.testing.assert_array_equal(obs[:4], prepared[:4])
                self.assertEqual((e.frame, e.next_frame), original_cam)
                self.assertEqual(e.tick, 0)
                self.assertEqual(e.d.time, 0)
                np.testing.assert_array_equal(e.d.qacc_warmstart, 0)
                np.testing.assert_array_equal(e.d.qvel[: e.ball_vadr], 0)
                self.assertEqual(e.low_ticks, 0)
                self.assertIsNone(e.pulse_start)
                self.assertEqual(list(e.pitch_queue), [2319] * 2)
                self.assertFalse(np.any(e.actions))
                if mode == (0, 0):
                    np.testing.assert_array_equal(obs, prepared)
                obs_next, *_ = e.step([0, 0])
                self.assertTrue(np.isfinite(obs_next).all())
        e.reset(seed=42, options=self.options)
        self.assertIsNone(e.preparation)
        np.testing.assert_array_equal(e.enc, e.start)

    def test_settled_release_roll_preserves_original_reference_and_local_launch(self):
        e = self.env
        options = dict(self.options, empty_wrist_directions=(0, -1))
        e.reset(seed=42, options=options)
        local = self.ball_state()
        pitch = e.enc[1]
        ref = e.start.copy()
        for target in (2076, 2078, 2093, 2102, 2106):
            e.reset(seed=42, options=dict(options, empty_release_roll=target))
            np.testing.assert_allclose(self.ball_state(), local, atol=1e-12)
            np.testing.assert_array_equal(e.start, ref)
            np.testing.assert_array_equal(e.goal, [target, 2319])
            np.testing.assert_allclose(e.enc, e.plateau, atol=1e-5, rtol=0)
            self.assertAlmostEqual(e.enc[1], pitch)
            self.assertIsNone(e.hold_reason)
            self.assertEqual(e.tick, 0)
            self.assertEqual(e.low_ticks, 0)
        for bad in (2075, 2107, 2092.5):
            with self.assertRaisesRegex(ValueError, "ordinary register count"):
                e.reset(seed=42, options=dict(options, empty_release_roll=bad))

    def test_high_pitch_target_moves_empty_wrist_and_preserves_local_release(self):
        e = self.env
        options = dict(
            self.options,
            group="nominal",
            start_counts=[2097, 2353],
            hold_counts=[2104, 2354],
        )
        e.reset(seed=42, options=options)
        local = self.ball_state()
        history = []
        command = e._command_wrist

        def record(action):
            movement = command(action)
            history.append(e.goal.copy())
            return movement

        e._command_wrist = record
        e.reset(seed=42, options=dict(options, empty_release_pitch=2319))
        np.testing.assert_allclose(self.ball_state(), local, atol=1e-12)
        np.testing.assert_array_equal(e.start, [2097, 2353])
        np.testing.assert_array_equal(e.goal, [2104, 2319])
        np.testing.assert_array_equal(np.rint(e.enc), [2097, 2348])
        self.assertLessEqual(np.abs(np.diff(history, axis=0)).max(), 2)
        self.assertEqual(e.tick, 0)
        self.assertIsNone(e.pulse_start)
        for bad in (2307, 2355, 2314.5):
            with self.assertRaisesRegex(ValueError, "ordinary register count"):
                e.reset(seed=42, options=dict(options, empty_release_pitch=bad))

    def test_intermediate_pitch_and_readback_staging_preserve_local_release(self):
        env = self.env
        options = dict(self.options, empty_wrist_directions=[0, -1])
        env.reset(seed=42, options=options)
        local = self.ball_state()
        original = np.rint(env.enc).astype(int)
        for gap in (0, 4, 10):
            env.reset(seed=42, options=dict(options, empty_pitch_ready_gap=gap))
            np.testing.assert_array_equal(np.rint(env.enc), original)
            np.testing.assert_allclose(self.ball_state(), local, atol=1e-12)
            self.assertEqual(env.goal[1], original[1] - gap)
            self.assertEqual(list(env.pitch_queue), [original[1] - gap] * 2)
        env.reset(
            seed=42,
            options=dict(options, empty_pitch_waypoint=2343, empty_release_pitch=2315),
        )
        self.assertGreater(round(env.enc[1]), original[1])
        self.assertEqual(env.goal[1], 2315)
        np.testing.assert_allclose(self.ball_state(), local, atol=1e-12)
        self.assertEqual(env.low_ticks, 0)
        self.assertIsNone(env.pulse_start)
        for key, value in (
            ("empty_pitch_waypoint", 2313),
            ("empty_pitch_ready_gap", -1),
        ):
            with self.assertRaises(ValueError):
                env.reset(seed=42, options=dict(options, **{key: value}))

    def test_contact_update_interval_resets_to_the_default(self):
        e = self.env
        e.reset(seed=42, options=dict(self.options, contact_update_substeps=1))
        self.assertEqual(e.contact_update_substeps, 1)
        e.step((0, 0))
        e.reset(seed=42, options=self.options)
        self.assertEqual(e.contact_update_substeps, 4)
        for interval in (0, 3, 2.0):
            with self.assertRaisesRegex(ValueError, "contact update interval"):
                e.reset(
                    seed=42,
                    options=dict(self.options, contact_update_substeps=interval),
                )

    def test_stepped_high_preparation_crosses_deadband_twice_in_ordinary_band(self):
        e = self.env
        commands = []
        command = e._command_wrist

        def record(a):
            change = command(a)
            commands.append(e.goal.copy())
            return change

        e._command_wrist = record
        options = dict(
            self.options,
            group="nominal",
            start_counts=[2097, 2353],
            hold_counts=[2104, 2354],
            empty_level_policy=[0, -12, -5, -9, -29, 1],
        )
        e.reset(seed=42, options=options)
        direct = e.enc.copy()
        commands.clear()
        e.reset(seed=42, options=dict(options, step_high_empty_pitch=True))
        counts = np.array(commands)
        self.assertEqual(np.min(counts[:, 1]), 2314)
        self.assertEqual(np.sum(counts[:, 1] == 2314), 2)
        self.assertLessEqual(np.abs(np.diff(counts, axis=0)).max(), 2)
        self.assertEqual(e.tick, 0)
        self.assertIsNone(e.hold_reason)
        np.testing.assert_array_equal(e.goal, [2076, 2319])
        np.testing.assert_array_equal(np.rint(direct - e.enc), [0, 5])
        np.testing.assert_array_equal(e.start, [2097, 2353])
        with self.assertRaisesRegex(ValueError, "initially high"):
            e.reset(seed=42, options=dict(self.options, empty_stepped_pitch=True))

    def test_level_uses_measured_pose_independent_of_hidden_surface(self):
        e = self.env
        options = dict(
            self.options,
            group="nominal",
            start_counts=[2097, 2353],
            hold_counts=[2104, 2354],
            empty_level_policy=[0, -12, -5, -9, -29, 1],
        )
        for grade, spin in (([2, 1], 0), ([-2, -2], 1)):
            e.reset(seed=42, options=dict(options, grade_deg=grade, spin_ratio=spin))
            np.testing.assert_array_equal(e.goal, [2076, 2319])
            np.testing.assert_array_equal(np.rint(e.enc), [2085, 2348])
        for bad in ([1, 2], [0, 0, 0, 0, 0, -1], [float("nan")] * 6):
            with self.assertRaisesRegex(ValueError, "preparation parameters"):
                e.reset(seed=42, options=dict(options, empty_level_policy=bad))

    def test_only_the_recorded_waveform_enters_the_low_window_before_release(self):
        e = self.env
        history = []
        command = e._command_wrist

        def record(action):
            movement = command(action)
            history.append(e.goal.copy())
            return movement

        e._command_wrist = record
        e.reset(seed=42, options=dict(self.options, empty_wrist_directions=(1, -1)))
        trace = np.stack(history)
        np.testing.assert_array_equal(
            trace[trace[:, 1] < 2314, 1], np.asarray(LOADED_PULSE)[:-1]
        )
        self.assertLessEqual(np.abs(np.diff(trace, axis=0)).max(), 2)
        self.assertIsNone(e.hold_reason)

    def test_high_start_lift_stays_in_ordinary_band_and_preserves_encoder_guard(self):
        options = dict(
            self.options,
            start_counts=[2089, 2354],
            hold_counts=[2093, 2324],
            empty_wrist_directions=[0, -1],
            empty_release_roll=2102,
        )
        e = self.env
        with self.assertRaisesRegex(ValueError, "pre-release wrist protection"):
            e.reset(seed=42, options=options)
        commands = []
        command = e._command_wrist

        def record(action):
            movement = command(action)
            commands.append(e.goal.copy())
            return movement

        e._command_wrist = record
        e.reset(seed=42, options=dict(options, align_high_empty_pitch=True))
        self.assertEqual(min(c[1] for c in commands), 2317)
        np.testing.assert_array_equal(e.goal, [2102, 2324])
        np.testing.assert_array_equal(e.start, [2089, 2354])
        self.assertIsNone(e.hold_reason)
        with self.assertRaisesRegex(ValueError, "ordinary pitch range"):
            e.reset(
                seed=42,
                options=dict(
                    options, start_counts=[2089, 2347], align_high_empty_pitch=True
                ),
            )

    def test_partial_empty_lift_replays_bounded_steps_and_restores_loaded_lag(self):
        e = self.env
        opt = dict(
            self.options,
            group="warp",
            start_counts=[2103, 2352],
            hold_counts=[2097, 2352],
            empty_release_pitch=2319,
            empty_pitch_fit=[3, 32, 0, 30, 0.4],
            empty_pitch_delay_ticks=1,
        )
        e.reset(seed=1, options=dict(opt, empty_wrist_directions=[0, 0]))
        local = self.ball_state()
        targets = []
        command = e._command_wrist

        def record(action):
            step = command(action)
            targets.append(e.goal[1])
            return step

        e._command_wrist = record
        e.reset(seed=1, options=dict(opt, empty_pitch_lift_offset=3))
        self.assertEqual(min(targets), min(LOADED_PULSE) + 3)
        self.assertLessEqual(max(abs(np.diff(targets))), 2)
        np.testing.assert_array_equal(np.rint(e.enc), [2103, 2340])
        np.testing.assert_allclose(self.ball_state(), local, atol=2e-12, rtol=0)
        self.assertEqual(list(e.pitch_queue), [2319, 2319])
        with self.assertRaisesRegex(ValueError, "pre-release wrist protection"):
            e.reset(seed=1, options=dict(opt, empty_pitch_lift_offset=0))
        for offset in (-1, 9, 2.5):
            with self.assertRaisesRegex(ValueError, "invalid shifted empty lift"):
                e.reset(seed=1, options=dict(opt, empty_pitch_lift_offset=offset))

    def test_recorded_settled_hold_only_adjusts_inconsistent_threshold(self):
        opt = dict(
            self.options,
            group="warp",
            start_counts=[2103, 2316],
            hold_counts=[2097, 2318],
        )
        e = self.env
        e.reset(seed=1, options=dict(opt, settled_hold=True))
        self.assertEqual(e.pars[0, 1], 3)
        e.step([0, 0])
        np.testing.assert_array_equal(e.enc, e.start)
        e.reset(seed=1, options=opt)
        self.assertEqual(e.pars[0, 1], 2)

    def test_alternative_empty_fit_preserves_the_loaded_parameters(self):
        e = self.env
        e.reset(seed=42, options=self.options)
        original = e.pars.copy()
        options = dict(self.options, empty_wrist_directions=(0, 1))
        e.reset(seed=42, options=options)
        before = e.enc.copy()
        e.reset(seed=42, options=dict(options, empty_pitch_fit=[3, 32, 0, 29, 0.4]))
        np.testing.assert_array_equal(e.pars, original)
        self.assertGreater(abs(e.enc[1] - before[1]), 0.5)

    def test_frozen_recipe_is_applied_by_standard_evaluator(self):
        from sim import eval_retention
        from sim.retention_feedback import INITIAL
        from sim.retention_pulse import LAUNCH_START
        from sim.retention_sequence import FEATURES

        parent = {
            "base_gains": LAUNCH_START.tolist(),
            "layers": [
                [np.zeros((1, FEATURES)).tolist(), [0]],
                [np.zeros((8, 1)).tolist(), [0, 0, 0, 0, 0, 0, 5, 0]],
            ],
        }
        c = {
            "id": "sample",
            "group": "nominal",
            "moving": False,
            "family": 0,
            "seed": 47,
            "contact": [0.08, 0.00035, 0.0008],
            "options": {
                "group": "nominal",
                "grade_deg": [0, 0],
                "start_mm": [0, 0],
                "velocity_mm_s": [0, 0],
                "horizon": 0.8,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            sources = []
            for label, allowed in (("ordinary", False), ("loaded", True)):
                p = Path(tmp) / (label + ".json")
                p.write_text(
                    json.dumps(
                        {
                            "kind": "prepared-wrist-sequence-v1",
                            "parent": parent,
                            "empty_wrist_directions": [0, -1],
                            "allow_loaded_pulse": allowed,
                        }
                    )
                )
                sources.append((label, str(p)))
            gain_path = Path(tmp) / "feedback.json"
            gain_path.write_text(
                json.dumps(
                    {
                        "kind": "retention-feedback-v1",
                        "parameters": INITIAL.tolist(),
                        "empty_wrist_directions": [0, -1],
                    }
                )
            )
            sources.append(("feedback", str(gain_path)))
            shifted_path = Path(tmp) / "shifted.json"
            shifted_path.write_text(
                json.dumps(
                    dict(json.loads(gain_path.read_bytes()), empty_release_roll=2106)
                )
            )
            sources.append(("shifted", str(shifted_path)))
            staged = Path(tmp) / "ready.json"
            staged.write_text(
                json.dumps(
                    dict(
                        json.loads(gain_path.read_bytes()),
                        kind="prepared-edge-pulse-v1",
                        enabled=True,
                        pulse_gate=[10, 0.35, 4, -2],
                        empty_pitch_waypoint=2343,
                        empty_release_roll=2106,
                        empty_release_pitch=2315,
                        empty_pitch_ready_gap=4,
                    )
                )
            )
            sources.append(("ready", str(staged)))
            eval_retention.init_worker(sources, True, baseline_preparation=[0, -1])
            self.addCleanup(eval_retention.ENV.close)
            ordinary = eval_retention.run_one((c, "ordinary"))
            self.assertLess(
                eval_retention.ENV.preparation["encoder"][1],
                eval_retention.ENV.start[1] - 5,
            )
            self.assertEqual(ordinary["low_ticks"], 0)
            expected = eval_retention.ENV.preparation
            shifted = eval_retention.run_one((c, "shifted"))
            self.assertEqual(shifted["low_ticks"], 0)
            self.assertGreater(
                eval_retention.ENV.preparation["encoder"][0], expected["encoder"][0]
            )
            for label in ("fixed", "rule", "pulse-rule", "feedback"):
                eval_retention.run_one((c, label))
                self.assertEqual(eval_retention.ENV.preparation, expected)
            loaded = eval_retention.run_one((c, "loaded"))
            self.assertIsNotNone(loaded["pulse_tick"])
            self.assertGreater(loaded["low_ticks"], 0)
            eval_retention.run_one(
                (dict(c, options=dict(c["options"], horizon=1 / 30)), "ready")
            )
            ready = eval_retention.ENV
            self.assertGreater(ready.preparation["encoder"][0], expected["encoder"][0])
            self.assertGreater(ready.preparation["encoder"][1], expected["encoder"][1])
            self.assertEqual(ready.goal[1], round(ready.preparation["encoder"][1]) - 4)

    def test_prepared_actor_waits_for_a_frame_captured_after_release(self):
        from sim.retention_pulse import LAUNCH_START
        from sim.retention_sequence import FEATURES, SequencePolicy

        cfg = {
            "base_gains": LAUNCH_START,
            "require_release_frame": True,
            "layers": [
                (np.zeros((1, FEATURES)), np.zeros(1)),
                (np.zeros((8, 1)), [0, 0, 0, 0, 0, 0, 5, 0]),
            ],
        }
        actor = SequencePolicy(cfg)
        obs = np.zeros(48, dtype=np.float32)
        obs[7], obs[9] = (2315 - 2344) / 32, 1
        for tick in range(4):
            obs[8] = tick / 30 + 0.025
            actor.step(obs)
            self.assertIsNone(actor.started)
        obs[8] = 0.08
        actor.step(obs)
        self.assertEqual(actor.started, 4)

    def test_short_correction_uses_a_postrelease_frame_and_ends_at_tick_23(self):
        from sim.retention_correction import DECISION, END, CorrectionFeedback
        from sim.retention_feedback import INITIAL

        obs = np.zeros(48, dtype=np.float32)
        obs[6:8] = np.array([4, -25]) / 32
        for fresh in (False, True):
            with self.subTest(fresh=fresh):
                actor = CorrectionFeedback(
                    {"parameters": INITIAL, "tree": {"action": 5}}
                )
                for tick in range(END + 1):
                    obs[8] = 0.04 if fresh else tick / 30 + 0.01
                    expected = [1, 1] if fresh and DECISION <= tick < END else [0, 0]
                    np.testing.assert_array_equal(actor.step(obs), expected)
                self.assertEqual(actor.features is not None, fresh)
                self.assertIsNone(actor.started)
