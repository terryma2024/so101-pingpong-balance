import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/2026-11-28-tilt"
with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
    from center_predictive_control import CenterPredictiveCatch
    from center_step_control import CenterBrakeProbe, CenterStep
    from left_paired_control import LeftPairedControl, limited_goals
    from right_return_replay import replay
    import matched_center_trial as matched

    if importlib.util.find_spec("lerobot"):
        import run_left_paired as live
        import bench_intermediate_roll as middle_bench


class MatchedLaunchEvidence(unittest.TestCase):
    def test_archived_moving_and_still_trials_match_predeclared_outcomes(self):
        for name, placed, time in (("daylight-paired-real", True, .666735111),
                                   ("advanced-preload-real", False, None)):
            with self.subTest(name=name), np.load(EXPERIMENT / (name + ".npz")) as z:
                result = matched.assess(z, float(z["action_start_host_s"]))
                self.assertEqual(result["placement_matched"], placed)
                if time is None:
                    self.assertIsNone(result["shadow_tip_s"])
                else:
                    self.assertAlmostEqual(result["shadow_tip_s"], time)
                self.assertTrue(matched.in_target(matched.TARGET_MM))
                self.assertFalse(matched.in_target(matched.TARGET_MM + [0., 2.1]))

    def test_post_action_frames_cannot_trigger_or_complete_an_unobserved_trial(self):
        with np.load(EXPERIMENT / "advanced-preload-real.npz") as z:
            start = float(z["action_start_host_s"])
            take = (z["host_s"] < start + .02) | (z["phase"] == "observe")
            data = {key: z[key][take] for key in ("host_s", "phase", "xy_mm", "frame_host_s")}
        data["xy_mm"][data["phase"] == "observe"] += [8., 8.]
        row = matched.assess(data, start)
        self.assertFalse(row["shadow_evaluable"])
        self.assertIsNone(row["shadow_tip_s"])


class RecordedWristSteps(unittest.TestCase):
    def test_static_rest_pulse_replays_three_traces_and_latches_visual_return(self):
        from rest_angle_pulse import RestAnglePulse

        with np.load(EXPERIMENT / "nov30-rest-pulse-empty.npz") as data:
            for seq in (1, 2, 3):
                policy = RestAnglePulse(2324, [0., 0.])
                use = (data["sequence"] == seq) & np.isin(data["phase"], ["drive", "restore"])
                for i in np.flatnonzero(use):
                    t = data["t"][i]
                    enc = [data["present"][i], 2356]
                    current = np.array([data["goal"][i], 2324])
                    command = limited_goals(policy, t, [0., 0.], t, enc, current)
                    self.assertEqual(command.tolist(), [data["written"][i], 2324])
        policy = RestAnglePulse(2324, [-7., 1.])
        self.assertEqual(policy.targets(.03, [-5., 1.], .03, [2089, 2356]).tolist(), [2093, 2324])
        self.assertEqual(policy.targets(.06, [-7., 1.], .06, [2089, 2356]).tolist(), [2093, 2324])

    def test_match_requires_joint_pose_goal_and_roll_from_one_empty_run(self):
        from rest_angle_pulse import match_empty_start

        with np.load(EXPERIMENT / "nov30-adjacent-starts.npz") as z:
            qs, gs, rs = (z[k] for k in ("rest_pose_samples", "rest_goal_samples", "rest_roll_samples"))
            for q, g, raw in zip(qs, gs, rs):
                selected, hold, actual = match_empty_start(qs, gs, rs, q, g, raw)
                np.testing.assert_allclose(selected, q)
                np.testing.assert_allclose(hold, g)
                self.assertEqual(actual, raw)
            with self.assertRaises(ValueError):
                match_empty_start(qs, gs, rs, qs[0], gs[0], 2090)
            with self.assertRaises(ValueError):
                match_empty_start(qs, gs, rs, qs[1], gs[1] + 1., 2090)

    def test_right_return_repeats_only_after_a_settled_improvement(self):
        for trace, offset, pulses in (
            ("nov30-right-return-real.npz", 11., 1),
            ("nov30-short-boost-real.npz", 7., 2),
            ("nov30-short-boost-real.npz", 11., 3),
        ):
            with self.subTest(trace=trace, offset=offset):
                result = replay(trace, offset)
                self.assertEqual(result["pulses"], pulses)
                self.assertGreater(result["stop_s"], 10.3)

    def test_direct_pulse_matches_measured_phase_commands_and_latches_braking(self):
        from rest_angle_pulse import DirectRightPulse

        with np.load(EXPERIMENT / "nov30-direct-empty.npz") as bench:
            for seq in np.unique(bench["sequence"]):
                # The bench logger took its saved encoder sample after the policy
                # read. The logged phase is the decision at the earlier sample.
                m = bench["sequence"] == seq
                phases = bench["phase"][m]
                runs = phases[np.r_[True, phases[1:] != phases[:-1]]]
                self.assertEqual(runs.tolist(), ["raise", "brake", "hold"])
                targets = np.select([phases == "raise", phases == "brake"], [2102, 2082], 2093)
                current = bench["goal"][m]
                np.testing.assert_array_equal(current + np.clip(targets-current, -2, 2), bench["written"][m])
                self.assertEqual(bench["present"][m].max(), 2095)
                self.assertIn(bench["present"][m][-1], (2089, 2090))
        policy = DirectRightPulse(2344, [9., 0.])
        self.assertEqual(policy.targets(0., [9., 0.], 0., [2089, 2344])[0], 2102)
        self.assertEqual(policy.targets(.1, [7., 0.], .1, [2092, 2344])[0], 2082)
        self.assertEqual(policy.targets(.9, [9., 0.], .9, [2095, 2344])[0], 2093)
        self.assertEqual(policy.targets(2., [12., 0.], 2., [2090, 2344])[0], 2093)

    def test_middle_pulse_replays_all_three_measured_returns(self):
        from rest_angle_pulse import MiddleRightPulse

        with np.load(EXPERIMENT / "nov30-middle-measured.npz") as z:
            passed = np.flatnonzero(z["passed"])
            self.assertEqual(passed.tolist(), [2, 3, 4])
            for seq in passed:
                mask = z["sequence"] == seq
                ctl = MiddleRightPulse(z["pitch_goal"][mask][0], [0., 0.])
                for i in np.flatnonzero(mask):
                    before = np.array([z["goal"][i], z["pitch_goal"][i]])
                    enc = [z["present"][i], z["pitch_present"][i]]
                    wrote = limited_goals(ctl, z["t"][i], [0., 0.], z["t"][i], enc, before)
                    np.testing.assert_array_equal(wrote, [z["written"][i], z["pitch_written"][i]])
                    self.assertEqual(ctl.phase, z["phase"][i])

    def test_extended_pulse_replays_empty_and_early_visual_returns(self):
        from rest_angle_pulse import DirectRightPulse

        for name, visual in (("nov30-direct-extended-empty", False), ("nov30-direct-early-trigger-empty", True)):
            with self.subTest(trace=name), np.load(EXPERIMENT / (name + ".npz")) as z:
                for seq in np.unique(z["sequence"]):
                    policy = DirectRightPulse(2344, [0., 0.], extended=True)
                    for i in np.flatnonzero(z["sequence"] == seq):
                        t = z["t"][i]
                        triggered = visual and t >= (.20, .33, .50)[seq]
                        xy = [2. if triggered else 0., 0.]
                        current = np.array([z["goal"][i], 2344])
                        result = limited_goals(policy, t, xy, t, [z["policy_encoder"][i], 2344], current)
                        self.assertEqual(result.tolist(), [z["written"][i], 2344])
                        self.assertEqual(policy.phase, z["phase"][i])

    def test_visual_brake_uses_two_fresh_directional_frames_and_measured_trigger_times(self):
        from rest_angle_pulse import MiddleVisualBrake

        for name, expected in (("nov30-middle-real", (.76673, 1.36673)),
                               ("nov30-direct-right-real", (None, None))):
            with self.subTest(name=name), np.load(EXPERIMENT / (name + ".npz")) as z:
                base = z["phase"] == "baseline"
                fresh = np.r_[True, np.diff(z["frame_host_s"]) > 0]
                origin = np.median(z["xy_mm"][base & fresh], axis=0)
                ctl = MiddleVisualBrake(origin, 2344, 2319)
                active = ~np.isin(z["phase"], ["baseline","observe"])
                for i in np.flatnonzero(active):
                    if np.linalg.norm(z["xy_mm"][i]) >= 20:
                        break
                    ctl.targets(z["host_s"][i]-z["action_start_host_s"], z["xy_mm"][i],
                                z["frame_host_s"][i], [z["present"][i],z["pitch_present"][i]])
                for result, target in zip((ctl.roll_trigger, ctl.pitch_trigger), expected, strict=True):
                    if target is None:
                        self.assertIsNone(result)
                    else:
                        self.assertAlmostEqual(result, target, places=4)

        ctl = MiddleVisualBrake([0,0], 2344, 2319)
        for elapsed, stamp in ((.34,.34), (.6,.60), (.7,.70), (.75,.70), (.8,.70), (1.0,1.0)):
            xy = [-2,2] if elapsed >= .7 else [0,0]
            ctl.targets(elapsed, xy, stamp, [2090,2344])
            self.assertIsNone(ctl.roll_trigger)
        ctl.targets(1.03, [-2,2], 1.03, [2090,2344])
        self.assertEqual((ctl.roll_trigger,ctl.pitch_trigger), (1.03,1.03))

    def test_visual_brake_replays_commands_from_independent_loaded_trial(self):
        from rest_angle_pulse import MiddleVisualBrake

        with np.load(EXPERIMENT / "nov30-middle-visual-real.npz") as z:
            baseline = z["phase"] == "baseline"
            origin = np.median(z["xy_mm"][baseline],axis=0)
            active = np.flatnonzero(~np.isin(z["phase"], ["baseline", "observe"]))
            policy = MiddleVisualBrake(origin, z["launch_roll_pitch_counts"][1], z["pitch_goal"][active[0]])
            goals = np.c_[z["goal"],z["pitch_goal"]]
            enc = np.c_[z["present"],z["pitch_present"]]
            for i, following in zip(active[:-1],active[1:],strict=True):
                self.assertEqual(z["phase"][i],policy.phase)
                target = limited_goals(policy,z["host_s"][i]-z["action_start_host_s"],z["xy_mm"][i],
                                       z["frame_host_s"][i],enc[i],goals[i])
                np.testing.assert_array_equal(target,goals[following])

    def test_countergrade_replays_both_axes_and_stays_dormant_for_a_stationary_ball(self):
        from rest_angle_pulse import CountergradeReturn, DirectRightPulse

        with np.load(EXPERIMENT / "nov30-countergrade-empty.npz") as z:
            pitch, hold = int(z["pitch_anchor"]), int(z["pitch_hold"])
            for seq in np.unique(z["sequence"]):
                policy = CountergradeReturn(z["origin"], pitch, hold)
                stationary = CountergradeReturn(z["origin"], pitch, hold)
                direct = DirectRightPulse(hold, z["origin"], extended=True)
                for i in np.flatnonzero(z["sequence"] == seq):
                    t, stamp = z["t"][i], z["stamp"][i]
                    enc = np.array([z["present"][i], z["pitch_present"][i]])
                    goal = np.array([z["goal"][i], z["pitch_goal"][i]])
                    result = limited_goals(policy, t, z["xy"][i], stamp, enc, goal)
                    np.testing.assert_array_equal(result, [z["written"][i], z["pitch_written"][i]])
                    np.testing.assert_array_equal(stationary.targets(t, z["origin"], stamp, enc),
                                                  direct.targets(t, z["origin"], stamp, enc))
                self.assertEqual(policy.phase, "hold")
                self.assertIsNone(stationary.trigger)

    def test_short_pulse_boosts_a_stalled_return_only_once(self):
        from rest_angle_pulse import RestAnglePulse

        policy = RestAnglePulse(2344, [0., 0.], short=True)
        def command(t, encoder):
            return policy.targets(t, [0., 0.], t, [encoder, 2344]).tolist()
        self.assertEqual(command(0., 2089), [2075, 2344])
        self.assertEqual(command(.34, 2084), [2093, 2344])
        self.assertEqual(command(.73, 2084), [2093, 2344])
        self.assertEqual(command(.75, 2084), [2095, 2344])
        self.assertEqual(command(.86, 2089), [2093, 2344])
        self.assertEqual(command(.90, 2087), [2093, 2344])
        with np.load(EXPERIMENT / "nov30-short-boost-empty.npz") as data:
            boosted = []
            for seq in (1, 2, 3):
                use = (data["sequence"] == seq) & np.isin(data["phase"], ["drive", "restore"])
                goals, enc = data["written"][use], data["present"][use]
                self.assertLessEqual(np.max(np.abs(np.diff(goals))), 2)
                self.assertTrue(np.all(enc[-20:] == 2089))
                boosted.append(np.any(goals > 2093))
            self.assertEqual(boosted, [False, True, False])

    def test_roundtrip_tip_pulse_replays_empty_pitch_response_once(self):
        from center_predictive_control import TipDriftRoundTrip

        with np.load(EXPERIMENT / "daylight-pitch-empty.npz") as data:
            idx = np.flatnonzero((data["sequence"] == 1) & np.isin(data["phase"], ["hold", "lift", "return"]))
            t = data["t"][idx] - data["t"][idx[0]]
            onset = t[data["phase"][idx] == "lift"][0]
            policy = TipDriftRoundTrip([2., -1.], 0., 2080, 2334)
            goals = np.array([2073, 2334])
            for tick, i in zip(t, idx):
                y = .5 if tick >= onset else -1.
                goals = limited_goals(policy, tick, [2., y], tick, [2080, data["present"][i]], goals)
                self.assertEqual(goals[1], data["goal"][i])
            self.assertEqual(policy.targets(6., [2., 4.], 6., [2080, 2353])[1], 2354)

    def test_deeper_preload_reproduces_both_shorter_empty_pulses(self):
        from center_predictive_control import TipDriftRoundTrip

        with np.load(EXPERIMENT / "advanced-pitch-preload.npz") as data:
            for sequence in (2, 4):
                use = (data["sequence"] == sequence) & np.isin(data["phase"], ["hold", "lift", "return"])
                ticks = data["t"][use]
                phases = data["phase"][use]
                start = ticks[0]
                policy = TipDriftRoundTrip([0., 0.], -.04, 2080, 2322)
                goals = np.array([2073, 2322])
                for t, phase, goal, enc in zip(ticks, phases, data["goal"][use], data["present"][use]):
                    tip = 0. if phase == "hold" else 1.2
                    goals = limited_goals(policy, t-start, [0., tip], t-start, [2080, enc], goals)
                    self.assertEqual(goals[1], goal)

    def test_roundtrip_replays_each_hardware_goal_from_an_offset_center(self):
        from center_predictive_control import CenterRoundTrip

        with np.load(EXPERIMENT / "daylight-roundtrip-hil.npz") as trace:
            rows = trace["rows"]
        self.assertEqual(len(rows), 312)
        center = 2.02
        policy = CenterRoundTrip([center, -1.12], -.04, 2080, 2355)
        frame = -.04
        for index, (t, encoder, previous, written, _, _, x, y, _) in enumerate(rows):
            if index % 2 == 0:
                frame = t
            goals = limited_goals(policy, t, [x+center, y-1.12], frame, [encoder, 2354], np.array([previous, 2355]))
            np.testing.assert_array_equal(goals, [written, 2355])

    def test_predictive_catch_replays_empty_fan_with_virtual_ball(self):
        with np.load(EXPERIMENT / "center-predictive-hil.npz") as trace:
            rows = trace["rows"]
        self.assertEqual(len(rows), 312)
        policy = CenterPredictiveCatch([-9., -2.], -.04, 2080, 2355)
        frame = -.04
        for index, (t, encoder, previous, written, _, _, seen_x, seen_y, _) in enumerate(rows):
            if index % 2 == 0:
                frame = t
            goal = limited_goals(policy, t, [seen_x, seen_y], frame, [encoder, 2354], np.array([previous, 2355]))
            np.testing.assert_array_equal(goal, [written, 2355])
            self.assertLessEqual(abs(written - previous), 2)
            self.assertTrue(2062 <= written <= 2096)

    def test_early_brake_reproduces_both_empty_repeats(self):
        with np.load(EXPERIMENT / "center-brake-empty.npz") as trace:
            for sequence in (1, 3):
                keep = (trace["sequence"] == sequence) & np.isin(trace["phase"], ["drive", "brake", "return"])
                steps = np.flatnonzero(keep)
                self.assertEqual(len(steps), 75)
                policy = CenterBrakeProbe(2073, 2355)
                goals = np.array([2073, 2355])
                for i in steps:
                    t = trace["t"][i]
                    goals = limited_goals(policy, t, [0,0], t, [trace["present"][i],2354], goals)
                    np.testing.assert_array_equal(goals, [trace["written"][i],2355])

    def test_center_step_reproduces_roll_and_holds_pitch(self):
        with np.load(EXPERIMENT / "center-step-real.npz") as trace:
            t = trace["host_s"] - trace["action_start_host_s"]
            active = np.flatnonzero((t >= 0) & (trace["phase"] != "observe"))
            xy, stamps = trace["xy_mm"], trace["frame_host_s"]
            encoders = np.column_stack((trace["present"], trace["pitch_present"]))
            readback = np.column_stack((trace["goal"], trace["pitch_goal"]))
        first = active[0]
        goals = readback[first]
        policy = CenterStep(
            np.median(xy[(t < 0) & (t > -3)], axis=0), stamps[first - 1], encoders[first, 0], goals[1]
        )
        self.assertEqual(len(active[:-1]), 30)
        for i in active[:-1]:
            goals = limited_goals(policy, t[i], xy[i], stamps[i], encoders[i], goals)
            np.testing.assert_array_equal(goals, readback[i + 1])

    def test_left_roll_readback_matches_next_logged_goal(self):
        with np.load(EXPERIMENT / "left-catch-real.npz") as trace:
            t = trace["host_s"] - trace["action_start_host_s"]
            active = np.flatnonzero((t >= 0) & (trace["phase"] != "observe"))
            positions, stamps = trace["xy_mm"], trace["frame_host_s"]
            measured, logged = trace["present"], trace["goal"]
        i = active[0]
        initial = np.median(positions[(t < 0) & (t > -2)], axis=0)
        policy = LeftPairedControl(initial, stamps[i - 1], measured[i], 2373)
        goals = np.array([2097, 2353])
        # Readback at the next tick measures the command issued on this tick.
        self.assertEqual(len(active[:-1]), 47)
        for i in active[:-1]:
            goals = limited_goals(policy, t[i], positions[i], stamps[i], [measured[i], 2373], goals)
            self.assertEqual(goals[0], logged[i + 1])

    def test_pitch_matches_both_independent_empty_tray_sequences(self):
        with np.load(EXPERIMENT / "left-pitch-empty.npz") as trace:
            for k in (1, 2):
                steps = np.flatnonzero((trace["sequence"] == k) & (trace["phase"] != "preload"))
                t = trace["t"] - trace["t"][steps[0]]
                initial, anchor = [-14.0, 7.0], int(trace["anchor"])
                policy = LeftPairedControl(initial, -0.04, 2092, anchor)
                goals = np.array([2097, anchor - 20])
                self.assertEqual(len(steps), 81)
                for i in steps:
                    goals = limited_goals(policy, t[i], initial, t[i], [2092, trace["present"][i]], goals)
                    self.assertEqual(goals[1], trace["goal"][i])


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class LivePitchTrial(unittest.TestCase):
    def test_middle_bench_three_returns_and_interrupted_capture(self):
        from servo_brake_transfer import step

        with np.load(EXPERIMENT / "nov30-countergrade-empty.npz") as ref:
            pose = ref["start_pose"][0]
        for stale in (False, True):
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                now = 0.
                camera = [(now, None)]
                goals = {"wrist_roll": 2093, "wrist_flex": 2319}
                enc = plateau = 2090.
                bus = Mock(calibration={"wrist_roll": SimpleNamespace(range_min=0, range_max=4095)})

                def sleep(dt):
                    nonlocal now, enc, plateau
                    enc, plateau = step(enc, plateau, goals["wrist_roll"], dt, (10, 11, 5, 6, .55))
                    now += dt
                    if not stale:
                        camera[0] = (now, None)

                def read(register, axis, **kwargs):
                    if register == "Goal_Position":
                        return goals[axis]
                    self.assertEqual(register, "Present_Position")
                    return round(float(enc)) if axis == "wrist_roll" else 2344

                def write(register, axis, value, **kwargs):
                    self.assertEqual((register, axis), ("Goal_Position", "wrist_roll"))
                    self.assertLessEqual(abs(value-goals[axis]), 2)
                    self.assertTrue(2080 <= value <= 2106)
                    goals[axis] = value

                bus.read.side_effect = read
                bus.write.side_effect = write
                clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
                with (
                    patch.object(middle_bench, "held_reference", return_value=(pose, np.zeros(5), {})),
                    patch.object(middle_bench, "time", clock),
                    patch.object(middle_bench, "check_arm"),
                ):
                    if stale:
                        with self.assertRaisesRegex(RuntimeError, "侧相机"):
                            middle_bench.run(bus, camera, out)
                    else:
                        middle_bench.run(bus, camera, out)
                results = json.loads((out / "result.json").read_text())["runs"]
                self.assertEqual(len(results), 1 if stale else 3)
                for i, result in enumerate(results):
                    with np.load(out / f"sequence-{i+1}.npz") as logged:
                        np.testing.assert_array_equal(logged["start_pose"],pose)
                        self.assertTrue(np.all(logged["pitch_written"]==2319))
                        if stale:
                            self.assertFalse(result["passed"])
                            self.assertIsNone(result["positive_count_s"])
                        else:
                            self.assertTrue(result["passed"])
                            self.assertEqual(result["final"],2090)
                            self.assertGreater(result["command_to_reversal_s"],0.)
                            self.assertGreater(result["positive_count_s"],3.)
                        self.assertTrue(bus.write.called)

    def test_already_placed_still_requires_baseline_and_side_review(self):
        q = np.zeros(5)
        goals = dict(zip(live.AXES, [2093, 2314]))
        enc = dict(zip(live.AXES, [2089, 2348]))
        bus = Mock(calibration=dict.fromkeys(live.AXES, SimpleNamespace(range_min=0, range_max=4095)))
        bus.read.side_effect = lambda reg, axis, **kw: (goals if reg == "Goal_Position" else enc)[axis]
        def reject(sample, side, out, health, accepted):
            self.assertTrue(accepted(np.array([.9, .1])))
            self.assertTrue(accepted(np.array([-7.6, .3])))
            self.assertFalse(accepted(np.array([12., 4.])))
            raise RuntimeError("side review missing")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            ref = out / "rest.npz"
            np.savez(ref, home_deg=q, hold_goal_deg=q, launch_roll_raw=2089, pitch_launch_raw=2348,
                     hold_roll_raw=2093, pitch_hold_raw=2314)
            with (patch.object(live, "held_reference", return_value=(q, q, {})),
                  patch.object(live.time, "sleep"), patch.object(live, "wait_for_placement") as window,
                  patch.object(live, "baseline_and_review", side_effect=reject), patch.object(live, "save_capture"),
                  self.assertRaisesRegex(RuntimeError, "side review missing")):
                live.run(bus, {name: Mock() for name in ("side", "wrist")}, Mock(), ref, out, already_placed=True)
            window.assert_not_called()
            bus.write.assert_not_called()
            self.assertFalse((out / "activation-host-s").exists())

    def test_matched_mode_records_shadow_without_changing_center_policy_goals(self):
        q = np.zeros(5)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = root / "ref.npz"
            np.savez(ref, home_deg=q, hold_goal_deg=q, launch_roll_raw=2080, pitch_launch_raw=2354,
                     hold_roll_raw=2073, pitch_hold_raw=2322)
            commands = []
            for repeat in (False, True):
                out = root / str(repeat)
                out.mkdir()
                now = [100.]
                clock = SimpleNamespace(monotonic=lambda: now[0],
                                        sleep=lambda dt: now.__setitem__(0, now[0] + dt))
                goals = dict(zip(live.AXES, [2073, 2322]))
                encoder = dict(zip(live.AXES, [2080, 2354]))
                bus = Mock(calibration=dict.fromkeys(live.AXES, SimpleNamespace(range_min=0, range_max=4095)))
                bus.read.side_effect = lambda reg, axis, **kw: (goals if reg == "Goal_Position" else encoder)[axis]
                bus.write.side_effect = lambda reg, axis, value, **kw: goals.update({axis: value})
                streams = {name: Mock() for name in ("side", "wrist")}
                observer = Mock(zero=np.zeros(2), weights=np.ones((3, 2)))
                observer.observe.return_value = (matched.TARGET_MM.copy(), None)

                def baseline(sample, side, path, health, in_target):
                    for _ in range(40):
                        clock.sleep(.05)
                        row = sample("baseline")
                    self.assertTrue(in_target(row.xy))
                    return row.xy

                with (patch.object(live, "time", clock),
                      patch.object(live, "fresh_wrist", side_effect=lambda _: (now[0], None, None)),
                      patch.object(live, "held_reference", return_value=(q, q, {})),
                      patch.object(live, "check_arm"), patch.object(live, "save_capture"),
                      patch.object(live, "wait_for_placement") as place,
                      patch.object(live, "baseline_and_review", side_effect=baseline)):
                    live.run(bus, streams, observer, ref, out, tip_pulse=not repeat, matched_repeat=repeat)
                commands.append(bus.write.call_args_list)
                if repeat:
                    np.testing.assert_array_equal(place.call_args.args[3], matched.TARGET_MM)
                    evidence = json.loads((out / "launch-evidence.json").read_text())
                    self.assertTrue(evidence["placement_matched"] and evidence["shadow_evaluable"])
                    self.assertIsNone(evidence["shadow_tip_s"])
            self.assertTrue(commands[0])
            self.assertEqual(commands[0], commands[1])

    def test_position_stop_persists_partial_run_and_issues_no_further_commands(self):
        now = [100.0]
        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0] + dt))
        goals = dict(zip(live.AXES, (2097, 2353)))
        encoder = dict(zip(live.AXES, (2092, 2373)))
        bus = Mock(calibration=dict.fromkeys(live.AXES, SimpleNamespace(range_min=0, range_max=4095)))
        bus.read.side_effect = lambda reg, axis, **kw: (goals if reg == "Goal_Position" else encoder)[axis]
        writes = []

        def write(reg, axis, raw, **kw):
            goals[axis] = raw
            writes.append((now[0], axis, raw))

        bus.write.side_effect = write

        class Stream:
            error = None

            @property
            def latest(self):
                return now[0], None, None

            def acquire(self, stop):
                stop.wait()

        observer = Mock(weights=np.ones((3, 2)), zero=np.zeros(2))
        limit_at = 102.95
        observer.observe.side_effect = lambda *_: (
            np.array([-14.0, 7.0] if now[0] < 101.5 else [30., 0.] if now[0] < limit_at else [30., 30.]),
            None,
        )

        def review(sample, *_):
            return sample("baseline").xy

        pose = np.zeros(5)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            ref = out / "preloaded.npz"
            np.savez(
                ref,
                home_deg=pose,
                hold_goal_deg=pose,
                launch_roll_raw=2092,
                pitch_launch_raw=2373,
                hold_roll_raw=2097,
                pitch_hold_raw=2353,
            )
            with (
                patch.object(live, "time", clock),
                patch.object(live, "held_reference", side_effect=[(pose, pose, {}), (pose + .04, pose - .02, {})]),
                patch.object(live, "check_arm"),
                patch.object(live, "wait_for_placement"),
                patch.object(live, "baseline_and_review", side_effect=review),
                patch.object(live, "save_capture") as save,
                self.assertRaisesRegex(RuntimeError, "40 mm"),
            ):
                live.run(bus, {axis: Stream() for axis in ("side", "wrist")}, observer, ref, out)
            with np.load(out / "motor.npz") as record:
                np.testing.assert_allclose(record["launch_q_deg"], pose + .04)
                np.testing.assert_allclose(record["launch_hold_goal_deg"], pose + .02)
                np.testing.assert_array_equal(record["launch_roll_pitch_counts"], [2092, 2373])
                self.assertEqual(record["action_start_host_s"], float((out / "activation-host-s").read_text()))
                self.assertIn("40 mm", str(record["reason"]))
                self.assertGreater(np.sum(record["phase"] == "observe"), 2)
                self.assertEqual(record["stop_radius_mm"], 40.)
                self.assertTrue(np.any(np.all(record["xy_mm"][record["phase"] != "observe"] == [30., 0.], axis=1)))
                np.testing.assert_allclose(record["xy_mm"][-1], [30., 30.])
                self.assertTrue(np.any(record["pitch_goal"] < 2353))
            self.assertLess(max(t for t, _, _ in writes), limit_at)
            self.assertEqual(save.call_args.kwargs["marker_source"], "activation")
