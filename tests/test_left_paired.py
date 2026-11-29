import importlib.util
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

    if importlib.util.find_spec("lerobot"):
        import run_left_paired as live


class RecordedWristSteps(unittest.TestCase):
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
            np.array([-14.0, 7.0] if now[0] < limit_at else [21.0, 0.0]),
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
                patch.object(live, "held_reference", return_value=(pose, pose, {})),
                patch.object(live, "check_arm"),
                patch.object(live, "wait_for_placement"),
                patch.object(live, "baseline_and_review", side_effect=review),
                patch.object(live, "save_capture") as save,
                self.assertRaisesRegex(RuntimeError, "20 mm"),
            ):
                live.run(bus, {axis: Stream() for axis in ("side", "wrist")}, observer, ref, out)
            with np.load(out / "motor.npz") as record:
                self.assertIn("20 mm", str(record["reason"]))
                self.assertGreater(np.sum(record["phase"] == "observe"), 2)
                self.assertEqual(record["xy_mm"][-1, 0], 21.0)
                self.assertTrue(np.any(record["pitch_goal"] < 2353))
            self.assertLess(max(t for t, _, _ in writes), limit_at)
            self.assertEqual(save.call_args.kwargs["marker_source"], "activation")
