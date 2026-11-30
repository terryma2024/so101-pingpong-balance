import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/2026-11-28-tilt"
with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
    from right_return_score import score as score_right_return
    from continuous_wrist_catch import (
        HandleDriftPitch,
        HandleRestartCatch,
        ContinuousCatch,
        RollingState,
        settings,
        trial_settings,
        verify_placed_release,
    )


class ContinuousWristCatchTest(unittest.TestCase):
    def test_paired_restart_reproduces_measured_hil_commands(self):
        cfg, motors = settings()
        with np.load(EXPERIMENT / "nov30-paired-restart-hil.npz") as z:
            modes = {
                "handle": "visual",
                "early": "encoder",
                "release": "encoder",
                "return": "load",
                "short": "short",
                "hold": "hold",
                "hold-repeat": "hold",
            }
            for key, mode in modes.items():
                with self.subTest(key=key):
                    initial, start, hold = (
                        z[f"{key}_{k}"] for k in ("initial_mm", "start", "hold")
                    )
                    policy = HandleRestartCatch(
                        initial,
                        start,
                        hold,
                        motors,
                        handle_brake=True,
                        pitch_mode=mode,
                        release_pulse=key not in ("handle", "early"),
                        **trial_settings(cfg),
                    )
                    rows = zip(
                        *(
                            z[f"{key}_{k}"]
                            for k in (
                                "t",
                                "frame_s",
                                "seen_mm",
                                "encoder",
                                "goal",
                                "written",
                                "phase",
                            )
                        ),
                        strict=True,
                    )
                    for now, frame, xy, enc, goal, written, phase in rows:
                        if phase == "observe" or (
                            str(z[f"{key}_reason"]) != "time"
                            and now == z[f"{key}_t"][-1]
                        ):
                            continue
                        target = policy.command(now, frame - 0.04, xy, enc, goal)
                        np.testing.assert_array_equal(
                            goal + np.clip(target - goal, -2, 2), written
                        )
                        self.assertEqual(policy.phase, phase)

    def test_placed_release_replays_commands_and_respects_scored_start(self):
        with np.load(EXPERIMENT / "nov30-paired-restart-hil.npz") as archive:
            for x in (7., 8.5, 10.):
                for y in (-3.5, -2.625, -1.75):
                    with self.subTest(x=x, y=y):
                        verify_placed_release(archive, [x, y])
            verify_placed_release(archive, [8.48, -1.73])
            verify_placed_release(archive, [8.86, -3.96], supplemental=True)
            with self.assertRaisesRegex(ValueError, "范围"):
                verify_placed_release(archive, [8.86, -3.96])
            with self.assertRaisesRegex(ValueError, "范围"):
                verify_placed_release(archive, [8.86, -4.6], supplemental=True)
            with self.assertRaisesRegex(ValueError, "不同的双腕动作"):
                verify_placed_release(archive, [8., -1.08])
            with self.assertRaisesRegex(ValueError, "范围"):
                verify_placed_release(archive, [6.80, -1.08])
            with self.assertRaisesRegex(ValueError, "距离"):
                verify_placed_release(archive, [11., -3.])

    def test_supplemental_trial_is_separate_even_when_motion_meets_standard(self):
        t = np.arange(-30, 313) / 30
        record = dict(
            frame_host_s=t, host_s=t, phase=np.where(t < 0, "baseline", "hold"),
            xy_mm=np.column_stack((np.clip(9. - 3. * t, 2., 9.), np.zeros_like(t))),
            present=np.where(t > 0.5, 2093, 2090), reason="time",
        )
        self.assertTrue(score_right_return(record, 0., np.zeros(2))["success"])
        record["supplemental_placement"] = True
        self.assertFalse(score_right_return(record, 0., np.zeros(2))["success"])

    def test_counter_dwell_replays_both_measured_runs_at_nominal_and_shifted_release(self):
        with np.load(EXPERIMENT / "nov30-counter-dwell-hil.npz") as archive:
            for xy in ([9., -3.], [8., -2.], [10., -3.5]):
                verify_placed_release(archive, xy)
            self.assertEqual(archive["hold-repeat_stop_radius_mm"], 40.)
            for name in ("hold", "hold-repeat"):
                self.assertTrue(np.any(archive[name+"_phase"] == "paired_dwell"))
                self.assertLessEqual(archive[name+"_encoder"][:, 0].min(), 2085)

    def test_state_estimate_uses_distinct_exposures_and_compensates_delay(self):
        enc = np.array([2089, 2344])
        state = RollingState([9.0, 0.0], enc)
        for i in range(20):
            now = i / 30
            frame = (i // 2) * 2 / 30 - 0.06
            xy = np.array([9 - 10 * frame, 4 * frame])
            p, v, _ = state.update(now, frame, xy, enc)
            if i > 8:
                np.testing.assert_allclose(p, [9 - 10 * now, 4 * now], atol=1e-7)
                np.testing.assert_allclose(v, [-10.0, 4.0], atol=1e-7)

    def test_quiet_window_holds_through_one_noisy_frame_at_boundary(self):
        cfg, motors = settings()
        with np.load(EXPERIMENT / "nov30-continuous-latch-hil.npz") as z:
            # The deployed first latch restarted a stationary simulated ball on this frame.
            restart = np.flatnonzero(z["phase"] == "restart")[0]
            self.assertLess(np.linalg.norm(z["true_mm"][restart]), 6.0)
            self.assertGreater(np.linalg.norm(z["seen_mm"][restart]), 6.0)
            policy = ContinuousCatch(
                [9.0, 0.0],
                z["start"],
                z["hold"],
                motors,
                capture=True,
                **cfg["selected"],
            )
            for i in range(restart + 1):
                target = policy.command(
                    z["t"][i],
                    z["frame_s"][i] - 0.04,
                    z["seen_mm"][i],
                    z["encoder"][i],
                    z["goal"][i],
                )
            self.assertEqual(policy.phase, "capture")
            np.testing.assert_array_equal(target, z["goal"][restart])

    def test_settling_interval_clears_restart_before_read_only_observation(self):
        cfg, motors = settings()
        with np.load(EXPERIMENT / "nov30-continuous-right-real.npz") as z:
            start = z["launch_roll_pitch_counts"]
            hold = np.array([2093, 2319])
            origin = z["action_start_host_s"]
            i = np.flatnonzero(z["phase"] == "observe")[0]
            self.assertEqual(z["goal"][i], 2106)
            controller = ContinuousCatch(
                [8, 0],
                start,
                hold,
                motors,
                capture=True,
                finish_at=10.4,
                **cfg["selected"],
            )
            observed = np.array([6.6, 2.8])
            goal = np.array([2106, start[1] + 2])
            # Model a stalled encoder: even a missed neutral angle must not leave a boost pending.
            for now in np.arange(8.4, 10.4, 1 / 30):
                target = controller.command(
                    now, now - 0.08, observed, start + [12, -10], goal
                )
                goal = goal + np.clip(target - goal, -2, 2)
                self.assertEqual(controller.phase, "finish")
            np.testing.assert_array_equal(goal, hold + [2, 0])
            self.assertGreater(z["host_s"][i], origin + 10.35)

    def test_stationary_ball_does_not_interrupt_an_already_launched_restart(self):
        cfg, motors = settings()
        with np.load(EXPERIMENT / "nov30-continuous-right-real.npz") as z:
            clock = z["host_s"] - z["action_start_host_s"]
            frame = z["frame_host_s"] - z["action_start_host_s"] - 0.04
            xy = z["xy_mm"] - [-0.30309896374836853, 1.6251824449767582]
            initial = np.median(xy[z["phase"] == "baseline"], axis=0)
            policy = ContinuousCatch(
                initial,
                z["launch_roll_pitch_counts"],
                [2093, 2319],
                motors,
                capture=True,
                **cfg["selected"],
            )
            restart = np.flatnonzero((z["phase"] == "restart") & (clock > 3.9))[0]
            for i in np.flatnonzero((clock >= 0) & (clock <= clock[restart])):
                if i == restart:
                    self.assertIsNotNone(policy.restart_goal)
                    policy.protect_restart = True
                enc = np.array([z["present"][i], z["pitch_present"][i]])
                goal = np.array([z["goal"][i], z["pitch_goal"][i]])
                target = policy.command(clock[i], frame[i], xy[i], enc, goal)
            self.assertEqual(policy.phase, "restart")
            np.testing.assert_array_equal(target, [2106, 2319])

    def test_current_policy_reproduces_both_empty_wrist_runs_through_final_hold(self):
        config, motors = settings()
        for name in ("nov30-finish-right8-hil", "nov30-finish-strong-hil"):
            with self.subTest(name=name), np.load(EXPERIMENT / (name + ".npz")) as z:
                policy = ContinuousCatch(
                    z["initial_mm"],
                    z["start"],
                    z["hold"],
                    motors,
                    **trial_settings(config),
                )
                for i in np.flatnonzero(z["phase"] != "observe"):
                    goal = z["goal"][i]
                    target = policy.command(
                        z["t"][i],
                        z["frame_s"][i] - 0.04,
                        z["seen_mm"][i],
                        z["encoder"][i],
                        goal,
                    )
                    np.testing.assert_array_equal(
                        goal + np.clip(target - goal, -2, 2), z["written"][i]
                    )
                    self.assertEqual(policy.phase, z["phase"][i])
                passive = z["phase"] == "observe"
                self.assertGreaterEqual(z["t"][-1], 15.4)
                self.assertTrue(np.all(z["written"][passive] == z["hold"] + [2, 0]))
                self.assertLessEqual(
                    np.linalg.norm(z["true_mm"][passive], axis=1).max(), 6.0
                )
                self.assertLess(
                    np.linalg.norm(z["velocity_mm_s"][passive], axis=1).max(), 3.0
                )

    def test_handle_pitch_replays_the_measured_writes_and_returns_to_hold(self):
        with np.load(EXPERIMENT / "nov30-finish-real.npz") as z:
            use = ~np.isin(z["phase"], ["baseline", "observe"])
            t = z["host_s"][use] - z["action_start_host_s"]
            frame = z["frame_host_s"][use] - z["action_start_host_s"] - 0.04
            center = json.loads((EXPERIMENT / "nov30-finish-real.json").read_text())[
                "center_mm"
            ]
            y = z["xy_mm"][use, 1] - center[1]
            phase = z["phase"][use]
        for seq in (1, 2):
            with np.load(EXPERIMENT / f"nov30-handle-pitch-{seq}.npz") as z:
                start, hold = z["start"][1], z["hold"][1]
                policy = HandleDriftPitch(start, hold)
                for now, enc, goal, written in zip(
                    z["t"], z["encoder"], z["goal"], z["written"], strict=True
                ):
                    i = max(0, np.searchsorted(t, now, side="right") - 1)
                    target = policy.target(now, frame[i], y[i], phase[i], enc[1], hold)
                    self.assertEqual(
                        goal[1] + np.clip(target - goal[1], -2, 2), written[1]
                    )
                self.assertEqual(policy.trigger_s, z["trigger_s"])
                self.assertTrue(policy.finished)
                self.assertLessEqual(abs(enc[1] - start), 1)
                self.assertEqual(written[1], hold)

    def test_real_encoder_and_camera_records_reproduce_all_written_goals(self):
        config = json.loads((EXPERIMENT / "nov30-continuous-catch.json").read_text())[
            "selected"
        ]
        motors = [
            json.loads((EXPERIMENT / "nov30-rebound-screen.json").read_text())[
                "empty_fit_parameters"
            ],
            json.loads((EXPERIMENT / "servo-brake-transfer.json").read_text())["pitch"][
                "parameter"
            ],
        ]
        for archive, recover, capture, compensate in (
            ("nov30-continuous-hil", False, False, False),
            ("nov30-continuous-restart-hil", True, False, False),
            ("nov30-continuous-median-hil", True, True, False),
            ("nov30-continuous-compensated-hil", True, True, True),
            ("nov30-continuous-right8-hil", True, True, True),
            ("nov30-continuous-right8p5-hil", True, True, True),
        ):
            with (
                self.subTest(archive=archive),
                np.load(EXPERIMENT / (archive + ".npz")) as z,
            ):
                policy = ContinuousCatch(
                    z["true_mm"][0],
                    z["start"],
                    z["hold"],
                    motors,
                    **dict(
                        config,
                        recover=recover,
                        capture=capture,
                        compensate_capture=compensate,
                    ),
                )
                for i in range(len(z["t"]) - 1):
                    g = z["goal"][i]
                    target = policy.command(
                        z["t"][i],
                        z["frame_s"][i] - 0.04,
                        z["seen_mm"][i],
                        z["encoder"][i],
                        g,
                    )
                    np.testing.assert_array_equal(
                        g + np.clip(target - g, -2, 2), z["written"][i]
                    )
                    self.assertEqual(policy.phase, z["phase"][i])
