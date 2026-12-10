import importlib.util
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class CurrentPoseStartTest(unittest.TestCase):
    def setUp(self):
        from hardware import run_real

        self.run = run_real
        self.bus = MagicMock()
        self.home = np.array([5., -34., 17., 26., 6.])
        self.hold = np.array([5.1, -34.2, 12., 24., 6.3])
        joints = run_real.JOINTS
        self.registers = {
            "Operating_Mode": dict.fromkeys([*joints, "gripper"], 0),
            "Torque_Enable": dict.fromkeys([*joints, "gripper"], 1),
            "Max_Temperature_Limit": dict.fromkeys([*joints, "gripper"], 70),
            "Present_Temperature": dict.fromkeys([*joints, "gripper"], 50),
            "Status": dict.fromkeys([*joints, "gripper"], 0),
            "Present_Position": dict(zip(joints, self.home, strict=True)),
            "Goal_Position": dict(zip(joints, self.hold, strict=True)),
        }
        self.bus.sync_read.side_effect = lambda key, *args, **kw: self.registers[key]

    def test_unpowered_gripper_rejects_handoff(self):
        self.registers["Torque_Enable"]["gripper"] = 0
        with self.assertRaisesRegex(RuntimeError, "持位"):
            self.run.held_reference(self.bus)
        self.bus.write.assert_not_called()
        self.bus.sync_write.assert_not_called()

    def test_live_first_observation_and_command_use_this_runs_origin(self):
        self.check_first_live_command()

    def test_selected_physical_zero_reaches_live_policy_and_logs_both_coordinates(self):
        self.check_first_live_command(physical_zero=True)

    def test_observation_tail_ends_control_at_deadline(self):
        self.check_first_live_command(observe=True)

    def test_observation_tail_starts_at_first_hold(self):
        self.check_first_live_command(observe=True, lose_ball=True)

    def test_tilt_feedback_uses_marked_centroid_and_only_moves_roll_and_elbow(self):
        self.check_first_live_command(physical_zero=True, observe=True, tilt=True)

    def test_tilt_feedback_dry_writes_no_commands(self):
        self.check_first_live_command(physical_zero=True, observe=True, tilt=True, dry=True)

    def test_breakaway_trial_writes_only_wrist_roll(self):
        self.check_first_live_command(physical_zero=True, observe=True, tilt=True, roll_only=True)

    def test_wrist_pair_writes_only_wrist_roll_and_pitch(self):
        self.check_first_live_command(physical_zero=True, observe=True, tilt=True, wrist_pair=True)

    def test_pitch_trial_writes_only_wrist_flex(self):
        self.check_first_live_command(physical_zero=True, observe=True, tilt=True, pitch_only=True)

    def check_first_live_command(self, physical_zero=False, observe=False, lose_ball=False,
                                 tilt=False, dry=False, roll_only=False, wrist_pair=False, pitch_only=False):
        import json
        run = self.run
        robot = MagicMock(bus=self.bus)
        cam = MagicMock()
        frame = np.zeros((96, 128, 3), np.uint8)

        def read_frame():
            time.sleep(0.003)
            return True, frame

        cam.read.side_effect = read_frame
        if not observe:
            robot.send_action.side_effect = KeyboardInterrupt  # end on the first actual policy command
        action = np.array([0., 0., 0., 0.1, -0.1], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            def mock(name, **kwargs):
                return stack.enter_context(patch.object(run, name, **kwargs))
            stack.enter_context(patch.object(run, "ROOT", Path(temp)))  # no home.json here
            args = ["run_real", "--from-current", "--id", "my_follower"]
            matrix = np.array(json.loads(run.LOCAL_VISION.read_text())["matrix"])
            offset = np.array([.3, -.6])
            if physical_zero:
                source = Path(temp) / "source.npz"
                fields = {}
                if tilt:
                    cfg = json.loads(run.LOCAL_VISION.read_text())
                    h = np.array(cfg["centroid_homography"])
                    tip = cfg["centroid_w_offset_cm"]
                    absolute = run.centroid_position([.2, 0, 0, 1], h) + [0, tip]
                    fields.update(centroid_homography=h, centroid_w_offset_cm=tip,
                                  joint_names=run.JOINTS, hold_goal_deg=self.hold, home_deg=self.home,
                                  centered_centroid_uw_cm=np.tile(absolute - [.5, .6], (10, 1)))
                np.savez(source, t=np.arange(10)/10, marker_times_s=[.9], vision_matrix=matrix,
                         corrected_uw_cm=np.tile(offset, (10, 1)), **fields)
                args += ["--physical-zero", str(source)]
            if observe:
                args += ["--seconds", ".48", "--observe-after", ".2", "--lost", "1", "--max-dev", "20"]
            if tilt:
                args += ["--tilt-feedback"]
            if roll_only:
                args += ["--roll-breakaway"]
            if wrist_pair:
                args += ["--wrist-pair"]
            if pitch_only:
                args += ["--pitch-only"]
            if dry:
                args += ["--dry"]
            stack.enter_context(patch("sys.argv", args))
            mock("SOFollower", return_value=robot)
            mock("open_camera", return_value=cam)
            mock("load_controller", return_value=MagicMock(act_hist=3, train_args={}))
            mock("load_est")
            calibrated_cm = np.array([1., 1.])
            raw_cm = np.linalg.solve(matrix[:2].T, calibrated_cm - matrix[2])
            mock("EstRunner").return_value.update.return_value = np.r_[raw_cm / 8, 0., 0.]
            detected = np.array([.2, 0., 0., 1.])
            detector = mock("detect", side_effect=lambda img: detected.copy())
            if lose_ball:
                detector.side_effect = lambda img: np.zeros(4) if detector.call_count == 8 else detected.copy()
            policy = mock("controller_action", return_value=action)
            clamp = mock("squeeze")
            configure = mock("configure_arm")
            run.main()
            clamp.assert_not_called()
            configure.assert_not_called()
            self.bus.sync_write.assert_not_called()
            self.bus.enable_torque.assert_not_called()
            if observe:
                with np.load(next((Path(temp) / "logs").glob("*.npz"))) as log:
                    if tilt:
                        mode = "centroid_roll_breakaway" if roll_only else "centroid_tilt_feedback"
                        if pitch_only:
                            mode = "centroid_pitch_only"
                        self.assertEqual(str(log["control_input"]), "centroid_wrist_pair" if wrist_pair else mode)
                        np.testing.assert_allclose(log["physical_zero_uw_cm"][-1], [.5, .6])
                        if pitch_only:
                            np.testing.assert_equal(log["tgt"][:, 4], 0.)
                        else:
                            self.assertGreater(log["tgt"][-1, 4], 0.)
                        if wrist_pair or pitch_only:
                            self.assertLess(log["tgt"][-1, 3], 0.)
                        if roll_only or wrist_pair or pitch_only:
                            np.testing.assert_equal(log["tgt"][:, 2], 0.)
                        else:
                            self.assertLess(log["tgt"][-1, 2], 0.)
                        np.testing.assert_equal(log["tgt"][:, [0, 1] if wrist_pair or pitch_only else [0, 1, 3]], 0.)
                        self.assertLessEqual(np.max(np.abs(np.diff(log["tgt"],axis=0))), .1800001)
                        policy.assert_not_called()
                        if dry:
                            robot.send_action.assert_not_called()
                            self.assertTrue(np.isnan(log["last_command_s"]))
                        else:
                            self.assertGreater(robot.send_action.call_count, 0)
                            sent = robot.send_action.call_args.args[0]
                            axes = [4] if roll_only else [4, 3 if wrist_pair else 2]
                            if pitch_only:
                                axes = [3]
                                self.assertTrue(all(set(call.args[0]) == {"wrist_flex.pos"} for call in robot.send_action.call_args_list))
                            keys = [f"{run.JOINTS[i]}.pos" for i in axes]
                            self.assertEqual(set(sent), set(keys))
                            np.testing.assert_allclose([sent[key] for key in keys], (self.hold + log["tgt"][-1])[axes])
                        return
                    self.assertGreater(robot.send_action.call_count, 0)
                    self.assertEqual(robot.send_action.call_count, policy.call_count)
                    self.assertEqual(len(log["t"]), 8 if lose_ball else detector.call_count - len(log["post_t"]))
                    self.assertGreaterEqual(len(log["post_t"]), 4)
                    self.assertLess(log["last_command_s"], log["control_end_s"])
                    self.assertGreaterEqual(log["post_t"][0], log["control_end_s"])
                    self.assertEqual(len(log["post_det"]), len(log["post_t"]))
                    self.assertEqual(len(log["post_q"]), len(log["post_t"]))
                    self.assertEqual(str(log["why"]), "ball not seen for 1 frames" if lose_ball else "time")
                return
            policy.assert_called_once()
            expected_cm = calibrated_cm - offset if physical_zero else calibrated_cm
            np.testing.assert_allclose(policy.call_args.args[1][:2] * 8, expected_cm)
            np.testing.assert_array_equal(policy.call_args.args[1][4:9], np.zeros(5))
            robot.send_action.assert_called_once()
            cmd = robot.send_action.call_args.args[0]
            np.testing.assert_allclose([cmd[f"{j}.pos"] for j in run.JOINTS],
                                       self.hold + np.degrees(action * run.ACTION_SCALE))
            self.assertNotIn("gripper.pos", cmd)
            with np.load(next((Path(temp) / "logs").glob("*.npz"))) as log:
                np.testing.assert_allclose(log["home_deg"], self.home)
                np.testing.assert_allclose(log["hold_goal_deg"], self.hold)
                self.assertIn("vision_matrix", log)
                if physical_zero:
                    np.testing.assert_allclose(log["physical_zero_uw_cm"][-1], expected_cm)
                    np.testing.assert_allclose(log["corrected_uw_cm"][-1], calibrated_cm)
                    self.assertEqual(str(log["control_input"]), "physical_zero")

    def test_physical_zero_uses_first_marked_second_and_same_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.npz'
            matrix = np.eye(3, 2)
            t = np.arange(20) / 10
            positions = np.full((20, 2), 20.)
            positions[3:13] = [.3, -.6]
            positions[4] = np.nan
            np.savez(source, t=t, marker_times_s=[1.2, 1.8], corrected_uw_cm=positions, vision_matrix=matrix)
            zero, marker = self.run.load_physical_zero(source, matrix)
            np.testing.assert_allclose(zero, [.3, -.6])
            self.assertEqual(marker, 1.2)
            with self.assertRaises(ValueError):
                self.run.load_physical_zero(source, matrix + 1)

    def test_zeroed_loop_can_act_after_original_hits_ball_limit(self):
        from types import SimpleNamespace
        run = self.run
        limits = SimpleNamespace(lost=1, max_ball=2, max_dev=2)
        model = MagicMock(act_hist=2, train_args={})
        matrix = np.eye(3, 2)
        matrix[2] = [0, 3]
        zeroed_matrix = matrix.copy()
        zeroed_matrix[2] -= [0, 3]
        with patch.object(run, 'controller_action', return_value=np.ones(5) * .1):
            loops = []
            for calibration in (matrix, zeroed_matrix):
                est = MagicMock()
                est.update.return_value = np.zeros(4)
                loops.append(run.BalanceLoop(model, est, calibration, np.zeros(5), limits))
            for _ in range(6):
                results = [loop.step(np.array([.2, 0, 1, 1]), np.zeros(5), np.zeros(5)) for loop in loops]
            self.assertIn('ball estimate', results[0].stop_reason)
            self.assertIsNone(results[1].stop_reason)
            np.testing.assert_allclose(loops[0].target, 0)
            np.testing.assert_allclose(loops[1].target, .1 * run.ACTION_SCALE)
            self.assertTrue(results[1].send)

    def test_five_axis_checkpoint_uses_its_training_scale_for_every_joint(self):
        from types import SimpleNamespace
        settings = SimpleNamespace(lost=1, max_dev=25, max_ball=6)
        model = SimpleNamespace(act_hist=3, train_args={"action_scale": .009})
        est = MagicMock()
        est.update.return_value = np.zeros(4)
        loop = self.run.BalanceLoop(model, est, None, np.zeros(5), settings)
        action = np.array([.3, -.2, .5, -.6, .1])
        with patch.object(self.run, "controller_action", return_value=action):
            for _ in range(6):
                step = loop.step(np.array([.2, 0, 1, 1]), np.zeros(5), np.zeros(5))
        self.assertTrue(step.send)
        np.testing.assert_allclose(loop.target, action * .009)

    def test_tilt_feedback_returns_to_marked_goals_across_restarts(self):
        from types import SimpleNamespace
        det = np.array([.2, 0., 1., 1.])
        limits = SimpleNamespace(max_ball=2., max_dev=2.)
        neutral = np.radians([0., 0., .6, 0., -.35])
        loop = self.run.TiltFeedbackLoop(np.eye(3), 0., [.2, 0.], limits, neutral)
        for i in range(16):
            loop.step(det, (i//2)/15, i/30)
        np.testing.assert_allclose(loop.target, neutral)
        step = loop.step(np.zeros(4), .54, .55)
        self.assertFalse(step.send)
        self.assertIsNotNone(step.stop_reason)
        np.testing.assert_allclose(loop.target, neutral)

    def test_lateral_setpoint_returns_to_center_and_uses_physical_guard(self):
        from types import SimpleNamespace
        det = np.array([.2, 0., 1., 1.])
        loop = self.run.TiltFeedbackLoop(
            np.eye(3), 0., [.2, 0.], SimpleNamespace(max_ball=2., max_dev=2.),
            roll_reference_deg=(0., 0.), pitch_reference_deg=(0., 0.), lateral_step_mm=8.,
        )
        for i in range(6):
            first = loop.step(det, i/30, i/30, 0., 0.)
        self.assertTrue(first.send)
        self.assertEqual(loop.setpoint_right_mm, 8.)
        self.assertLess(first.action[4], 0.)
        self.assertTrue(loop.step(det, 3.18, 3.18, 0., 0.).send)
        self.assertEqual(loop.setpoint_right_mm, 0.)
        # 21 mm from physical center would be only 13 mm from the right setpoint.
        loop.armed = False
        loop.step_start = 4.
        far = loop.step(np.array([2.3, 0., 1., 1.]), 4.1, 4.1, 0., 0.)
        self.assertFalse(far.send)
        self.assertEqual(far.stop_reason, "ball centroid outside position limit")

    def test_marked_center_80mm_radial_boundary(self):
        from types import SimpleNamespace
        for cm, stopped in [((4., 0.), False), ((0., -7.99), False),
                            ((6., 0.), False), ((8., 0.), True), ((-6., 6.), True)]:
            with self.subTest(cm=cm):
                loop = self.run.TiltFeedbackLoop(
                    np.eye(3), 0., [1., -1.], SimpleNamespace(max_ball=8., max_dev=2.)
                )
                loop.armed = False
                det = np.array([cm[0]+1., cm[1]-1., 1., 1.])
                result = loop.step(det, .1, .1)
                self.assertEqual(result.send, not stopped)
                self.assertEqual(result.stop_reason is not None, stopped)

    def test_physical_zero_option_rejected_before_live_hardware_access(self):
        with patch('sys.argv', ['run_real', '--compare-physical-zero', 'source.npz']), \
             patch.object(self.run, 'open_camera') as cam, \
             patch.object(self.run, 'SOFollower') as robot, self.assertRaises(SystemExit) as exc:
            self.run.main()
        self.assertEqual(exc.exception.code, 2)
        cam.assert_not_called()
        robot.assert_not_called()
