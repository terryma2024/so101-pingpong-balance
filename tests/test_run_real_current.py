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

    def check_first_live_command(self, physical_zero=False, observe=False, lose_ball=False):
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
                np.savez(source, t=np.arange(10)/10, marker_times_s=[.9], vision_matrix=matrix,
                         corrected_uw_cm=np.tile(offset, (10, 1)))
                args += ["--physical-zero", str(source)]
            if observe:
                args += ["--seconds", ".48", "--observe-after", ".2", "--lost", "1", "--max-dev", "20"]
            stack.enter_context(patch("sys.argv", args))
            mock("SOFollower", return_value=robot)
            mock("open_camera", return_value=cam)
            mock("load_controller", return_value=MagicMock(act_hist=3))
            mock("load_est")
            mock("EstRunner").return_value.update.return_value = np.zeros(4)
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
            expected_cm = matrix[2] - offset if physical_zero else matrix[2]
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
                    np.testing.assert_allclose(log["corrected_uw_cm"][-1], matrix[2])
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
        model = MagicMock(act_hist=2)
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

    def test_physical_zero_option_rejected_before_live_hardware_access(self):
        with patch('sys.argv', ['run_real', '--compare-physical-zero', 'source.npz']), \
             patch.object(self.run, 'open_camera') as cam, \
             patch.object(self.run, 'SOFollower') as robot, self.assertRaises(SystemExit) as exc:
            self.run.main()
        self.assertEqual(exc.exception.code, 2)
        cam.assert_not_called()
        robot.assert_not_called()
