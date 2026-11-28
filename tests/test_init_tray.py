import importlib.util
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class InitTrayTest(unittest.TestCase):
    def test_retighten_preserves_preload_only_when_powered_and_at_reference(self):
        tray, bus = self.tray, self.bus
        bus.calibration = dict.fromkeys(tray.JOINTS, SimpleNamespace(range_min=0, range_max=4095))
        bus.motors = dict.fromkeys(tray.JOINTS, SimpleNamespace(model="servo"))
        self.registers.update(Operating_Mode=dict.fromkeys(tray.JOINTS, 0),
                              Max_Temperature_Limit={"elbow_flex": 70})
        self.goals["elbow_flex"] = 10.857
        for powered in (True, False):
            with self.subTest(powered=powered):
                bus.reset_mock()
                self.registers["Torque_Enable"]["elbow_flex"] = int(powered)
                bus.enable_torque.side_effect = lambda *a, **kw: self.registers["Torque_Enable"].update(elbow_flex=1)
                with (patch.object(tray, "SOFollower", return_value=SimpleNamespace(bus=bus)),
                      patch.object(tray, "squeeze", return_value=72), patch.object(tray, "ramp") as move,
                      patch.object(tray.time, "sleep"), patch("sys.argv", ["init_tray", "--retighten"])):
                    tray.main()
                self.assertEqual(bus.sync_write.called, not powered)
                self.assertEqual(move.called, not powered)
                bus.write.assert_not_called()

    def test_manual_from_current_pose_skips_motor_setup(self):
        tray, bus = self.tray, self.bus
        self.registers.update(Operating_Mode=dict.fromkeys(tray.JOINTS, 0),
                              Max_Temperature_Limit={"elbow_flex": 70})
        with (patch.object(tray, "SOFollower", return_value=SimpleNamespace(bus=bus)),
              patch.object(tray.sys.stdin, "isatty", return_value=True),
              patch.object(tray.sys.stdout, "isatty", return_value=True),
              patch("curses.wrapper") as keys, patch.object(tray, "squeeze") as clamp,
              patch("sys.argv", ["init_tray", "--manual"])):
            tray.main()
        from hardware.trim_tray import adjust
        keys.assert_called_once_with(adjust, bus)
        clamp.assert_not_called()
        bus.write.assert_not_called()
        bus.sync_write.assert_not_called()
        bus.enable_torque.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def test_retighten_reaches_arm_preset_and_leaves_torque_enabled(self):
        from hardware import init_tray

        target = json.loads(Path(init_tray.__file__).with_name("my_follower_tray_goals.json").read_text())
        bus = MagicMock()
        bus.calibration = dict.fromkeys(target, SimpleNamespace(range_min=0, range_max=4095))
        bus.motors = dict.fromkeys(target, SimpleNamespace(model="servo"))
        bus.model_resolution_table = {"servo": 4096}
        positions = dict(init_tray.BALANCED_POSE, elbow_flex=17.0, wrist_roll=2.857143)
        goals = target.copy()
        def apply_step(key, joint, goal, **kwargs):
            self.assertIn(joint, ("elbow_flex", "wrist_roll"))
            self.assertLessEqual(abs(goal - goals[joint]), 0.450001)
            positions[joint] += goal - goals[joint]
            goals[joint] = goal
        bus.write.side_effect = apply_step
        registers = {"Goal_Position": goals, "Present_Position": positions, "Torque_Enable": dict.fromkeys([*target, "gripper"], 1)}
        bus.sync_read.side_effect = lambda key, *args, **kwargs: registers.get(key, {})
        bus.read.side_effect = lambda key, joint, **kw: 7.1 if joint == "gripper" else goals[joint]
        with (patch.object(init_tray, "SOFollower", return_value=SimpleNamespace(bus=bus)),
              patch.object(init_tray, "squeeze", return_value=70) as clamp,
              patch.object(init_tray, "ramp") as move,
              patch.object(init_tray.time, "sleep"), patch("sys.argv", ["init_tray", "--retighten"])):
            init_tray.main()
        self.assertAlmostEqual(positions["elbow_flex"], init_tray.BALANCED_POSE["elbow_flex"], delta=0.35)
        self.assertAlmostEqual(positions["wrist_roll"], init_tray.BALANCED_POSE["wrist_roll"], delta=0.35)
        self.assertEqual(clamp.call_count, 2)
        self.assertGreaterEqual(sum(c.args[0] == "Present_Position" for c in bus.sync_read.call_args_list), 13)
        move.assert_called_once()
        self.assertEqual(move.call_args.args[2], 15.0)
        commanded = move.call_args.args[1]
        self.assertEqual(commanded.keys(), target.keys())
        for joint in target:
            self.assertAlmostEqual(commanded[joint], target[joint])
        bus.enable_torque.assert_called_once_with(init_tray.JOINTS, num_retry=2)
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def setUp(self):
        from hardware import init_tray

        self.tray = init_tray
        self.positions = init_tray.BALANCED_POSE.copy()
        self.goal = 23.2
        self.bus = MagicMock()
        self.bus.calibration = {init_tray.PITCH: SimpleNamespace(range_min=0, range_max=4095)}
        self.bus.motors = {init_tray.PITCH: SimpleNamespace(model="servo")}
        self.bus.model_resolution_table = {"servo": 4096}
        self.goals = dict(self.positions, wrist_flex=self.goal)
        self.registers = {"Goal_Position": self.goals, "Present_Position": self.positions, "Torque_Enable": dict.fromkeys(init_tray.JOINTS + ["gripper"], 1),
                          "Present_Temperature": {"elbow_flex": 55}, "Status": {"elbow_flex": 0}}
        self.bus.sync_read.side_effect = lambda key, *args, **kwargs: self.registers[key]
        self.bus.read.side_effect = lambda *args, **kwargs: self.goal

    def trim(self):
        with patch.object(self.tray.time, "sleep"):
            self.tray.trim_pose(self.bus, self.tray.BALANCED_POSE, {"elbow_flex": 70})

    def test_corrects_either_direction_using_current_preload(self):
        pitch = self.tray.PITCH
        for offset in (-1, 1):
            with self.subTest(offset=offset):
                self.positions[pitch] = self.tray.BALANCED_POSE[pitch] + offset
                self.bus.reset_mock()
                self.goals[pitch] = self.goal = 23.2

                def move(key, joint, goal, **kwargs):
                    self.assertEqual((key, joint), ("Goal_Position", pitch))
                    self.assertLessEqual(abs(goal - self.goal), 0.450001)
                    self.positions[pitch] += goal - self.goal
                    self.goals[pitch] = self.goal = goal

                self.bus.write.side_effect = move
                self.trim()
                self.assertTrue(self.bus.write.called)
                self.assertLessEqual(abs(self.positions[pitch] - self.tray.BALANCED_POSE[pitch]), 0.15)

    def test_stalled_pitch_cannot_report_success(self):
        self.positions[self.tray.PITCH] += 0.18
        with self.assertRaisesRegex(RuntimeError, "未稳定"):
            self.trim()
        self.assertEqual(self.bus.write.call_count, 15)

    def test_recovers_small_pitch_error_after_reversal_with_quantized_goals(self):
        pitch = self.tray.PITCH
        self.positions[pitch] = 25.318681318681318
        self.goals[pitch] = 23.736263736263737
        tick = 360 / 4095

        def move(key, joint, goal, **kwargs):
            previous = self.goals[joint]
            self.assertLessEqual(abs(goal - previous), 0.450001)
            self.goals[joint] = previous + int((goal - previous) / tick) * tick
            self.positions[joint] = max(self.positions[joint], self.goals[joint])

        self.bus.write.side_effect = move
        self.trim()
        self.assertAlmostEqual(self.positions[pitch], 25.495, delta=0.15)

    def test_other_axis_or_temperature_fault_stops_before_writing(self):
        self.positions["shoulder_pan"] += 0.5
        with self.assertRaisesRegex(RuntimeError, "shoulder_pan"):
            self.trim()
        self.positions.update(self.tray.BALANCED_POSE)
        self.registers["Present_Temperature"]["elbow_flex"] = 68
        with self.assertRaisesRegex(RuntimeError, "温度"):
            self.trim()
        self.bus.write.assert_not_called()
