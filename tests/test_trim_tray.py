import curses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from hardware import trim_tray


class TrimTrayTest(unittest.TestCase):
    def test_hot_elbow_exits_sampling_before_motor_write(self):
        bus = MagicMock()
        registers = {"Operating_Mode": {"wrist_flex": 0, "wrist_roll": 0},
                     "Max_Temperature_Limit": {"elbow_flex": 70}, "Torque_Enable": {"elbow_flex": 1},
                     "Present_Temperature": {"elbow_flex": 68}, "Status": {"elbow_flex": 0}}
        bus.sync_read.side_effect = lambda key, *args, **kwargs: registers[key]
        with self.assertRaisesRegex(SystemExit, "elbow_flex.*68°C.*卸力"):
            trim_tray.adjust(MagicMock(), bus, sample_label="中心")
        bus.write.assert_not_called()

    def run_keys(self, keys, *, reverse=False, reverse_roll=False, powered=True, **options):
        bus = MagicMock()
        bus.is_calibrated = True
        joints = ["wrist_flex", "wrist_roll"]
        bus.calibration = dict.fromkeys(joints, SimpleNamespace(range_min=894, range_max=3244))
        bus.motors = dict.fromkeys(joints, SimpleNamespace(model="servo"))
        bus.model_resolution_table = {"servo": 4096}
        registers = {"Operating_Mode": [0, 0], "Torque_Enable": [int(powered), 1],
                     "Goal_Position": [28.6, 2.8], "Present_Position": [31.2, 3.4],
                     "Status": [0, 0], "Present_Temperature": [49, 48], "Max_Temperature_Limit": [70, 70]}
        bus.sync_read.side_effect = lambda key, *args, **kwargs: dict(zip(joints, registers[key], strict=True))
        bus.read.side_effect = lambda key, joint, **kwargs: registers[key][joints.index(joint)]
        screen = MagicMock()
        screen.getmaxyx.return_value = (24, 80)
        screen.getch.side_effect = keys
        trim_tray.adjust(screen, bus, reverse, reverse_roll, **options)
        return [(call.args[1], round(call.args[2], 2)) for call in bus.write.call_args_list]

    def test_up_down_adjust_existing_goal_not_sagged_position(self):
        self.assertEqual(self.run_keys([curses.KEY_UP, curses.KEY_UP, curses.KEY_DOWN, ord("q")]),
                         [("wrist_flex", 27.6), ("wrist_flex", 26.6), ("wrist_flex", 27.6)])

    def test_quit_and_unrelated_keys_do_not_move_arm(self):
        self.assertEqual(self.run_keys([ord("x"), ord("q")]), [])

    def test_left_right_only_adjust_roll_interleaved_with_pitch(self):
        keys = [curses.KEY_LEFT, curses.KEY_UP, curses.KEY_RIGHT, curses.KEY_RIGHT, ord("q")]
        self.assertEqual(self.run_keys(keys), [("wrist_roll", 3.8), ("wrist_flex", 27.6),
                                              ("wrist_roll", 2.8), ("wrist_roll", 1.8)])

    def test_reverse_roll_preserves_pitch_mapping(self):
        self.assertEqual(self.run_keys([curses.KEY_RIGHT, curses.KEY_DOWN, ord("q")], reverse_roll=True),
                         [("wrist_roll", 3.8), ("wrist_flex", 29.6)])

    def test_reverse_mapping(self):
        self.assertEqual(self.run_keys([curses.KEY_UP, ord("q")], reverse=True), [("wrist_flex", 29.6)])

    def test_disarmed_wrist_blocks_trim(self):
        with self.assertRaises(RuntimeError):
            self.run_keys([curses.KEY_UP], powered=False)

    def test_sampling_enter_preserves_hold_and_limit_across_points(self):
        writes = self.run_keys([curses.KEY_DOWN, curses.KEY_LEFT, 10], sample_label="左 2 cm",
                               origin={"wrist_flex": 13.6, "wrist_roll": 2.8})
        self.assertEqual(writes, [("wrist_roll", 3.8)])
