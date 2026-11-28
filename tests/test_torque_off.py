import importlib.util
import json
from pathlib import Path
import runpy
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires hardware extra")
class TorqueOffTest(unittest.TestCase):
    def setUp(self):
        self.pose = json.loads((Path(__file__).resolve().parents[1] / "hardware/my_follower_park.json").read_text())
        self.target = self.pose["position_deg"]
        self.q = {j: v + 6 for j, v in self.target.items()}
        self.bus = MagicMock()
        self.bus.is_calibrated = True
        self.bus.motors = {j: SimpleNamespace(model="servo") for j in [*self.q, "gripper"]}
        self.bus.model_resolution_table = {"servo": 4096}
        self.bus.calibration = dict.fromkeys(self.q, SimpleNamespace(range_min=0, range_max=4095))
        self.power = dict.fromkeys([*self.q, "gripper"], 1)
        def read(key, motors=None, **kw):
            regs = {"Present_Position": self.q, "Torque_Enable": self.power, "Status": dict.fromkeys(self.power, 0),
                    "Operating_Mode": dict.fromkeys(self.power, 0), "Present_Temperature": dict.fromkeys(self.power, 50),
                    "Max_Temperature_Limit": dict.fromkeys(self.power, 70)}
            return {j: regs[key][j] for j in (motors or regs[key])}
        self.bus.sync_read.side_effect = read
        self.bus.sync_write.side_effect = lambda key, values: self.q.update(values)
        self.bus.disable_torque.side_effect = lambda motors=None: self.power.update(dict.fromkeys(motors or self.power, 0))

    def run_cli(self, *args):
        with (patch("lerobot.robots.so_follower.so_follower.SOFollower", return_value=SimpleNamespace(bus=self.bus)),
              patch("sys.argv", ["torque_off", "--port", self.pose["port_by_id"], *args]), patch("time.sleep")):
            runpy.run_module("hardware.torque_off", run_name="__main__")

    def test_returns_five_axes_before_disabling(self):
        joint = "shoulder_lift"
        self.q[joint] = self.target[joint] + 60
        initial = self.q[joint]
        self.run_cli()
        for j in self.target:
            self.assertAlmostEqual(self.q[j], self.target[j])
        self.assertTrue(self.bus.sync_write.called)
        self.assertTrue(all(set(c.args[1]) == set(self.q) for c in self.bus.sync_write.call_args_list))
        positions = [initial] + [c.args[1][joint] for c in self.bus.sync_write.call_args_list]
        peak_speed = max(abs(b - a) for a, b in zip(positions, positions[1:])) / 0.05
        self.assertGreater(peak_speed, 14)
        self.assertLessEqual(peak_speed, 15)
        self.assertFalse(any(self.power.values()))

    def test_refuses_release_when_position_does_not_follow(self):
        self.bus.sync_write.side_effect = None
        with self.assertRaises((RuntimeError, SystemExit)):
            self.run_cli()
        self.bus.disable_torque.assert_not_called()

    def test_partially_powered_arm_stays_held(self):
        self.power["elbow_flex"] = 0
        with self.assertRaises(RuntimeError):
            self.run_cli()
        self.bus.enable_torque.assert_not_called()
        self.bus.sync_write.assert_not_called()
        self.bus.disable_torque.assert_not_called()

    def test_already_unpowered_never_moves(self):
        self.power = dict.fromkeys(self.power, 0)
        self.run_cli()
        self.bus.enable_torque.assert_not_called()
        self.bus.sync_write.assert_not_called()

    def test_immediate_and_gripper_only_never_move_arm(self):
        for args in [("--immediate",), ("gripper",)]:
            self.power = dict.fromkeys(self.power, 1)
            self.run_cli(*args)
            self.bus.sync_write.assert_not_called()
            self.assertEqual(self.power["shoulder_lift"], int(args == ("gripper",)))
