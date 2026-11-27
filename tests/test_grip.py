import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hardware.grip import squeeze


class GripperBus:
    def __init__(self, enabled, position, goal):
        self.calibration = {"gripper": SimpleNamespace(range_min=0, range_max=1000, drive_mode=0)}
        self.is_calibrated = True
        self.position = position
        self.goal = goal
        self.enabled = enabled
        self.limit = 500
        self.commands = []
        self.enabled_at = []
        self.status = 0

    def read(self, key, motor, **kwargs):
        assert motor == "gripper"
        return {"Goal_Position": self.goal, "Present_Position": self.position, "Torque_Limit": self.limit,
                "Torque_Enable": self.enabled, "Operating_Mode": 0, "Status": self.status,
                "Present_Temperature": 50, "Max_Temperature_Limit": 70,
                "Present_Load": -max(0, 5 * (self.position - self.goal)) if self.enabled else 0}[key]

    def write(self, key, motor, value, **kwargs):
        assert motor == "gripper"
        if key == "Torque_Limit":
            self.limit = value
        elif key == "Goal_Position":
            self.commands.append(value)
            self.goal = value
        else:
            raise AssertionError(key)

    def enable_torque(self, motor, **kwargs):
        assert motor == "gripper"
        self.enabled_at.append(self.goal)
        self.enabled = True


@patch("hardware.grip.time.sleep")
class GripTest(unittest.TestCase):
    def test_cold_start_discards_stale_open_or_closed_goal_before_power(self, _):
        for stale in [0, 500]:
            bus = GripperBus(False, 100, stale)
            load = squeeze(bus, 70)
            self.assertEqual(bus.enabled_at, [100])
            self.assertTrue(all(b <= a for a, b in zip([100] + bus.commands, bus.commands)))
            self.assertEqual(load, 70)

    def test_retightening_preserves_existing_preload(self, _):
        bus = GripperBus(True, 100, 90)
        squeeze(bus, 70)
        self.assertEqual(bus.enabled_at, [])
        self.assertTrue(all(b < a for a, b in zip([90] + bus.commands, bus.commands)))
        bus.commands.clear()
        squeeze(bus, 70)
        self.assertEqual(bus.commands, [])

    def test_stale_open_goal_while_powered_stops_without_moving(self, _):
        bus = GripperBus(True, 100, 180)
        with self.assertRaises(RuntimeError):
            squeeze(bus, 70)
        self.assertEqual(bus.commands, [])

    def test_closure_stops_at_calibrated_limit(self, _):
        bus = GripperBus(True, 5, 5)
        with self.assertRaises(RuntimeError):
            squeeze(bus, 70)
        self.assertEqual(bus.commands, [4, 3, 2, 1, 0])

    def test_fault_blocks_torque_and_position_writes(self, _):
        bus = GripperBus(False, 100, 0)
        bus.status = 32
        with self.assertRaises(RuntimeError):
            squeeze(bus, 70)
        self.assertEqual(bus.enabled_at, [])
        self.assertEqual(bus.commands, [])
