import unittest
import numpy as np
from hardware.servo_play import LoadedPositionServo

class LoadedPositionServoTest(unittest.TestCase):
    def test_rest_preload_and_bounded_reversal(self):
        hold = np.array([2.,-37.,12.,24.,2.])
        actual = hold + 1.
        cal = LoadedPositionServo(np.full(5, -.5),np.full(5,2.),hold,3.,.3)
        np.testing.assert_array_equal(cal.command(actual,actual),hold)
        for _ in range(20):
            goals = cal.command(actual + 1.,actual)
        np.testing.assert_allclose(goals,actual + 1.5)
        previous = goals.copy()
        for _ in range(30):
            goals = cal.command(actual - 5.,actual)
            self.assertTrue(np.all(abs(goals-previous) <= .30001))
            previous = goals.copy()
        np.testing.assert_allclose(goals,hold-3.)

    def test_loaded_wrist_can_take_up_play_and_track_a_small_negative_target(self):
        home = np.zeros(5)
        hold = np.full(5, -.088)
        servo = LoadedPositionServo(np.full(5, -.05), np.full(5, 2.60), hold, 3., .18,
                                    home=home, register_limit=5.)
        desired = np.full(5, -1.1)
        measured = home.copy()
        previous = hold.copy()
        for _ in range(110):
            register = servo.command(desired, measured)
            self.assertLessEqual(np.abs(register - previous).max(), .180001)
            self.assertLessEqual(np.abs(register - hold).max(), 5.)
            measured += .59 * (np.clip(measured, register-.05, register+3.15)-measured)
            previous = register
        self.assertLess(np.abs(desired - measured).max(), .20)
        self.assertLess((register - hold).max(), -3.0)
        for _ in range(120):
            register = servo.command(home, measured)
            measured += .59 * (np.clip(measured, register-.05, register+3.15)-measured)
        self.assertLess(np.abs(measured).max(), .20)

    def test_extended_registers_check_measured_and_desired_excursion(self):
        zeros = np.zeros(5)
        servo = LoadedPositionServo(zeros, np.ones(5), zeros, 3., .18, home=zeros, register_limit=5.)
        for desired, measured in [(zeros, zeros+3.01), (zeros-3.01, zeros), (zeros, zeros+np.nan)]:
            with self.assertRaises(ValueError):
                servo.command(desired, measured)
        np.testing.assert_array_equal(servo.goal, zeros)
