import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the hardware extra")
class DropoutTest(unittest.TestCase):
    def test_loaded_ppo_sees_measured_register_gap_and_previous_ball_average(self):
        from hardware.run_real import BalanceLoop
        from sim.handover_observation import update_ball_average
        model = SimpleNamespace(train_args={"action_scale":.006,"command_span_deg":2.5,"tracking_obs":True}, act_hist=3)
        limits = SimpleNamespace(lost=4,max_ball=6.,max_dev=3.)
        loop = BalanceLoop(model,None,np.eye(3,2),np.zeros(5),limits)
        loop.armed = False
        q = np.radians([0.,-.5,.4,.2,0.])/.2
        register = np.array([.1,-2.,0.,.7,.2])
        with patch("hardware.run_real.controller_action",return_value=np.zeros(5)) as actor:
            for _ in range(2):
                loop.step(np.array([.2,0.,1.,1.]),q,np.zeros(5),camera_position_cm=np.array([1.2,-.8]),
                          register_change_deg=register)
            first, second = [call.args[1] for call in actor.call_args_list]
            self.assertEqual(first.shape,(41,))
            np.testing.assert_array_equal(first[29:31],0.)
            np.testing.assert_allclose(second[29:31],update_ball_average(0.,first[:2]))
            np.testing.assert_allclose(second[31:36],(register-np.degrees(q*.2))/5.)

    def test_missing_sphere_keeps_registers_until_seen_or_guard(self):
        from hardware.run_real import BalanceLoop
        model=SimpleNamespace(train_args={'action_scale':.006,'command_span_deg':2.5},act_hist=3)
        guard=SimpleNamespace(lost=4,max_ball=6.,max_dev=3.)
        with patch('hardware.run_real.controller_action',return_value=np.ones(5)*.25) as lookup:
            loop=BalanceLoop(model,None,np.eye(3,2),np.zeros(5),guard)
            loop.armed=False
            def step(ok):
                return loop.step(np.array([.2,0,1,ok]),np.zeros(5),np.zeros(5),camera_position_cm=np.zeros(2))
            self.assertTrue(step(True).send)
            held=loop.target.copy()
            for _ in range(3):
                result=step(False)
                self.assertFalse(result.send)
                self.assertIsNone(result.stop_reason)
                np.testing.assert_array_equal(loop.target, held)
            self.assertEqual(lookup.call_count,1)
            self.assertTrue(step(True).send)
            for _ in range(4):
                result=step(False)
            self.assertIsNotNone(result.stop_reason)
            self.assertTrue(loop.armed)
