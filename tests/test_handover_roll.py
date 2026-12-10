import unittest

import numpy as np

from hardware.servo_play import LoadedPositionServo
from sim.handover_roll import advance_servos


class HandoverRollTests(unittest.TestCase):
    def test_single_push_requires_ten_second_return_and_sixty_seconds_on_fan(self):
        from sim.handover_roll import SinglePushTask

        task = SinglePushTask(2)
        xy = np.zeros((2, 2))
        for tick in range(31):
            xy[1, 0] = tick % 2
            rows = task.observe_before_step(xy, np.full(2, tick))
            self.assertEqual(rows.tolist(), [0] if tick == 30 else [])
        xy[:] = [20.1, 0.]
        task.observe_after_step(xy)
        np.testing.assert_array_equal(task.exited, [True, False])
        xy[:] = 0.
        for _ in range(301):
            task.observe_after_step(xy)
        self.assertEqual(task.longest_center_samples[0], 301)  # exactly 10 seconds
        xy[:] = [20.1, 0.]
        for _ in range(100):
            task.observe_after_step(xy)
        xy[:] = 0.
        for _ in range(302):
            task.observe_after_step(xy)
        xy[:] = [20.1, 0.]
        for _ in range(1800 - 1 - 301 - 100 - 302):
            task.observe_after_step(xy)
        self.assertFalse(task.success.any())  # exactly 60 seconds after settling
        task.observe_after_step(xy)
        self.assertTrue(task.success[0])  # best dwell persists after leaving the circle
        self.assertFalse(task.success[1])
        task.reset([0])
        self.assertFalse(task.success.any())
        self.assertEqual(task.longest_center_samples[0], 0)

    def test_batched_registers_match_live_limited_inverse_across_reversals(self):
        lower = np.array([-.4, .1, .62, -.05, -.6])
        upper = np.array([.42, 2.89, 4.62, 2.6, .67])
        preload = np.array([0., 1.67, 1.93, 2.6, .67])
        servo = LoadedPositionServo(lower, upper, -preload, 3., .344)
        reg = -preload[None].copy()
        q = np.zeros_like(reg)
        for desired in np.repeat([[0., .1, 1., -2., .8], [.6, -2., -.7, 2., -1.]], 12, axis=0):
            live = servo.command(desired, q[0])
            reg = advance_servos(desired[None], q, reg, -preload, lower, upper, .344)
            np.testing.assert_allclose(reg[0], live)
            q += .7 * (np.clip(q, reg + lower, reg + upper) - q)

    def test_stop_at_eighty_mm_in_truth_or_delayed_observation(self):
        import json
        from pathlib import Path
        from sim.handover_roll import HandoverRoll

        calibration = Path(__file__).resolve().parents[1] / "hardware/my_follower_loaded_play.json"
        timing = np.column_stack([np.arange(20)/30, np.zeros((20, 2))])
        env = HandoverRoll(3, 8, json.loads(calibration.read_text()), timing)
        env.p[:] = [[79., 0.], [48., 64.], [0., 0.]]
        env.camhist[2] = [0., -80.]
        env.stiction[:] = np.inf
        _, ended = env.step(np.zeros((3, 5)))
        np.testing.assert_array_equal(ended, [False, True, True])

    def test_center_is_static_and_external_push_causes_excursion(self):
        from pathlib import Path
        import json
        from sim.handover_roll import HandoverRoll

        calibration = Path(__file__).resolve().parents[1] / "hardware/my_follower_loaded_play.json"
        timing = np.column_stack([np.arange(20)/30, np.zeros((20,2))])
        env = HandoverRoll(8,14,json.loads(calibration.read_text()),timing)
        initial = env.p.copy()
        zero = np.zeros((8,5))
        for _ in range(30):
            reward, ended = env.step(zero)
        np.testing.assert_array_equal(env.p, initial)
        self.assertFalse(ended.any())
        self.assertEqual(env.observation().shape, (8,34))
        env.push(env.rows, np.full(8,50.), np.arange(8)*np.pi/4)
        for _ in range(12):
            env.step(zero)
        self.assertTrue((np.linalg.norm(env.p-initial,axis=1)>10.).all())

    def test_tracking_observations_follow_control_ticks_and_clear_on_partial_reset(self):
        import json
        from pathlib import Path
        from sim.handover_roll import HandoverRoll
        from sim.handover_observation import update_ball_average
        calibration = Path(__file__).resolve().parents[1] / "hardware/my_follower_loaded_play.json"
        timing = np.column_stack([np.arange(20)/30, np.zeros((20,2))])
        env = HandoverRoll(2, 8, json.loads(calibration.read_text()), timing, register_limit=5., tracking_obs=True)
        start = env.observation()
        self.assertEqual(start.shape, (2,41))
        np.testing.assert_array_equal(start[:,29:], 0.)
        env.step(np.ones((2,5)))
        after = env.observation()
        np.testing.assert_allclose(after[:,29:31], update_ball_average(0., start[:,:2]), atol=1.e-8)
        np.testing.assert_allclose(after[:,31:36], ((env.reg-env.hold)-env.q)/5., atol=1.e-7)
        np.testing.assert_array_equal(env.observation(), after)
        env.reset([0])
        np.testing.assert_array_equal(env.observation()[0,29:], 0.)
        np.testing.assert_array_equal(env.observation()[1], after[1])
