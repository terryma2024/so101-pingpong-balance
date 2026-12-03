import unittest

import numpy as np


class FanRecoveryTest(unittest.TestCase):
    def test_manual_pushes_are_additive_in_the_fan_plane_and_can_repeat(self):
        from sim.fan_recovery import FanRecoveryEnv

        env = FanRecoveryEnv(ball_noise=0, max_latency=0)
        self.addCleanup(env.close)
        env.reset(seed=19411, options={"start_settled": True, "automatic_push": False})
        self.assertTrue(env.trial.ready)
        for _ in range(3):
            _, _, _, _, info = env.step(np.zeros(5))
            self.assertFalse(info["pushed"])

        _, _, u, w = env.blade_frame()
        velocity = env.d.qvel[env.ball_vadr : env.ball_vadr + 3]
        for angle, axis in ((0.0, u), (np.pi / 2, w)):
            before = velocity.copy()
            env.manual_push(angle, 0.05)
            np.testing.assert_allclose(velocity - before, 0.05 * axis, atol=1e-12)
            self.assertTrue(env.trial.pushed)
            self.assertFalse(env.trial.recovered)
            self.assertEqual(env.push_tick, env.t)
        env.reset(seed=19411, options={"start_settled": True})
        _, _, _, _, info = env.step(np.zeros(5))
        self.assertTrue(info["pushed"])

    def test_stationary_motion_without_an_exit_never_counts_as_recovery(self):
        from sim.fan_recovery import RecoveryTrial

        trial = RecoveryTrial()
        for _ in range(31):
            trial.observe([0.0, 0.0])
        self.assertTrue(trial.ready)
        trial.push()
        for _ in range(35):
            trial.observe([0.0, 0.0])
        self.assertFalse(trial.recovered)
        trial.observe([0.016, 0])
        for _ in range(30):
            trial.observe([0.005, 0])
        self.assertFalse(trial.recovered)
        trial.observe([0.005, 0])
        self.assertTrue(trial.recovered)
        trial.observe([0.012, 0])
        self.assertFalse(trial.recovered)

    def test_five_axes_change_five_physical_targets_and_push_requires_rest(self):
        from sim.fan_recovery import FanRecoveryEnv

        env = FanRecoveryEnv(act_hist=3, ball_noise=0, max_latency=0)
        obs, _ = env.reset(seed=8, options={"direction": 0.0, "speed": 0.062})
        self.assertEqual(obs.shape, (29,))
        before = env.d.ctrl[env.act_ids].copy()
        env.step([0.1, -0.2, 0.3, -0.4, 0.5])
        np.testing.assert_allclose(
            env.d.ctrl[env.act_ids] - before,
            env.action_scale * np.array([0.1, -0.2, 0.3, -0.4, 0.5]),
        )
        env.reset(seed=8, options={"direction": 0.0, "speed": 0.062})
        for _ in range(30):
            _, _, end, _, info = env.step(np.zeros(5))
            self.assertFalse(end)
            self.assertFalse(info["pushed"])
        for _ in range(60):
            _, _, _, _, info = env.step(np.zeros(5))
            if info["pushed"]:
                break
        self.assertTrue(info["pushed"])
        self.assertLessEqual(info["push_start_mm"], 10.0)
        env.close()

    def test_recorded_camera_holds_last_frame_and_keeps_the_five_axis_observation(self):
        from sim.fan_recovery import FanRecoveryEnv

        env = FanRecoveryEnv(recorded_camera=True, max_latency=0)
        obs, _ = env.reset(seed=653)
        first_position = obs[:2].copy()
        following, *_ = env.step(np.zeros(5))
        self.assertEqual(following.shape, (29,))
        np.testing.assert_array_equal(first_position, following[:2])
        env.close()
