import unittest

import numpy as np


class FanRecoveryTest(unittest.TestCase):
    def test_learned_increment_respects_remaining_axis_travel(self):
        import torch
        from sim.ppo import ActorCritic
        actor = ActorCritic(41,balanced_commands=True,increment_ratio=7.25)
        observation = torch.zeros(41)
        with torch.no_grad():
            torch.testing.assert_close(actor.dist(observation).mean, torch.zeros(5))
            observation[:2] = 1.
            observation[-5:] = torch.tensor([1.,-1.,1.,-1.,.5])
            after = observation[-5:] + actor.dist(observation).mean/7.25
        self.assertTrue(torch.all(after.abs()<=1.))

    def test_handover_policy_starts_neutral_and_sees_pending_commands(self):
        import torch
        from sim.fan_recovery import FanRecoveryEnv
        from sim.ppo import ActorCritic

        env = FanRecoveryEnv(ball_noise=0, max_latency=4, command_span_deg=2.5)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=17)
        self.assertEqual(obs.shape, (34,))
        np.testing.assert_array_equal(obs[-5:], np.zeros(5))
        env._delay_buf = [np.zeros(5)] * 4
        action = np.array([.1, -.2, .3, -.4, .5])
        obs, *_ = env.step(action)
        np.testing.assert_allclose(obs[-5:], action * env.action_scale / np.radians(2.5))
        np.testing.assert_array_equal(env._q_target, env.session_hold)
        actor = ActorCritic(34, balanced_commands=True)
        with torch.no_grad():
            actor.actor[-1].bias.fill_(.7)
        x = torch.zeros(34)
        torch.testing.assert_close(actor.dist(x).mean, torch.zeros(5))
        x[-5:] = torch.tensor([1., -1., .5, -.25, 0.])
        torch.testing.assert_close(actor.dist(x).mean, -x[-5:])
        obs, _ = env.reset(seed=18)
        np.testing.assert_array_equal(obs[-5:], np.zeros(5))

    def test_variations_preserve_commands_and_change_physical_equilibrium(self):
        from sim.fan_recovery import FanRecoveryEnv
        from sim.retention_surface import RELIEF

        envs = {
            mode: FanRecoveryEnv(variations=mode, ball_noise=0, max_latency=0)
            for mode in ("none", "tilt", "return", "surface", "all")
        }
        for env in envs.values():
            self.addCleanup(env.close)
            env.reset(seed=12, options={"automatic_push": False})
        base, varied = envs["none"], envs["all"]
        sample = varied.variation
        np.testing.assert_array_equal(
            envs["tilt"].variation.table_deg, sample.table_deg
        )
        self.assertTrue(np.all(abs(sample.table_deg) < 0.25))
        np.testing.assert_array_equal(
            envs["return"].variation.return_deg, sample.return_deg
        )
        for mode in ("return", "surface"):
            np.testing.assert_allclose(envs[mode].m.opt.gravity, base.m.opt.gravity)
        np.testing.assert_allclose(varied.m.opt.gravity, envs["tilt"].m.opt.gravity)
        self.assertGreater(
            np.linalg.norm(varied.m.opt.gravity - base.m.opt.gravity), 0.001
        )
        self.assertAlmostEqual(
            np.linalg.norm(varied.m.opt.gravity), base.gravity_strength
        )
        np.testing.assert_allclose(varied.m.hfield_data, envs["surface"].m.hfield_data)
        np.testing.assert_allclose(
            (varied.m.hfield_data - base.m.hfield_data) * (2 * RELIEF),
            sample.height_grid().ravel(),
            atol=1e-9,
        )
        for env in envs.values():
            np.testing.assert_array_equal(env.d.ctrl[env.act_ids], base.session_hold)
        for env in (base, envs["return"]):
            for _ in range(45):
                env.step(np.zeros(5))
        returned = envs["return"]
        np.testing.assert_allclose(
            np.degrees(returned.d.qpos[returned.q_adr] - base.d.qpos[base.q_adr]),
            sample.return_deg,
            atol=0.005,
        )

    def test_surface_profiles_have_physical_amplitudes_and_a_continuous_join(self):
        from sim.fan_variations import GRID_X, GRID_Y, FanVariation

        rng = np.random.default_rng(129)
        shapes = set()
        quadrants = set()
        for _ in range(50):
            variation = FanVariation.sample(rng, "all")
            h = variation.height_grid()
            shapes.add(variation.surface)
            quadrants.add(tuple(np.sign(variation.table_deg)))
            self.assertTrue(0.0001 <= np.max(abs(h)) <= 0.00035)
            self.assertTrue(np.all(h[[0, -1], :] == 0) and np.all(h[:, [0, -1]] == 0))
            peak = np.unravel_index(abs(h).argmax(), h.shape)
            point = np.array([GRID_X[peak], GRID_Y[peak]])
            if variation.surface == "directional_sag":
                self.assertGreater(
                    point @ [np.cos(variation.angle), np.sin(variation.angle)], 0.02
                )
            else:
                self.assertLess(np.linalg.norm(point - variation.centre), 0.004)
            self.assertEqual(np.sign(h[peak]), 1 if variation.surface == "bump" else -1)
        self.assertEqual(shapes, {"directional_sag", "dip", "bump"})
        self.assertEqual(len(quadrants), 4)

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
        trial.observe([0.026, 0])
        for _ in range(30):
            trial.observe([0.005, 0])
        self.assertFalse(trial.recovered)
        trial.observe([0.005, 0])
        self.assertTrue(trial.recovered)
        trial.observe([0.022, 0])
        self.assertFalse(trial.recovered)

    def test_continuous_hold_uses_elapsed_ticks_after_each_push(self):
        from sim.fan_recovery import RecoveryTrial

        trial = RecoveryTrial()
        trial.begin_push([0., 0.])
        for _ in range(1810):
            trial.observe([.001, 0.])
        self.assertEqual(trial.longest_center_s, 0.)
        trial.observe([.025, 0.])
        for _ in range(1801):
            trial.observe([.020, 0.])
        self.assertEqual(trial.longest_center_s, 60.)
        trial.observe([.021, 0.])
        trial.observe([0., 0.])
        self.assertEqual(trial.longest_center_s, 60.)
        for _ in range(1801):
            trial.observe([0., 0.])
        self.assertGreater(trial.longest_center_s, 60.)
        trial.begin_push([0., 0.])
        self.assertEqual(trial.longest_center_s, 0.)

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
