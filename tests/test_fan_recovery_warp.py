import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("mujoco_warp"), "requires the MJWarp extra"
)
class FanRecoveryWarpTest(unittest.TestCase):
    def test_varied_worlds_match_native_state_and_refresh_independently(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("requires CUDA")
        from sim.fan_recovery import FanRecoveryEnv
        from sim.fan_recovery_warp import FanRecoveryWarp

        settings = {
            "variations": "all",
            "ball_noise": 0,
            "max_latency": 0,
            "max_steps": 50,
        }
        batch = FanRecoveryWarp(3, seed=0, **settings)
        self.addCleanup(batch.close)
        batch.reset()
        refs = [FanRecoveryEnv(**settings) for _ in range(3)]
        for i, env in enumerate(refs):
            self.addCleanup(env.close)
            env.reset(seed=i)
        batch.envs[0].max_steps = refs[0].max_steps = 9
        before = [env.variation.record() for env in batch.envs]
        self.assertEqual(len({r["surface"] for r in before}), 3)
        for _ in range(16):
            batch.step(np.zeros((3, 5)))
            for actual, ref in zip(batch.envs, refs):
                _, _, term, trunc, _ = ref.step(np.zeros(5))
                if term or trunc:
                    ref.reset()
                np.testing.assert_allclose(
                    actual.d.qpos[actual.q_adr], ref.d.qpos[ref.q_adr], atol=3e-4
                )
                np.testing.assert_allclose(
                    actual.ball_in_blade()[:2], ref.ball_in_blade()[:2], atol=8e-4
                )
        self.assertNotEqual(batch.envs[0].variation.record(), before[0])
        self.assertEqual([env.variation.record() for env in batch.envs[1:]], before[1:])
        for i, env in enumerate(refs):
            np.testing.assert_allclose(
                batch.model.opt.gravity.numpy()[i], env.m.opt.gravity
            )
            np.testing.assert_array_equal(
                batch.model.hfield_data.numpy().reshape(3, -1)[i], env.m.hfield_data
            )
            np.testing.assert_allclose(
                batch.model.actuator_biasprm.numpy()[i],
                env.m.actuator_biasprm,
                atol=1e-6,
            )

    def test_five_joint_commands_follow_native_dynamics_across_a_push_and_reset(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("requires CUDA")
        from sim.fan_recovery import FanRecoveryEnv
        from sim.fan_recovery_warp import FanRecoveryWarp

        settings = {
            "act_hist": 3,
            "ball_noise": 0.12,
            "max_latency": 0,
            "training": False,
            "max_steps": 50,
        }
        batch = FanRecoveryWarp(2, seed=81, **settings)
        refs = [FanRecoveryEnv(**settings) for _ in range(2)]
        cpu = [e.reset(seed=81 + i)[0] for i, e in enumerate(refs)]
        np.testing.assert_allclose(batch.reset(), cpu, atol=1.0e-6)
        for tick in range(50):
            commands = np.zeros((2, 5), np.float32)
            if 33 <= tick <= 41:
                commands[:] = [[0.2, 0.3, -0.4, 0.2, -0.3], [-0.2, 0.1, 0.3, -0.4, 0.2]]
            obs, _, done, timeout, final, episodes = batch.step(commands)
            for i, env in enumerate(refs):
                native, _, term, trunc, info = env.step(commands[i])
                self.assertEqual(bool(done[i] or timeout[i]), term or trunc)
                actual = final[i] if term or trunc else obs[i]
                np.testing.assert_allclose(actual[4:9], native[4:9], atol=0.012)
                np.testing.assert_allclose(actual[:2] * 80, native[:2] * 80, atol=2.5)
                if tick == 32:
                    self.assertTrue(info["pushed"])
                    self.assertTrue(batch.envs[i].trial.pushed)
        self.assertEqual(len(episodes), 2)
        self.assertTrue(all(e.t == 0 for e in batch.envs))
        batch.close()
