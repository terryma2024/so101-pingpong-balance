import importlib.util
import os
import unittest

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("mujoco_warp") and os.getenv("SO101_TEST_CUDA"),
    "optional MJWarp CUDA test",
)
class CudaRetentionTest(unittest.TestCase):
    def test_roll_gain_scales_gpu_motion_for_each_world(self):
        from sim.retention_env import COUNT, HZ
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        worlds = [PulseEnv(), PulseEnv()]
        gains = [0.92, 1.17]
        for env, gain in zip(worlds, gains, strict=True):
            self.addCleanup(env.close)
            env.reset(
                seed=4,
                options={
                    "group": "nominal",
                    "roll_angle_gain": gain,
                    "start_counts": [2089, 2344],
                    "hold_counts": [2093, 2344],
                },
            )
        batch = WarpRelease(worlds[0], 1, worlds[1:])
        for _ in range(7):
            before = [w.enc[0] for w in batch.worlds]
            batch.step([[1, 0], [1, 0]], [False, False])
            targets = batch.targets.numpy()
            for j, w in enumerate(batch.worlds):
                self.assertAlmostEqual(
                    targets[j, 4] - w.q0[4],
                    (before[j] - w.start[0]) * gains[j] * COUNT,
                    places=6,
                )
                self.assertAlmostEqual(
                    targets[j, -2],
                    (w.enc[0] - before[j]) * gains[j] * COUNT * HZ,
                    places=6,
                )
        self.assertGreater(batch.worlds[0].enc[0] - 2089, 2)

    def test_push_spin_matches_cpu_for_each_gpu_world(self):
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        sources = []
        for ratio in (0.0, 0.5, 1.0):
            env = PulseEnv()
            self.addCleanup(env.close)
            env.reset(
                seed=77,
                options={
                    "group": "nominal",
                    "grade_deg": [0, 0],
                    "start_mm": [0, 0],
                    "velocity_mm_s": [0, 0],
                    "start_counts": [2089, 2344],
                    "hold_counts": [2089, 2344],
                    "nudge": (0.4, 60, 0),
                    "nudge_spin_ratio": ratio,
                },
            )
            sources.append(env)
        batch = WarpRelease(sources[0], 1, sources[1:])
        for _ in range(19):
            batch.step([[0, 0]] * 3, [False] * 3)
            for env in sources:
                env.step([0, 0])
        for env, world in zip(sources, batch.worlds, strict=True):
            self.assertEqual(world.nudge_state, "stationary")
            np.testing.assert_allclose(world.truth[-1], env.truth[-1], atol=0.2, rtol=0)
        displacement = [w.truth[-1][0] for w in batch.worlds]
        self.assertTrue(displacement[0] < displacement[1] < displacement[2])

    def test_fixed_and_pulsed_worlds_do_not_share_motor_or_contact_state(self):
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        source = PulseEnv()
        self.addCleanup(source.close)
        source.reset(
            seed=4,
            options={
                "group": "nominal",
                "grade_deg": [0, 0],
                "start_mm": [0, 0],
                "velocity_mm_s": [0, 0],
                "hold_counts": [2093, 2315],
                "roll_delay_ticks": 2,
                "horizon": 1.0,
            },
        )
        batch = WarpRelease(source, 2)
        self.assertIsNot(batch.worlds[0].roll_queue, batch.worlds[1].roll_queue)
        for tick in range(30):
            batch.step([[0, 0], [0, 0]], [False, tick == 0])
        first, second = batch.worlds
        self.assertEqual(first.low_ticks, 0)
        self.assertEqual(second.low_ticks, 9)
        self.assertTrue(batch.done.all())
        self.assertIsNone(first.fall_s)
        self.assertLess(np.linalg.norm(first.truth[-1]), 2.0)
        self.assertEqual(batch.device.alias, "cuda:0")

    def test_distinct_reliefs_match_individual_gpu_releases(self):
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        sources = []
        for i, profile in enumerate(("tip-low", "right-low")):
            source = PulseEnv(measured_domain=True)
            self.addCleanup(source.close)
            source.reset(
                seed=30 + i,
                options={
                    "group": "combined",
                    "profile": profile,
                    "start_mm": [15, 5],
                    "velocity_mm_s": [10, 12],
                    "slip_patch": [15, 5, 13, 0.3, 0.5],
                    "nudge": (0.2, 10, 5) if i else None,
                },
            )
            sources.append(source)
        singles = [WarpRelease(s, 1) for s in sources]
        batch = WarpRelease(sources[0], 1, sources[1:])
        for _ in range(15):
            batch.step([[0, 0]] * 2, [False] * 2)
            for i, single in enumerate(singles):
                single.step([[0, 0]], [False])
                a, b = batch.worlds[i], single.worlds[0]
                np.testing.assert_allclose(a.truth[-1], b.truth[-1], atol=0.10, rtol=0)
                self.assertEqual(a.nudge_state, b.nudge_state)
                self.assertEqual(a.hold_reason, b.hold_reason)
                self.assertTrue(a.patch_crossed)

    def test_camera_guard_latches_before_confirmed_physical_fall(self):
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        ref = PulseEnv()
        self.addCleanup(ref.close)
        ref.reset(
            seed=10416,
            options={
                "group": "nominal",
                "grade_deg": [-4, -3],
                "start_mm": [35, 8],
                "velocity_mm_s": [15, 0],
                "nudge": [0.2, 40, 10],
                "horizon": 6,
            },
        )
        batch = WarpRelease(ref, 1)
        while not batch.done[0]:
            batch.step([[0, 0]], [False])
        while True:
            _, _, fall, timeout, _ = ref.step([0, 0])
            if fall or timeout:
                break
        actual = batch.worlds[0]
        self.assertEqual(actual.hold_reason, "position")
        self.assertEqual(actual.guard_s, ref.guard_s)
        self.assertLess(actual.guard_s, actual.fall_s)
        self.assertAlmostEqual(actual.fall_s, ref.fall_s, delta=1 / 30)

    def test_analytic_contacts_and_full_collision_agree_on_fresh_releases(self):
        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        for group in ("nominal", "warp"):
            env = PulseEnv(measured_domain=True)
            self.addCleanup(env.close)
            env.reset(
                seed=30,
                options={
                    "group": group,
                    "start_mm": [12, 5],
                    "velocity_mm_s": [10, 12],
                    "horizon": 0.5,
                },
            )
            fast = WarpRelease(env, 2, certify_pairs=True)
            full = WarpRelease(env, 2)
            for tick in range(8):
                for batch in (fast, full):
                    batch.step([[0.5, 0.0], [0.0, 0.0]], [False, False])
                self.assertFalse(fast.broadphase.outside.numpy()[0])
                np.testing.assert_array_equal(
                    fast.status.numpy()[:, 3:5], full.status.numpy()[:, 3:5]
                )
                np.testing.assert_allclose(
                    fast.xyz.numpy(), full.xyz.numpy(), atol=0.15, rtol=0
                )
                np.testing.assert_allclose(
                    fast.data.qpos.numpy()[:, :6],
                    full.data.qpos.numpy()[:, :6],
                    atol=2e-5,
                    rtol=0,
                )

    def test_speculative_population_discards_uncertified_run(self):
        from unittest.mock import patch

        from sim import train_retention_pulse as training
        from sim.retention_device_population import device_scores
        from sim.retention_pulse import ROBUST_START, PulseEnv, RobustPulseController

        env = PulseEnv(measured_domain=True)
        self.addCleanup(env.close)
        cases = [{"seed": 84, "options": {"group": "nominal", "horizon": 0.2}}]
        rejected = []

        def violate_certificate(batch, sources, policy):
            if batch.broadphase is not None:
                batch.broadphase.bounds.zero_()
            result = device_scores(batch, sources, policy)
            rejected.append(result is None)
            return result

        with patch(
            "sim.retention_device_population.device_scores",
            side_effect=violate_certificate,
        ):
            result = training.warp_population(
                cases,
                [ROBUST_START] * 64,
                source_env=env,
                actor_type=RobustPulseController,
            )
        self.assertEqual(rejected, [True, False])
        np.testing.assert_allclose(result[:, 0, 0], 0.2)
        np.testing.assert_array_equal(result[:, 0, 1], 0)

    def test_hull_face_edge_and_floor_distances_match_native_geometry(self):
        import mujoco

        from sim.retention_mjwarp import WarpRelease
        from sim.retention_pulse import PulseEnv

        env = PulseEnv()
        self.addCleanup(env.close)
        env.reset(seed=43, options={"group": "nominal"})
        batch = WarpRelease(env, 1, certify_pairs=True)
        self.assertIsNotNone(batch.broadphase.spheres)
        m, d = env.m, env.d
        g = min(env.support_ids)
        mesh = m.geom_dataid[g]
        first = m.mesh_polyadr[mesh]
        ns = m.mesh_polynormal[first : first + m.mesh_polynum[mesh]]
        up = d.site_xmat[env.face_site].reshape(3, 3)[:, 2]
        rot = d.geom_xmat[g].reshape(3, 3)
        face = first + np.argmax(ns @ rot.T @ up)
        offset = m.mesh_polyvertadr[face]
        ids = m.mesh_polyvert[offset : offset + m.mesh_polyvertnum[face]]
        points = m.mesh_vert[m.mesh_vertadr[mesh] + ids]
        center = points.mean(axis=0)
        edge = points[:2].mean(axis=0)
        outward = edge - center
        outward /= np.linalg.norm(outward)
        radius = env.ball_radius
        normal = m.mesh_polynormal[face]
        checks = [
            (g, d.geom_xpos[g] + rot @ (center + 0.95 * radius * normal)),
            (
                g,
                d.geom_xpos[g]
                + rot @ (edge + radius * (0.4 * outward + 0.85 * normal)),
            ),
            (
                env.floor_geom,
                np.array([1.0, 1.0, d.geom_xpos[env.floor_geom, 2] + radius - 0.001]),
            ),
        ]
        for geom, position in checks:
            d.qpos[env.ball_qadr : env.ball_qadr + 3] = position
            mujoco.mj_forward(m, d)
            expected = mujoco.mj_geomDistance(m, d, geom, env.ball_geom, 1.0, None)
            self.assertLess(expected, 0)
            poses = batch.data.geom_xpos.numpy()
            poses[0, env.ball_geom] = position
            batch.data.geom_xpos.assign(poses)
            batch.broadphase.spheres.collide(batch.data)
            size = batch.data.nacon.numpy()[0]
            pairs = np.sort(batch.data.contact.geom.numpy()[:size], axis=1)
            match = np.all(pairs == sorted((geom, env.ball_geom)), axis=1)
            self.assertEqual(match.sum(), 1)
            actual = batch.data.contact.dist.numpy()[:size][match][0]
            self.assertAlmostEqual(actual, expected, delta=0.0001)
