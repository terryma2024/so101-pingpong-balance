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
