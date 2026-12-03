import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "optional MJWarp backend")
class DevicePolicyTest(unittest.TestCase):
    def test_gpu_policy_kernels_follow_scalar_feedback_on_identical_camera_truth(self):
        import warp as wp

        from sim import retention_device_population as gpu
        from sim import retention_pulse as pulse

        rng = np.random.default_rng(941)
        for actor, low, high in (
            (pulse.PulseController, pulse.LOW, pulse.HIGH),
            (pulse.LaunchPulseController, pulse.LAUNCH_LOW, pulse.LAUNCH_HIGH),
            (pulse.RobustPulseController, pulse.ROBUST_LOW, pulse.ROBUST_HIGH),
        ):
            lanes = [pulse.PulseEnv() for _ in range(3)]
            gains = rng.uniform(low, high, (len(lanes), len(low)))
            controllers = [actor(g) for g in gains]
            for lane in lanes:
                self.addCleanup(lane.close)
                lane.reset(
                    seed=713,
                    options={
                        "group": "nominal",
                        "horizon": 6,
                        "start_mm": [2, 4],
                        "hold_counts": [2091, 2315],
                    },
                )
            with wp.ScopedDevice("cpu"):
                size = len(lanes)
                pop = gpu.create_population(
                    SimpleNamespace(size=size, source=lanes[0]), lanes[:1], gains
                )
                targets = wp.zeros((size, 7), dtype=float)
                status = wp.zeros((size, 6), dtype=int)
                loss = wp.zeros(size, dtype=wp.vec2)
                for tick in range(120):
                    wp.launch(gpu._targets, size, inputs=[pop, targets])
                    state = pop.lanes.numpy()
                    for i, (lane, controller) in enumerate(zip(lanes, controllers)):
                        action = (
                            (0, 0) if lane.hold_reason else controller.step(lane.obs())
                        )
                        cmd = lane._pulse_action(action, controller.started == tick)
                        lane.enc += lane._command_wrist(cmd)
                        np.testing.assert_array_equal(state["goal"][i], lane.goal)
                        np.testing.assert_allclose(
                            state["encoder"][i], lane.enc, atol=1e-8, rtol=0
                        )
                        self.assertEqual(
                            state["pulse"][i],
                            -1 if controller.started is None else controller.started,
                        )
                    xyz = np.array(
                        [
                            [
                                15 * np.sin(tick / 8 + i),
                                (65 if i == 1 and tick > 60 else 21)
                                * np.sin(tick / 12),
                                0,
                            ]
                            for i in range(size)
                        ],
                        dtype=np.float32,
                    )
                    wp.launch(
                        gpu._observe,
                        size,
                        inputs=[pop, status, wp.array(xyz, dtype=wp.vec3), loss],
                    )
                    state = pop.lanes.numpy()
                    for i, lane in enumerate(lanes):
                        lane.tick += 1
                        lane.truth.append(xyz[i, :2].astype(float))
                        lane._observe()
                        lane._record_low_target()
                        np.testing.assert_allclose(
                            state["velocity"][i], lane.est_v, atol=1e-8, rtol=0
                        )
                        self.assertEqual(bool(state["held"][i]), bool(lane.hold_reason))
                        self.assertEqual(bool(state["latched"][i]), lane.latched_low)
