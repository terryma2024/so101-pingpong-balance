import unittest

import numpy as np

from sim.retention_env import RetentionEnv


class MovingFanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = RetentionEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_moving_roll_continues_only_past_slack_in_the_current_direction(self):
        env = self.env
        for follow, target in ((None, 2084), (0.25, 2087)):
            opts = {"roll_follow_counts": follow}
            env.reset(seed=3, options=opts)
            env.pars[:, 0] = [13, 14, 5, 7, 0.3]
            env.enc[0], env.plateau[0] = 2079, 2084
            delta = env._wrist_motion(np.array([2092, env.plateau[1]]))
            self.assertEqual(env.plateau[0], target)
            self.assertAlmostEqual(delta[0], 0.3 * (target - 2079))
        for encoder, plateau, goal, expected in (
            (2085, 2084, 2074, 2081),
            (2084, 2084, 2074, 2084),
            (2083, 2084, 2088, 2084),
        ):
            env.enc[0], env.plateau[0] = encoder, plateau
            env._wrist_motion(np.array([goal, env.plateau[1]]))
            self.assertEqual(env.plateau[0], expected)

    def run_case(self, options, action):
        env = self.env
        obs, _ = env.reset(seed=3, options=options)
        goal_at_guard = None
        reward = 0.0
        for k in range(400):
            obs, r, terminal, timeout, _ = env.step(action(k))
            self.assertTrue(np.all(np.isfinite(obs)))
            reward += r
            if env.hold_reason and goal_at_guard is None:
                goal_at_guard = env.goal.copy()
            if goal_at_guard is not None:
                np.testing.assert_array_equal(env.goal, goal_at_guard)
            if terminal or timeout:
                return reward
        self.fail("did not end")

    def test_local_spin_matches_rolling_and_supports_normal_axis(self):
        env = self.env
        for grade in ([0, 0], [2.2, -3.5]):
            opt = {"grade_deg": grade, "velocity_mm_s": [24, 16], "spin_ratio": 1}
            env.reset(seed=7, options=opt)
            angular = slice(env.ball_vadr + 3, env.ball_vadr + 6)
            rolling = env.d.qvel[angular].copy()
            del opt["spin_ratio"]
            omega = [-0.016 / env.ball_radius, 0.024 / env.ball_radius, 0.7]
            env.reset(seed=7, options=dict(opt, spin_local_rad_s=omega))
            _, n, _, _ = env.blade_frame()
            np.testing.assert_allclose(
                env.d.qvel[angular], rolling + 0.7 * n, atol=1e-9
            )
        for extra in (
            {"spin_ratio": 1, "spin_local_rad_s": [1, 2, 3]},
            {"spin_local_rad_s": [1, 2]},
            {"spin_local_rad_s": [1, np.nan, 3]},
        ):
            with self.assertRaisesRegex(ValueError, "three finite"):
                env.reset(seed=7, options=extra)

    def test_grade_keeps_ball_and_wrist_rotates(self):
        opt = {
            "group": "nominal",
            "start_mm": [5, 0],
            "velocity_mm_s": [0, 0],
            "grade_deg": [0, -1.25],
            "horizon": 8.68,
        }
        self.assertAlmostEqual(self.run_case(opt, lambda k: [0, 0]), 8.68)
        self.assertLess(np.linalg.norm(self.env.truth[-1] - [5, 0]), 1.0)
        self.run_case(opt, lambda k: [1, 0] if k < 8 else [0, 0])
        self.assertGreater(self.env.enc[0] - self.env.start[0], 5)
        angle = np.rad2deg(
            np.arcsin(self.env.d.site("tray_fan_center").xmat.reshape(3, 3)[2, 0])
        )
        self.assertGreater(angle, 0.4)

    def test_latched_guard_keeps_measuring_until_actual_loss(self):
        opt = {
            "group": "nominal",
            "start_mm": [39.0, 0],
            "velocity_mm_s": [180.0, 5.0],
            "grade_deg": [-1.0, 0.0],
            "horizon": 10,
        }
        score = self.run_case(opt, lambda k: [1, -1])
        self.assertEqual(self.env.hold_reason, "position")
        self.assertGreater(score, self.env.guard_s + 0.1)
        self.assertAlmostEqual(score, self.env.fall_s)

    def test_shape_changes_trajectory_with_matched_seed(self):
        opt = {
            "group": "nominal",
            "start_mm": [12.0, 11.0],
            "velocity_mm_s": [25.0, 7.0],
            "horizon": 1.2,
        }
        self.run_case(dict(opt, shape=(0.0, 0.0, 0.0)), lambda k: [0, 0])
        flat = self.env.truth[-1].copy()
        self.run_case(dict(opt, shape=(0.0007, 0.3, 1.0)), lambda k: [0, 0])
        self.assertGreater(np.linalg.norm(self.env.truth[-1] - flat), 1.0)

    def test_center_offset_alone_activates_surface_and_preserves_rim_height(self):
        env = self.env
        opt = {"group": "nominal", "shape": (0, 0, 0), "start_mm": [0, 0]}
        env.reset(seed=7, options=opt)
        q = slice(env.ball_qadr, env.ball_qadr + 3)
        flat = env.d.qpos[q].copy()
        env.reset(seed=7, options=dict(opt, center_offset_m=-0.0005))
        self.assertEqual(env.support_ids, set(env.curved))
        normal = env.blade_frame()[1]
        np.testing.assert_allclose(env.d.qpos[q] - flat, -0.0005 * normal, atol=1e-12)
        field = env.m.hfield_data.reshape(25, 25)
        np.testing.assert_allclose(field[[0, -1]], 0.5)
        np.testing.assert_allclose(field[:, [0, -1]], 0.5)
        self.assertLess(field[12, 12], 0.5)
        env.reset(seed=7, options=opt)
        self.assertEqual(env.support_ids, set(env.flat))

    def test_asymmetric_interior_anchors_rim_and_places_ball_on_field(self):
        from sim.retention_surface import RELIEF, surface_height

        e = self.env
        opt = {"group": "nominal", "shape": [0, 0, 0], "start_mm": [20, -10]}
        e.reset(seed=17, options=opt)
        b = e.ball_qadr
        original = e.d.qpos[b : b + 3].copy()
        coeff = [0.00032, -0.00016]
        e.reset(seed=17, options=dict(opt, interior_tilt_m=coeff))
        field = e.m.hfield_data.reshape(25, 25)
        self.assertEqual(e.support_ids, set(e.curved))
        np.testing.assert_allclose(field[[0, -1]], 0.5)
        np.testing.assert_allclose(field[:, [0, -1]], 0.5)
        self.assertEqual(field[12, 12], 0.5)
        dh = surface_height(0.020, -0.010, 0, 0, 0, interior_tilt=coeff)
        self.assertAlmostEqual(dh, (field[10, 16] - 0.5) * 2 * RELIEF, places=9)
        np.testing.assert_allclose(
            e.d.qpos[b : b + 3] - original, e.blade_frame()[1] * dh, atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "two finite"):
            e.reset(seed=17, options=dict(opt, interior_tilt_m=[1]))
        e.reset(seed=17, options=dict(opt, interior_tilt_m=[0, 0]))
        self.assertEqual(e.support_ids, set(e.flat))

    def test_local_height_correction_matches_release_and_mesh_grid(self):
        from sim.retention_surface import RELIEF, surface_height

        e = self.env
        opt = {"group": "nominal", "shape": [0, 0, 0], "start_mm": [-30, 15]}
        e.reset(seed=81, options=opt)
        b = e.ball_qadr
        pos = e.d.qpos[b : b + 3].copy()
        coeff = [0.00021, 0, 0, 0, -0.00013, 0, 0, 0, 0.00019]
        e.reset(seed=81, options=dict(opt, local_relief_m=coeff))
        self.assertEqual(e.support_ids, set(e.curved))
        field = e.m.hfield_data.reshape(25, 25)
        dh = surface_height(-0.030, 0.015, 0, 0, 0, local_relief=coeff)
        self.assertAlmostEqual((field[15, 6] - 0.5) * 2 * RELIEF, dh, places=9)
        np.testing.assert_allclose(
            e.d.qpos[b : b + 3] - pos, e.blade_frame()[1] * dh, atol=1e-12
        )
        self.assertEqual(field[12, 12], 0.5)
        self.assertEqual(field[0, 15], 0.5)
        with self.assertRaisesRegex(ValueError, "nine finite"):
            e.reset(seed=81, options=dict(opt, local_relief_m=[0] * 8))

    def test_measured_profiles_reproduce_transverse_heights(self):
        from sim.retention_surface import TRANSECTS, measured_profile

        for name, (outer, axis, inner) in TRANSECTS.items():
            points = np.zeros((3, 2))
            points[:, axis] = [-0.04, 0, 0.04]
            grade, height = measured_profile(name, *points.T)
            estimated = (
                np.mean(outer)
                + (1000 * points) @ np.tan(np.deg2rad(grade))
                + 1000 * height
            )
            np.testing.assert_allclose(estimated, inner, atol=1.0e-9)

    def test_relief_factor_preserves_grade_and_places_ball_on_updated_surface(self):
        env = self.env
        options = {
            "group": "combined",
            "profile": "right-low",
            "profile_scale": 0.8,
            "lateral_grade_offset": 0.35,
            "start_mm": [0, 0],
            "shape": [0, 0, 0],
        }
        env.reset(seed=37, options=options)
        grade = env.grade.copy()
        field = env.m.hfield_data.copy()
        q = slice(env.ball_qadr, env.ball_qadr + 3)
        ball = env.d.qpos[q].copy()
        env.reset(seed=37, options=dict(options, profile_relief_factor=0.5))
        np.testing.assert_array_equal(env.grade, grade)
        np.testing.assert_allclose(
            env.m.hfield_data - 0.5, (field - 0.5) / 2, atol=1e-7
        )
        # The measured centre is 1 mm above the outer plane before placement scaling.
        normal = env.blade_frame()[1]
        np.testing.assert_allclose(env.d.qpos[q] - ball, -0.0004 * normal, atol=1e-12)

    def test_chord_profile_preserves_ruler_points_and_outer_collar(self):
        from sim.retention_surface import measured_profile

        x = np.array([-0.06, -0.045, -0.04, 0.0, 0.04, 0.045, 0.06])
        original = measured_profile("right-low", x, 0)[1]
        for mix in (0.5, 1.0):
            np.testing.assert_allclose(
                measured_profile("right-low", x, 0, mix)[1], original
            )
        x = np.array([0.0, 0.01, 0.04])
        chord = measured_profile("right-low", x, 0, 1.0)[1]
        self.assertAlmostEqual(chord[1], 0.75 * chord[0] + 0.25 * chord[2])
        self.assertNotAlmostEqual(chord[1], measured_profile("right-low", x, 0)[1][1])

    def test_missing_frame_latches_while_ball_remains_supported(self):
        opt = {
            "group": "nominal",
            "start_mm": [1, 1],
            "velocity_mm_s": [0, 0],
            "horizon": 1.0,
            "occlusion": (0.2, 0.35),
            "slip_patch": [0, 0, 8, 0.3, 0.5],
        }
        self.assertAlmostEqual(self.run_case(opt, lambda k: [0, 0]), 1.0)
        self.assertEqual(self.env.hold_reason, "missing")
        self.assertTrue(self.env.patch_crossed)
        self.assertIsNone(self.env.fall_s)

    def test_delayed_push_has_post_impulse_motion(self):
        opt = {
            "group": "nominal",
            "start_mm": [0, 0],
            "velocity_mm_s": [0, 0],
            "horizon": 1.2,
            "nudge": (0.4, 55.0, 0.0),
        }
        self.run_case(opt, lambda k: [0, 0])
        self.assertEqual(self.env.nudge_state, "stationary")
        self.assertGreater(self.env.truth[-1][0], 5.0)

    def test_no_frame_at_release_holds_from_start(self):
        self.run_case(
            {"group": "nominal", "horizon": 0.5, "occlusion": (0, 0.4)},
            lambda k: [1, 1],
        )
        self.assertEqual(self.env.hold_reason, "missing")
        np.testing.assert_array_equal(self.env.goal, [2093, 2319])

    def test_radial_guard_includes_boundary(self):
        env = self.env
        env.reset(seed=7, options={"group": "nominal", "start_mm": [36.0, 48.0]})
        env.camera = (np.array([1 / 30]), np.array([0.0]), np.zeros((1, 2)))
        env.samples.clear()
        env.guard_s = env.hold_reason = None
        env.next_frame = 0.0
        env._observe()
        self.assertEqual(env.guard_s, 0.0)

    def test_archived_pose_outside_current_window_keeps_its_hold_target(self):
        self.run_case(
            {
                "group": "nominal",
                "hold_counts": [2066, 2320],
                "start_counts": [2074, 2353],
                "horizon": 0.3,
            },
            lambda k: [1.0, 1.0],
        )
        self.assertEqual(self.env.hold_reason, "launch_window")
        self.assertEqual(self.env.stop_time, 0.0)
        np.testing.assert_array_equal(self.env.goal, [2066, 2320])

    def test_residual_quiet_preload_takes_up_slack_without_encoder_motion(self):
        from sim.retention_contact import Contact
        from sim.retention_residual import ResidualEnv

        env = ResidualEnv()
        try:
            env.reset(
                seed=7,
                options={
                    "group": "nominal",
                    "start_mm": [0.0, 0.0],
                    "velocity_mm_s": [0.0, 0.0],
                    "grade_deg": [0.0, 0.0],
                    "lateral_grade_offset": 0.0,
                    "contact": Contact(0.08, 0.0003, 0.0008),
                    "horizon": 1.0,
                },
            )
            for _ in range(30):
                env.step([1.0, 1.0])
            np.testing.assert_array_equal(env.enc, env.start)
            np.testing.assert_array_equal(env.goal, [2093, env.start[1] - 2])
        finally:
            env.close()

    def test_airborne_at_deadline_lands_back_on_fan(self):
        env = self.env
        env.reset(
            seed=3,
            options={
                "group": "nominal",
                "start_mm": [0.0, 0.0],
                "velocity_mm_s": [0.0, 0.0],
                "horizon": 0.1,
            },
        )
        env.step([0.0, 0.0])
        env.d.qvel[env.ball_vadr : env.ball_vadr + 3] += 0.6 * env.blade_frame()[1]
        for k in range(12):
            _, _, fall, timeout, _ = env.step([0.0, 0.0])
            self.assertFalse(fall)
            if timeout:
                self.assertGreater(k, 1)
                break
        else:
            self.fail("ball did not land again")

    def test_curved_face_allows_crossing_core_to_rim(self):
        for direction in ([1.0, 0.0], [0.0, 1.0], [-1.0, -0.7]):
            v = np.array(direction)
            self.run_case(
                {
                    "group": "warp",
                    "grade_deg": [0.0, 0.0],
                    "shape": (0.0003, 0.2, 0.3),
                    "start_mm": 53 * v,
                    "velocity_mm_s": 180 * v,
                    "spin_ratio": 1.0,
                    "horizon": 1.5,
                },
                lambda k: [0.0, 0.0],
            )
            self.assertIsNotNone(self.env.fall_s)
            self.assertGreater(np.max(abs(self.env.last_contact_xy)), 65.0)
