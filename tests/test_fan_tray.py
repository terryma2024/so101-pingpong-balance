import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from math import cos, pi, sin

import mujoco
import numpy as np

from perception.detector import detect
from sim import fan_tray
from sim.env import ARM_JOINTS, BalanceEnv


class FanTrayTest(unittest.TestCase):
    def test_optional_rim_rise_joins_at_the_core_and_preserves_thickness(self):
        from sim.retention_surface import fan_spec

        for rise in (-0.0012, 0, 0.0012):
            spec = fan_spec(rise)
            for i in (0, 12, 24, 48, 72):
                vertices = np.array(spec.mesh(f"rim_{i}").uservert).reshape(-1, 3)
                lower, upper = vertices[:4], vertices[4:8]
                np.testing.assert_allclose(upper[:, 2] - lower[:, 2], 0.00171, atol=1e-8)
                np.testing.assert_allclose(upper[[0, 3], 2], 0.00171 / 2, atol=1e-8)
                if i % 24 == 0:
                    self.assertAlmostEqual(upper[1, 2], 0.00171 / 2 + rise, places=8)

        spec = fan_spec(0.0006, rim_width_m=0.008)
        for i in (0, 12):
            base = np.array(spec.mesh(f"rim_{i}").uservert).reshape(-1, 3)[4:8]
            band = np.array(spec.mesh(f"rim_{i}_edge").uservert).reshape(-1, 3)[4:8]
            np.testing.assert_allclose(base[[1, 2]], band[[0, 3]], atol=1e-8)
            np.testing.assert_allclose(base[:, 2], 0.00171 / 2, atol=1e-8)
            np.testing.assert_allclose(band[[1, 2], 2], 0.00171 / 2 + 0.0006, atol=1e-8)

    def test_right_lobe_profile_matches_core_rim_and_neighbor(self):
        from sim.retention_surface import fan_spec

        profile = [0.0006, 0.085, 0.014, 0.013, 0.024]
        plain = fan_spec()
        shaped = fan_spec(right_profile=profile)

        def upper(spec, name, n):
            return np.asarray(spec.mesh(name).uservert).reshape(-1, 3)[n : 2 * n]

        orig = upper(plain, "rim_0", 4)
        np.testing.assert_allclose(
            upper(shaped, "rim_0_facet_0_0", 3)[0], orig[0], atol=1e-8
        )
        np.testing.assert_allclose(
            upper(shaped, "rim_0_facet_5_0", 3)[1:], orig[1:3], atol=1e-8
        )
        self.assertLess(upper(shaped, "rim_0_facet_2_0", 3)[1, 2], orig[1, 2])
        np.testing.assert_array_equal(
            upper(shaped, "rim_24", 4), upper(plain, "rim_24", 4)
        )
        with self.assertRaisesRegex(ValueError, "invalid right lobe"):
            fan_spec(right_profile=[0, 0.08, 0, 0, 0.01])

    def test_measured_mount_recovers_laser_span_and_camera_after_reset(self):
        env = BalanceEnv(tray="fan", measured_mount=True, domain_rand=True, cam_rand=0)
        self.addCleanup(env.close)
        q = np.deg2rad([0.571, -36.879, 15.692, 24.615, 3.912 - 90])
        for seed in (0, 1):
            env.reset(seed=seed, options={"initial_q": q})
            gripper = env.d.body("gripper")
            camera_offset = gripper.xmat.reshape(3, 3).T @ (
                env.d.body("wrist_camera").xpos - gripper.xpos
            )
            self.assertLess(camera_offset[0], -0.06)
            self.assertLess(abs(camera_offset[1]), 0.01)
            np.testing.assert_allclose(
                env.m.body("moving_jaw_so101_v1").pos, [-0.0188, 0.0202, -0.0234]
            )
            delta = env.d.site("tray_fan_center").xpos - env.d.joint("wrist_flex").xanchor
            self.assertAlmostEqual(np.linalg.norm(delta[:2]), .224, places=5)
            np.testing.assert_allclose(env.m.cam_pos[env.cam_id], [-.05509071, .00559121, -.03356655], atol=1e-8)
            np.testing.assert_allclose(env.m.cam_quat[env.cam_id], [.69290750, -.19895008, -.17494755, .67059035], atol=1e-8)
        with self.assertRaises(ValueError):
            BalanceEnv(tray="paddle", measured_mount=True)

    def test_residual_tilt_is_relative_to_starting_face_and_fixed_during_episode(self):
        for limit in (0., 1.):
            env = BalanceEnv(tray="fan", residual_tilt_deg=limit)
            self.addCleanup(env.close)
            samples = []
            for seed in range(50):
                obs, _ = env.reset(seed=seed)
                _, _, across, along = env.blade_frame()
                gravity = env.m.opt.gravity.copy()
                self.assertAlmostEqual(np.linalg.norm(gravity), 9.81)
                angles = np.rad2deg(np.arcsin(-np.array([across, along]) @ gravity / 9.81))
                self.assertTrue(np.all(abs(angles) <= limit + 1e-9))
                self.assertEqual(obs.shape, env.observation_space.shape)
                samples.append(angles)
                env.step(np.full(5, .5))
                np.testing.assert_array_equal(env.m.opt.gravity, gravity)
            if limit:
                self.assertTrue(np.all(np.min(samples, axis=0) < -.5))
                self.assertTrue(np.all(np.max(samples, axis=0) > .5))
                self.assertTrue(np.any(np.linalg.norm(samples, axis=1) < 1e-9))
            env.reset(seed=49)
            np.testing.assert_array_equal(env.m.opt.gravity, gravity)

    def test_recorded_elbow_bias_uses_current_gain_with_servo_randomization(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "center.npz"
            q = np.array([.6, -37., 16., 25., 4.])
            hold = q - [0, 0, 5., 0, 0]
            np.savez(path, joint_names=ARM_JOINTS, home_deg=q, hold_goal_deg=hold)
            env = BalanceEnv(tray="fan", session_center=path, session_elbow_bias=True,
                             domain_rand=True, servo_rand=True)
            self.addCleanup(env.close)
            for seed in (0, 1):
                env.reset(seed=seed)
                aid = env.act_ids[2]
                self.assertAlmostEqual(env.m.actuator_biasprm[aid, 0],
                                       env.m.actuator_gainprm[aid, 0] * np.deg2rad(5))
                np.testing.assert_allclose(env.d.ctrl[env.act_ids], env.session_hold)

    def test_wrist_detector_distinguishes_ball_from_brown_handle(self):
        env = BalanceEnv(tray="fan", obs_mode="image", grip_rot_deg=0)
        self.addCleanup(env.close)
        env.reset(seed=0, options={"initial_q": env.home_q})
        centre, normal, across, along = env.blade_frame()
        for offset in (None, (0, 0), (-0.04, 0), (0.04, 0), (0, -0.04)):
            with self.subTest(offset=offset):
                pos = centre + [0, 0, -2] if offset is None else (
                    centre + normal * (env.ball_radius + env.half_thickness)
                    + offset[0] * across + offset[1] * along)
                env.d.qpos[env.ball_qadr:env.ball_qadr+3] = pos
                mujoco.mj_forward(env.m, env.d)
                d = detect(env._render())
                if offset is None:
                    np.testing.assert_array_equal(d, np.zeros(4))
                    continue
                # Object IDs are used only to verify the RGB detector's selected ball.
                renderer = env._renderer
                renderer.enable_segmentation_rendering()
                try:
                    renderer.update_scene(env.d, camera=env.cam_id)
                    ids = renderer.render()
                finally:
                    renderer.disable_segmentation_rendering()
                y, x = np.where((ids[..., 0] == env.ball_geom) &
                                (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM))
                self.assertEqual(d[3], 1)
                np.testing.assert_allclose((d[:2]+1) * [64, 48], [x.mean(), y.mean()], atol=2)

    def test_session_home_uses_recorded_preload_and_fitted_pitch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "center.npz"
            q = np.array([0.6, -37., 16.3, 24.35, 4.1])
            hold = np.array([0.1, -37., 10.86, 21.71, 4.35])
            np.savez(path, joint_names=ARM_JOINTS[::-1], home_deg=q[::-1], hold_goal_deg=hold[::-1])
            env = BalanceEnv(tray="fan", wrist_model="my_follower", session_center=path)
            try:
                for seed in (0, 1):
                    obs, _ = env.reset(seed=seed)
                    np.testing.assert_allclose(obs[4:9], 0.)
                    np.testing.assert_allclose(np.degrees(env.d.qpos[env.q_adr]), q - [0, 0, 0, 0, 90])
                    env.step(np.zeros(5))
                    np.testing.assert_allclose(np.degrees(env.d.ctrl[env.act_ids]), hold - [0, 0, 0, 0, 90])
                    self.assertAlmostEqual(env.m.actuator_gainprm[env.act_ids[3], 0], 9.8)
                    self.assertAlmostEqual(env.m.actuator_biasprm[env.act_ids[3], 1], -9.8)
                    self.assertAlmostEqual(env.m.dof_frictionloss[env.v_adr[3]], .2320419)
            finally:
                env.close()

    def test_independent_initial_angles_and_hold_survive_first_zero_action(self):
        env = BalanceEnv(tray="fan")
        try:
            measured = env.home_q.copy()
            hold = measured.copy()
            hold[3] -= np.deg2rad(1.5)
            env.reset(options={"initial_q": measured, "hold_target": hold})
            np.testing.assert_array_equal(env.d.qpos[env.q_adr], measured)
            np.testing.assert_array_equal(env.d.ctrl[env.act_ids], hold)
            env.step(np.zeros(5))
            np.testing.assert_array_equal(env.d.ctrl[env.act_ids], hold)
            env.reset(seed=1)
            np.testing.assert_array_equal(env.d.ctrl[env.act_ids], env.d.qpos[env.q_adr])
        finally:
            env.close()

    def test_mass_and_collision_outline(self):
        model = mujoco.MjModel.from_xml_path(str(fan_tray.MODEL))
        self.assertAlmostEqual(model.body("paddle").mass.item(), 0.03448, places=8)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        site = model.site("fan_center").id
        centre = data.site_xpos[site]
        axes = data.site_xmat[site].reshape(3, 3)
        com_in_face = axes.T @ (data.xipos[model.body("paddle").id] - centre)
        np.testing.assert_allclose(com_in_face, [0, -0.00957616, 0.00039271], atol=1e-7)
        collision_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)

        # At 95 mm the ball is over material at each lobe and over air at each notch.
        for i in range(8):
            angle = i * pi / 4
            origin = centre + axes @ [0.095*cos(angle), 0.095*sin(angle), 0.02]
            depth = mujoco.mj_ray(model, data, origin, -axes[:, 2], collision_group,
                                  True, -1, np.zeros(1, dtype=np.int32))
            if i % 2:
                self.assertLess(depth, 0)
            else:
                self.assertAlmostEqual(depth, 0.02-fan_tray.THICKNESS/2, places=6)

    def test_ball_mass_and_playing_surface(self):
        for tray, mass, half_thickness in [("paddle", 0.0027, 0.008), ("fan", 0.00275, 0.000855)]:
            with self.subTest(tray=tray):
                env = BalanceEnv(tray=tray, grip_rot_deg=-90, ball_start_speed=0)
                try:
                    obs, info = env.reset(seed=7)
                    self.assertAlmostEqual(env.m.body("ball").mass.item(), mass)
                    self.assertAlmostEqual(info["ball_h"], half_thickness + 0.023)
                    self.assertAlmostEqual(obs[0], info["ball_u"] / 0.08)
                    for _ in range(5):
                        _, _, fell, _, info = env.step(np.zeros(5))
                        self.assertFalse(fell)
                    self.assertAlmostEqual(info["ball_h"], half_thickness + 0.02, delta=0.001)
                finally:
                    env.close()
