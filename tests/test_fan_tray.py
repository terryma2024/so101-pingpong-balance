import unittest
from math import cos, pi, sin

import mujoco
import numpy as np

from sim import fan_tray
from sim.env import BalanceEnv


class FanTrayTest(unittest.TestCase):
    def test_mass_and_collision_outline(self):
        model = mujoco.MjModel.from_xml_path(str(fan_tray.MODEL))
        self.assertAlmostEqual(model.body("paddle").mass.item(), 0.03448, places=8)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        site = model.site("fan_center").id
        centre = data.site_xpos[site]
        axes = data.site_xmat[site].reshape(3, 3)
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
