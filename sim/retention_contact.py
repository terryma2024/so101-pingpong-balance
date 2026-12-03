"""Held four-lobed fan for replaying observed releases in world gravity (SI units)."""
from dataclasses import dataclass

import mujoco
import numpy as np

from sim import fan_tray
from sim.validate_ball import fixed_tray, tray_at_pose


@dataclass(frozen=True)
class Contact:
    """Sliding coefficient and rolling friction lengths (metres) at rest and in motion."""
    sliding: float
    rolling: float
    breakaway: float
    transition_speed: float = 0.002

    def apply(self, model, ids, speed):
        effective = self.rolling
        if self.rolling != self.breakaway:
            weight = np.exp(-(speed / self.transition_speed) ** 2)
            effective += (self.breakaway - self.rolling) * weight
        model.geom_friction[ids, 2] = effective


def held_fan(env, joints_deg, grade_deg):
    """Rigidly orient the measured assembly so its right and tip axes have the given elevations."""
    basis, body_pos, quat = tray_at_pose(env, joints_deg)
    right, tip = np.sin(np.deg2rad(grade_deg))
    vertical = np.array([right, tip, np.sqrt(1 - right**2 - tip**2)])
    horizontal = np.cross([0, 1, 0], vertical)
    horizontal /= np.linalg.norm(horizontal)
    target = np.stack((horizontal, np.cross(vertical, horizontal), vertical))
    rotation = target @ basis.T
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    mujoco.mju_mat2Quat(quat, (rotation @ matrix.reshape(3, 3)).ravel())
    mounted = [0., 0., .32] + rotation @ (body_pos - env.blade_frame()[0])
    return fixed_tray(env, mounted, quat), target


def release(model, basis, start_mm, speed_mm_s, spin_ratio, horizon, contact):
    """Measure last upper-face support, confirming loss below the fan or at floor contact."""
    d = mujoco.MjData(model)
    ball = model.geom("ball_geom").id
    floor = model.geom("floor").id
    radius = model.geom_size[ball, 0]
    face = {i for i in range(model.ngeom) if model.geom(i).name.startswith("tray_fan_strip_")}
    ids = np.array(sorted(face | {ball}))
    orig_dim = model.geom_condim[ids].copy()
    orig_friction = model.geom_friction[ids].copy()
    normal = basis[:, 2]
    try:
        if contact:
            model.geom_condim[ids] = 6
            model.geom_friction[ids, 0] = contact.sliding
        mujoco.mj_forward(model, d)
        center = d.site("tray_fan_center").xpos.copy()
        d.qpos[:3] = center + basis[:, :2] @ (np.asarray(start_mm) / 1000)
        d.qpos[:3] += normal * (fan_tray.THICKNESS / 2 + radius)
        d.qpos[3:7] = [1., 0., 0., 0.]
        d.qvel[:3] = basis[:, :2] @ (np.asarray(speed_mm_s) / 1000)
        d.qvel[3:] = spin_ratio * np.cross(normal, d.qvel[:3]) / radius
        last_support = guard = loss = None
        excursion = 0.
        while True:
            if contact:
                contact.apply(model, ids, np.linalg.norm(basis[:, :2].T @ d.qvel[:3]))
            mujoco.mj_step1(model, d)
            rel = basis.T @ (d.qpos[:3] - center)
            supported = False
            hit_floor = False
            for c in d.contact:
                if ball not in c.geom:
                    continue
                other = c.geom2 if c.geom1 == ball else c.geom1
                hit_floor |= other == floor
                # Ignore the lower surface and sidewall. Normal points from geom1 to geom2.
                toward_ball = c.frame[:3] if c.geom2 == ball else -c.frame[:3]
                if other in face and toward_ball @ normal > 0 and (c.pos-center) @ normal >= 0:
                    supported = True
            if supported:
                last_support = d.time
            if guard is None and np.linalg.norm(rel[:2]) * 1000 >= 40.0:  # Historical first_true_40mm_s metric.
                guard = d.time
            excursion = max(excursion, np.linalg.norm(1000 * rel[:2] - start_mm))
            if hit_floor or rel[2] < -radius:
                if last_support is None:
                    raise ValueError("Ball left without any upper-face support")
                loss = last_support
                break
            if supported and d.time >= horizon:
                break
            if d.time > horizon + 2.0 or not np.isfinite(rel).all():
                raise ValueError("Unresolved support state at end of observation")
            mujoco.mj_step2(model, d)
        return dict(last_support_s=loss if loss is not None and loss <= horizon else None,
                    first_true_40mm_s=guard, max_excursion_mm=float(excursion))
    finally:
        model.geom_condim[ids] = orig_dim
        model.geom_friction[ids] = orig_friction
