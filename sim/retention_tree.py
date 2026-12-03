"""Small rigid-tree reductions for the pinned MJWarp retention model."""

import numpy as np
import warp as wp
from mujoco_warp._src import forward, passive, smooth, solver
from mujoco_warp._src.types import vec10


@wp.kernel
def _centers(
    children: wp.array2d[int],
    mass: wp.array2d[float],
    total: wp.array2d[float],
    pos: wp.array2d[wp.vec3],
    out: wp.array2d[wp.vec3],
):
    w, b = wp.tid()
    center = wp.vec3()
    for j in range(children[b, 0]):
        child = children[b, j + 1]
        center += mass[w % mass.shape[0], child] * pos[w, child]
    denom = total[w % total.shape[0], b]
    if denom != 0.0:
        center /= denom
    out[w, b] = center


@wp.kernel
def _inertia(
    children: wp.array2d[int], inert: wp.array2d[vec10], crb: wp.array2d[vec10]
):
    w, b = wp.tid()
    total = inert[w, b]
    if b != 0:
        for j in range(1, children[b, 0]):
            total += inert[w, children[b, j + 1]]
    crb[w, b] = total


@wp.kernel
def _bias(
    children: wp.array2d[int],
    body: wp.array[int],
    cdof: wp.array2d[wp.spatial_vector],
    forces: wp.array2d[wp.spatial_vector],
    bias: wp.array2d[float],
):
    w, j = wp.tid()
    b = body[j]
    force = wp.spatial_vector()
    for k in range(children[b, 0]):
        force += forces[w, children[b, k + 1]]
    bias[w, j] = wp.dot(cdof[w, j], force)


@wp.kernel
def _servo_forces(
    ctrl: wp.array2d[float],
    pos: wp.array2d[float],
    vel: wp.array2d[float],
    gain: wp.array[wp.vec4],
    limits: wp.array[wp.vec4],
    damping: wp.array[float],
    bias: wp.array2d[float],
    applied: wp.array2d[float],
    out: wp.array2d[float],
):
    w, j = wp.tid()
    actuation = float(0)
    if j < gain.shape[0]:
        k = gain[j]
        bounds = limits[j]
        control = wp.clamp(ctrl[w, j], bounds[0], bounds[1])
        offset = k[1] + k[2] * pos[w, j] + k[3] * vel[w, j]
        actuation = wp.clamp(k[0] * control + offset, bounds[2], bounds[3])
    out[w, j] = -damping[j] * vel[w, j] - bias[w, j] + actuation + applied[w, j]


def _simple_servos(m):
    joints = np.arange(m.nu)
    return (
        m.nu > 0
        and np.array_equal(m.actuator_trnid[:, 0], joints)
        and np.array_equal(m.jnt_dofadr[joints], joints)
        and np.array_equal(m.jnt_qposadr[joints], joints)
        and np.all(m.jnt_type[joints] == 3)
        and np.all(m.actuator_gear[:, 0] == 1)
        and np.all(m.actuator_biastype == 1)
        and np.all(m.actuator_forcelimited)
        and np.all(m.actuator_ctrllimited)
        and not any(
            np.any(v)
            for v in (
                m.opt.disableflags,
                m.opt.density,
                m.opt.viscosity,
                m.nhistory,
                m.na,
                m.nplugin,
                m.actuator_trntype,
                m.actuator_gaintype,
                m.actuator_dyntype,
                m.jnt_actfrclimited,
                m.body_gravcomp,
                m.jnt_stiffness,
                m.jnt_stiffnesspoly,
                m.dof_dampingpoly,
            )
        )
    )


class SmallTree:
    def __init__(self, model, sources):
        self.simple_servos = _simple_servos(model) and all(
            not np.any(s.d.xfrc_applied) for s in sources
        )
        if self.simple_servos:
            self.gain = wp.array(
                np.column_stack(
                    (model.actuator_gainprm[:, 0], model.actuator_biasprm[:, :3])
                ),
                dtype=wp.vec4,
            )
            self.limits = wp.array(
                np.column_stack((model.actuator_ctrlrange, model.actuator_forcerange)),
                dtype=wp.vec4,
            )
            self.damping = wp.array(model.dof_damping, dtype=float)
        descendants = [[b] for b in range(model.nbody)]
        for b in reversed(range(1, model.nbody)):
            descendants[model.body_parentid[b]].extend(descendants[b])
        table = np.zeros((model.nbody, model.nbody + 1), np.int32)
        for b, subtree in enumerate(descendants):
            table[b, 0] = len(subtree)
            table[b, 1 : len(subtree) + 1] = subtree
        self.children = wp.array(table, dtype=int)

    def centers(self, m, d):
        wp.launch(
            _centers,
            (d.nworld, m.nbody),
            inputs=[
                self.children,
                m.body_mass,
                m.body_subtreemass,
                d.xipos,
                d.subtree_com,
            ],
        )

    def inertia(self, m, d):
        self.centers(m, d)
        wp.launch(
            smooth._cinert,
            (d.nworld, m.nbody),
            inputs=[
                m.body_rootid,
                m.body_mass,
                m.body_inertia,
                d.xipos,
                d.ximat,
                d.subtree_com,
                d.cinert,
            ],
        )
        wp.launch(
            smooth._cdof,
            (d.nworld, m.njnt),
            inputs=[
                m.body_rootid,
                m.jnt_type,
                m.jnt_dofadr,
                m.jnt_bodyid,
                d.xmat,
                d.xanchor,
                d.xaxis,
                d.subtree_com,
                d.cdof,
            ],
        )
        wp.launch(
            _inertia, (d.nworld, m.nbody), inputs=[self.children, d.cinert, d.crb]
        )
        d.M.zero_()
        wp.launch(
            smooth._M,
            (d.nworld, m.nv),
            inputs=[
                m.dof_bodyid,
                m.dof_parentid,
                m.dof_armature,
                m.M_rownnz,
                m.M_rowadr,
                d.cdof,
                d.crb,
                d.M,
            ],
        )

    def velocity(self, m, d):
        smooth.com_vel(m, d)
        if not self.simple_servos:
            wp.launch(
                forward._actuator_velocity,
                (d.nworld, m.nactuator),
                inputs=[
                    d.qvel,
                    d.moment_rownnz,
                    d.moment_rowadr,
                    d.moment_colind,
                    d.actuator_moment,
                    d.actuator_velocity,
                ],
            )
            passive.passive(m, d)
        smooth._rne_cacc_world(m, d)
        smooth._rne_cacc_forward(m, d, flg_acc=False)
        smooth._rne_cfrc(m, d)
        wp.launch(
            _bias,
            (d.nworld, m.nv),
            inputs=[self.children, m.dof_bodyid, d.cdof, d.cfrc_int, d.qfrc_bias],
        )

    def step2(self, m, d):
        # The population only applies velocity impulses. Body external forces
        # are zero and every arm actuator drives a single unit-gear hinge.
        wp.launch(
            _servo_forces,
            (d.nworld, m.nv),
            inputs=[
                d.ctrl,
                d.qpos,
                d.qvel,
                self.gain,
                self.limits,
                self.damping,
                d.qfrc_bias,
                d.qfrc_applied,
                d.qfrc_smooth,
            ],
        )
        smooth.solve_m(m, d, d.qacc_smooth, d.qfrc_smooth)
        solver.solve(m, d)
        forward.euler(m, d)
