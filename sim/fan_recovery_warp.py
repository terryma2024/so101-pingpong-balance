"""Batched MJWarp physics for the original five dynamic SO-101 position servos."""

import mujoco_warp as mjw
import numpy as np
import warp as wp

from sim.fan_recovery import FanRecoveryEnv


class FanRecoveryWarp:
    def __init__(self, nworld, *, seed, **settings):
        self.n_envs = nworld
        self.envs = [FanRecoveryEnv(**settings) for _ in range(nworld)]
        self.obs_dim = self.envs[0].observation_space.shape[0]
        self.act_dim = 5
        self._initial = np.stack(
            [e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)]
        )
        self.returns = np.zeros(nworld)
        wp.set_device("cuda:0")
        e = self.envs[0]
        self.model = mjw.put_model(
            e.m,
            batch_sizes={
                "geom_friction": nworld,
                "geom_dataid": nworld,
                "actuator_biasprm": nworld,
            },
        )
        model = self.model
        model.opt.gravity = wp.array(
            [lane.m.opt.gravity for lane in self.envs], dtype=wp.vec3
        )
        model.nhfield = nworld
        length = e.m.nhfielddata
        model.nhfielddata = length * nworld
        model.hfield_adr = wp.array(np.arange(nworld) * length, dtype=int)
        model.hfield_data = wp.zeros(model.nhfielddata, dtype=float)
        for name in ("hfield_size", "hfield_nrow", "hfield_ncol"):
            old = getattr(model, name)
            setattr(
                model,
                name,
                wp.array(np.repeat(old.numpy(), nworld, axis=0), dtype=old.dtype),
            )
        ids = np.repeat(e.m.geom_dataid[None], nworld, axis=0)
        ids[:, e.m.geom("tray_relief").id] = np.arange(nworld)
        model.geom_dataid.assign(ids)
        # The dynamic arm has joint-limit and servo constraints as well as ball contacts.
        self.data = mjw.put_data(e.m, e.d, nworld=nworld, nconmax=32, njmax=128)
        self._restore(list(range(nworld)))
        mjw.forward(model, self.data)
        with wp.ScopedCapture() as capture:
            mjw.step(model, self.data)
        self.substep = capture.graph
        self.frames = e.n_substeps

    def _restore(self, indices):
        # Partial episode resets preserve the other worlds' integrator warm starts.
        for name in ("time", "qpos", "qvel", "qacc_warmstart", "ctrl"):
            field = getattr(self.data, name)
            value = field.numpy()
            for i in indices:
                value[i] = getattr(self.envs[i].d, name)
            field.assign(value)
        for name, field in (
            ("actuator_biasprm", self.model.actuator_biasprm),
            ("geom_friction", self.model.geom_friction),
        ):
            field.assign(
                np.stack([getattr(e.m, name) for e in self.envs]).astype(np.float32)
            )
        self.model.hfield_data.assign(
            np.concatenate([e.m.hfield_data for e in self.envs])
        )
        self.model.opt.gravity.assign(
            np.array([e.m.opt.gravity for e in self.envs], np.float32)
        )

    def reset(self):
        if self._initial is not None:
            obs, self._initial = self._initial, None
            return obs
        obs = np.stack([e.reset()[0] for e in self.envs])
        self.returns.fill(0)
        self._restore(list(range(self.n_envs)))
        return obs

    def step(self, actions):
        actions = np.asarray(actions).reshape(self.n_envs, self.act_dim)
        applied = [
            e._set_action_target(a) for e, a in zip(self.envs, actions, strict=True)
        ]
        self.data.ctrl.assign(np.asarray([e.d.ctrl for e in self.envs], np.float32))
        self.data.qvel.assign(np.asarray([e.d.qvel for e in self.envs], np.float32))
        self.model.geom_friction.assign(
            np.asarray([e.m.geom_friction for e in self.envs], np.float32)
        )
        for _ in range(self.frames):
            wp.capture_launch(self.substep)
        overflow = self.data.overflow.numpy()
        if np.any(overflow):
            raise RuntimeError(
                f"MJWarp physics buffer overflow in worlds {np.flatnonzero(overflow)}"
            )
        for name in (
            "qpos",
            "qvel",
            "xpos",
            "xmat",
            "site_xpos",
            "site_xmat",
            "cvel",
            "subtree_com",
        ):
            values = getattr(self.data, name).numpy().reshape(self.n_envs, -1)
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(f"non-finite MJWarp {name}")
            for e, value in zip(self.envs, values, strict=True):
                getattr(e.d, name).flat = value

        obs, rewards, term, trunc, final, episodes, reset = [], [], [], [], [], [], []
        for i, (e, action) in enumerate(zip(self.envs, applied, strict=True)):
            o, r, te, tr, info = e._step_result(action)
            self.returns[i] += r
            rewards.append(r)
            term.append(te)
            trunc.append(tr)
            final.append(o if te or tr else np.zeros_like(o))
            if te or tr:
                episodes.append(
                    {
                        "ret": self.returns[i],
                        "length": e.t,
                        "success": info["is_success"],
                        "latency": e._action_delay,
                    }
                )
                self.returns[i] = 0
                o = e.reset()[0]
                reset.append(i)
            obs.append(o)
        if reset:
            self._restore(reset)
        return (
            np.stack(obs),
            np.array(rewards, np.float32),
            np.array(term),
            np.array(trunc),
            np.stack(final),
            episodes,
        )

    def close(self):
        for e in self.envs:
            e.close()
