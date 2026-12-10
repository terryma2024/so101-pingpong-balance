"""Local rolling model for five-axis handover PPO, in mm, seconds and degrees.

The contact approximation is for training around a manually balanced pose.
The full MuJoCo fan and the physical push are separate validation environments.
"""
import json

import numpy as np

from hardware.servo_play import advance_servos
from sim.fan_tray import BALL_STOP_RADIUS_MM, RETURN_RADIUS_MM
from sim.handover_observation import tracking_features, update_ball_average

DT = 1 / 30
COUNT = 360 / 4095
# Finite differences at the measured mounting pose. Columns follow real joint order.
GRAVITY = np.array([[.038, 0., 0., 0., -1.], [.009, 1., 1., 1., 0.]]) * 102.73
TRANSLATION = np.array([[5.80, .07, .09, .06, -.02], [0., 2.94, 1.10, .02, 0.]])


class SinglePushTask:
    """One physical nudge per settled world, scored in millimetres at 30 Hz."""
    def __init__(self, count):
        self.history = np.zeros((count, 31, 2))
        self.slot = 0
        self.pushed = np.zeros(count, bool)
        self.exited = np.zeros(count, bool)
        self.center_samples = np.zeros(count, int)
        self.longest_center_samples = np.zeros(count, int)
        self.settled = np.zeros(count, bool)
        self.retained_ticks = np.zeros(count, int)

    def reset(self, rows):
        self.pushed[rows] = False
        self.exited[rows] = False
        self.center_samples[rows] = 0
        self.longest_center_samples[rows] = 0
        self.settled[rows] = False
        self.retained_ticks[rows] = 0

    def observe_before_step(self, position, clock, earliest_tick=30):
        self.history[:, self.slot] = position
        self.slot = (self.slot + 1) % 31
        waiting = np.flatnonzero(~self.pushed & (clock >= 30))
        if not len(waiting):
            return waiting
        # At clock >= 30 all 31 slots belong to this episode, even on a partial reset.
        frames = self.history[waiting][:, (self.slot + np.arange(31)) % 31]
        settled = ((np.sum(frames**2, axis=2).max(axis=1) <= 100.)
                   & (np.linalg.norm(np.diff(frames, axis=1), axis=2).sum(axis=1) < 2.)
                   & (np.linalg.norm(frames[:, -1] - frames[:, -7], axis=1) < .4))
        self.settled[waiting[settled]] = True
        ready = waiting[settled & (clock >= earliest_tick)[waiting]]
        self.pushed[ready] = True
        return ready

    def observe_after_step(self, position):
        self.retained_ticks += self.settled
        inside = np.sum(position**2, axis=1) <= RETURN_RADIUS_MM**2
        self.exited |= self.pushed & ~inside
        self.center_samples = np.where(self.exited & inside, self.center_samples + 1, 0)
        self.longest_center_samples = np.maximum(self.longest_center_samples, self.center_samples)

    @property
    def success(self):
        return (self.longest_center_samples > 301) & (self.retained_ticks > 1800)


class HandoverRoll:
    def __init__(self, count, seed, play, stationary, span_deg=2.5, step_rad=.006, loaded_variation=False,
                 register_limit=None, tracking_plant=None, tracking_obs=False, breakaway_reward=False,
                 measured_roll=False, rest_slope_reward=False):
        self.count, self.rng = count, np.random.default_rng(seed)
        self.loaded_variation = loaded_variation
        self.register_limit = register_limit
        self.tracking_obs = tracking_obs
        self.breakaway_reward = breakaway_reward
        self.measured_roll = measured_roll
        self.rest_slope_reward = rest_slope_reward
        if register_limit is not None and not 3. <= register_limit <= 5.:
            raise ValueError("expected register limit between three and five degrees")
        self.span, self.step_deg = span_deg, np.degrees(step_rad)
        rows = [play['axes'][joint] for joint in play['joint_names']]
        self.lower, self.upper, self.follow, delay = np.array(
            [[r[k] for k in ('lower_deg', 'upper_deg', 'follow', 'delay_ticks')] for r in rows]).T
        self.plant_lower, self.plant_upper = self.lower, self.upper
        self.register_step = self.step_deg
        if tracking_plant is not None:
            if register_limit is None or tracking_plant['joint_names'] != play['joint_names']:
                raise ValueError("tracking plant requires bounded tracking with the same five axes")
            axes = [tracking_plant['axes'][j] for j in play['joint_names']]
            self.plant_lower, self.plant_upper, self.follow, delay = np.array(
                [[r[k] for k in ('lower_deg', 'upper_deg', 'follow', 'delay_ticks')] for r in axes]).T
            self.register_step = min(.18, self.register_step)
        self.delay = delay.astype(int)
        self.stationary = np.asarray(stationary, dtype=float)
        self.rows = np.arange(count)
        def state(*shape):
            return np.zeros((count, *shape))
        self.p, self.v, self.past_v = state(2), state(2), state(2)
        self.q, self.qd, self.want, self.reg = (state(5) for _ in range(4))
        self.hold, self.lo, self.hi, self.response = (state(5) for _ in range(4))
        self.cmd_hist, self.actions, self.camhist = state(4, 5), state(3, 5), state(6, 2)
        self.camera, self.camv, self.grade, self.shape_center = (state(2) for _ in range(4))
        self.ball_average = state(2)
        self.drag, self.stiction, self.slope_gain, self.travel, self.height, self.width = (state(1) for _ in range(6))
        self.viscosity, self.curvature, self.gravity_axes = state(1), state(2,2), state(2)
        self.camidx = np.zeros(count, int)
        self.lag = np.zeros(count, int)
        self.clock = np.zeros(count, int)
        self.reset(self.rows)

    @classmethod
    def from_files(cls, count, seed, play_file, stationary_file, **kwargs):
        with open(play_file) as f:
            play = json.load(f)
        with np.load(stationary_file) as z:
            # Distinct frame timestamps identify real frame repeats. This trace
            # was stationary, so its wrist-centroid variations are sensor noise.
            trace = np.c_[z['frame_s'], z['est'][:, :2] * 80.]
        return cls(count, seed, play, trace, **kwargs)

    def reset(self, rows):
        n = len(rows)
        rng = self.rng
        def uniform(low, high, dim=1):
            return rng.uniform(low, high, (n, dim))
        for x in (self.v, self.past_v, self.q, self.qd, self.want, self.actions, self.camv, self.ball_average):
            x[rows] = 0.
        self.p[rows] = uniform(-2., 2., 2)
        # Include both hand-leveled preload patterns observed on the rig.
        preload = np.array([[-.35, .70, 1.85, 1.93, .79], [0., 1.67, 1.93, 2.64, .70]])
        if self.loaded_variation:
            preload = np.vstack([preload, [.18,.18,4.04,0.,.70], [.53,.53,4.13,2.55,-.26]])
        if self.register_limit is not None:
            preload = np.vstack([preload, [.44,1.58,4.13,.088,.35]])
        preload = preload[rng.integers(len(preload), size=n)] + uniform(-.15, .15, 5)
        self.hold[rows] = self.reg[rows] = -preload
        self.cmd_hist[rows] = -preload[:, None]
        self.lo[rows] = np.minimum(self.plant_lower + uniform(-.20, .20, 5), preload)
        self.hi[rows] = np.maximum(self.plant_upper + uniform(-.20, .20, 5), preload)
        if self.register_limit is not None:
            self.hi[rows] += uniform(0., .85, 5)
            self.lo[rows] -= uniform(0., .50, 5)
        self.response[rows] = np.clip(self.follow * uniform(.82, 1.15, 5), .1, 1.)
        self.grade[rows] = uniform(-.25, .25, 2) * 102.73
        self.slope_gain[rows] = uniform(.78, 1.20)
        self.travel[rows] = uniform(.35, .78)
        self.drag[rows] = uniform(7., 32.)
        self.shape_center[rows] = uniform(-28., 28., 2)
        self.height[rows] = uniform(-.35, .35)
        self.width[rows] = uniform(22., 55.)
        self.viscosity[rows] = self.curvature[rows] = 0.
        self.gravity_axes[rows] = 1.
        self.stiction[rows] = np.maximum(uniform(25., 62.), np.linalg.norm(self.base_accel(rows), axis=1)[:, None] + 1.)
        if self.loaded_variation:
            # The off-center real plateau held against ~0.9 degrees of inward
            # roll. Sample excess breakaway separately from the physical table tilt.
            difficult = rng.random(n) < .65
            idx = rows[difficult]
            k = len(idx)
            self.stiction[idx] += rng.uniform(15.,95.,(k,1))
            self.drag[idx] *= rng.uniform(.75,1.6,(k,1))
            self.slope_gain[idx] *= rng.uniform(.78,1.5,(k,1))
            self.width[idx] *= rng.uniform(.5,1.,(k,1))
        if self.measured_roll:
            # Bounds enclose fits to hand-free intervals from three physical
            # recordings, including fits which leave an entire recording out.
            idx = rows[rng.random(n)<.8]
            k = len(idx)
            self.curvature[idx,0,0] = rng.uniform(2.5,5.5,k)
            self.curvature[idx,1,1] = rng.uniform(-.3,2.8,k)
            self.curvature[idx,0,1] = self.curvature[idx,1,0] = rng.uniform(-1.5,-.5,k)
            self.viscosity[idx] = rng.uniform(.3,.85,(k,1))
            self.drag[idx] = rng.uniform(0.,9.,(k,1))
            self.gravity_axes[idx] = rng.uniform([.85,1.1],[1.35,1.8],(k,2))
            self.slope_gain[idx] = 1.
            self.travel[idx] = rng.uniform(.55,.9,(k,1))
        self.camhist[rows] = self.p[rows, None]
        self.camera[rows] = self.p[rows]
        self.camidx[rows] = rng.integers(len(self.stationary), size=n)
        self.lag[rows] = rng.integers(1, 4, size=n)
        self.clock[rows] = 0

    def base_accel(self, rows=slice(None)):
        delta = self.p[rows] - self.shape_center[rows]
        width2 = self.width[rows] ** 2
        bump = self.height[rows] * np.exp(-.5 * (delta ** 2).sum(1, keepdims=True) / width2)
        accel = self.grade[rows] + 5886. * bump * delta / width2
        if self.measured_roll:
            accel += np.einsum("nij,nj->ni",self.curvature[rows],self.p[rows])
        return accel

    def observation(self):
        state = [self.camera / 80, self.camv / 500, np.radians(self.q) / .2,
                 np.radians(self.qd) * .1, self.actions.reshape(self.count, 15)]
        if self.tracking_obs:
            state.append(tracking_features(self.ball_average, self.reg-self.hold, self.q))
        return np.concatenate([*state, self.want / self.span], axis=1).astype(np.float32)

    def push(self, rows, speed=None, angle=None):
        n = len(rows)
        if speed is None:
            speed = self.rng.uniform(35., 135. if self.register_limit is not None else 85., n)
        if angle is None:
            angle = self.rng.uniform(-np.pi, np.pi, n)
        self.v[rows] += np.column_stack((np.cos(angle), np.sin(angle))) * np.asarray(speed).reshape(-1, 1)

    def restore_rest(self, rows, position, measured, requested, register, hold):
        """Initialize only contact models consistent with an observed stationary ball."""
        old_position = self.p[rows].copy()
        self.p[rows] = position
        slope = self.base_accel(rows) + self.slope_gain[rows]*self.gravity_axes[rows]*(measured @ GRAVITY.T)
        consistent = np.linalg.norm(slope,axis=1) <= self.stiction[rows,0]
        self.p[rows[~consistent]] = old_position[~consistent]
        rows = rows[consistent]
        self.camera[rows] = self.camhist[rows] = position
        self.ball_average[rows] = position/80.
        self.q[rows], self.want[rows] = measured, requested
        self.reg[rows], self.hold[rows], self.cmd_hist[rows] = register, hold, register
        self.lo[rows] = np.minimum(self.lo[rows], measured-register)
        self.hi[rows] = np.maximum(self.hi[rows], measured-register)
        return rows

    def step(self, action):
        if self.tracking_obs:
            self.ball_average = update_ball_average(self.ball_average, self.camera / 80.)
        action = np.clip(action, -1., 1.)
        self.want = np.clip(self.want + self.step_deg * action, -self.span, self.span)
        self.reg = advance_servos(self.want, self.q, self.reg, self.hold, self.lower, self.upper, self.register_step,
                                  self.register_limit or 3., loaded_tracking=self.register_limit is not None)
        self.cmd_hist = np.roll(self.cmd_hist, 1, axis=1)
        self.cmd_hist[:, 0] = self.reg
        past = self.cmd_hist[:, self.delay.astype(int), np.arange(5)]
        q = self.q + self.response * (np.clip(self.q, past + self.lo, past + self.hi) - self.q)
        dq = q - self.q
        self.qd = .7 * self.qd + .3 * dq / DT
        self.q = q
        # Relative motion of a rolling hollow sphere on a translating surface.
        vel_tray = self.travel * (dq @ TRANSLATION.T) / DT
        self.v += self.past_v - vel_tray
        self.past_v = vel_tray
        accel = self.base_accel() + self.slope_gain * self.gravity_axes * (q @ GRAVITY.T) - self.viscosity*self.v
        stuck = (np.linalg.norm(self.v, axis=1, keepdims=True) < 1.8) & (
            np.linalg.norm(accel, axis=1, keepdims=True) < self.stiction)
        free = self.v + DT * accel
        speed = np.linalg.norm(free, axis=1, keepdims=True)
        v = np.where(stuck, 0., free * np.maximum(0., 1. - DT * self.drag / np.maximum(speed, 1.e-9)))
        self.p += .5 * DT * (self.v + v)
        self.v = v
        self.actions = np.roll(self.actions, 1, axis=1)
        self.actions[:, 0] = action
        self.camhist = np.roll(self.camhist, 1, axis=1)
        self.camhist[:, 0] = self.p
        self.camidx = (self.camidx + 1) % len(self.stationary)
        seen = self.stationary[self.camidx, 0] != self.stationary[self.camidx - 1, 0]
        xy = self.camhist[self.rows, self.lag] + self.stationary[self.camidx, 1:]
        measured = np.where(seen[:, None], xy, self.camera)
        self.camv = .5 * self.camv + .5 * (measured - self.camera) / DT
        self.camera = measured
        self.clock += 1
        r = np.linalg.norm(self.p, axis=1)
        speed = np.linalg.norm(self.v, axis=1)
        terminal = np.maximum(r, np.linalg.norm(measured, axis=1)) >= BALL_STOP_RADIUS_MM
        if self.register_limit is not None:
            terminal |= (np.abs(q) > 3.).any(axis=1) | (np.abs(self.reg - q) > 8.).any(axis=1)
        # Continuous slowing reward on both sides of the center. Large speed on
        # a center crossing remains costly, even while position error is small.
        reward = (1.4 * np.exp(-.5 * (r / 13.) ** 2)
                  + 1.4 * np.exp(-.5 * ((r / 8.) ** 2 + (speed / 13.) ** 2))
                  - .008 * np.minimum(speed, 160.) - .012 * r
                  - .04 * np.mean(action**2, axis=1) - 15. * terminal)
        if self.breakaway_reward:
            # At rest the static contact hides changes in slope until breakaway.
            # Reward the physical downslope toward the center while stranded,
            # then reward braking once rolling. The policy still picks five actions.
            inward = -(self.p * accel).sum(axis=1) / np.maximum(r, 1.)
            margin = inward / np.maximum(self.stiction[:,0], 1.)
            stranded = np.clip((r-8.) / 5., 0., 1.) * np.exp(-.5*(speed / 8.)**2)
            predicted_radius = np.linalg.norm(self.p + .35 * self.v, axis=1)
            # Give every live step positive value. Sustained negative penalties
            # for being stuck made an early fall advantageous in long episodes.
            center = np.exp(-.5 * (r / 11.)**2)
            reward = (.10 + 2.1*center + 2.2*center*np.exp(-.5*(speed/11.)**2)
                      + .8*np.exp(-.5*(predicted_radius/22.)**2)
                      + .65*stranded*np.clip(margin / 1.2, 0., 1.)
                      + .9*((r <= RETURN_RADIUS_MM) & (speed < 10.))
                      - .03*np.mean(action**2, axis=1) - 25.*terminal)
        if self.rest_slope_reward:
            # At an off-center rest, give credit while the physical servos take
            # up play. Reward a feasible change of tray slope before the next
            # visible ball motion. No joint-specific action is prescribed.
            requested_slope = self.base_accel() + self.gravity_axes*self.slope_gain*(self.want @ GRAVITY.T)
            inward = -(self.p*requested_slope).sum(axis=1)/np.maximum(r,1.)
            margin = inward / np.maximum(self.stiction[:,0],30.)
            weight = np.clip((r-9.)/10.,0.,1.) * np.exp(-.5*(speed/9.)**2)
            reward += 3.4*weight*np.clip(.5+margin/3.,0.,1.)
        return reward.astype(np.float32), terminal
