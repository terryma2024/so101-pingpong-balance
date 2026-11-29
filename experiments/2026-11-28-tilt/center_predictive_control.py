"""Receding-horizon lateral catch from the measured 2080/2073 wrist preload."""

import numpy as np

from servo_brake_transfer import step

# Empty-tray and loaded-center fits from center-step-replay.json, in the order used by step().
SERVO = np.array([[10., 10., 5., 5., .4], [16., 10., 3., 9., .4]])
DAMPING = np.array([0., 2.6, 7.6])
COUNTS = np.array([2062., 2066., 2069., 2072., 2075., 2078., 2081., 2084., 2087., 2090., 2093., 2096.])
DT = 1 / 30


class CenterPredictiveCatch:
    def __init__(self, initial, frame_time, launch_roll, hold_pitch, gain=8., velocity_weight=.15, horizon=.85):
        self.pitch = hold_pitch
        self.command = 2073
        self.phase = "catch"
        self.launch = launch_roll
        self.gain = gain
        self.velocity_weight = velocity_weight
        self.horizon = horizon

        self.plateau = np.full(len(SERVO), float(launch_roll))
        self.encoder_prediction = self.plateau.copy()
        self.servo_error = np.zeros(len(SERVO))
        self.position = np.full(len(DAMPING), float(initial[0]))
        self.velocity = np.zeros(len(DAMPING))
        self.bias = np.zeros(len(DAMPING))
        self.camera_error = np.zeros(len(DAMPING))
        self.previous_count = self.older_count = float(launch_roll)
        self.elapsed = 0.
        self.frame_time = frame_time

        first, second = np.meshgrid(COUNTS, COUNTS, indexing="ij")
        self.first = np.tile(first.ravel(), 3)
        self.second = np.tile(second.ravel(), 3)
        self.switch_tick = np.repeat([3, 7, 13], first.size)

    def observe(self, elapsed, x_mm, stamp, raw):
        dt = np.clip(elapsed - self.elapsed, .001, .09)
        self.elapsed = elapsed
        self.encoder_prediction, self.plateau = step(
            self.encoder_prediction, self.plateau, self.command, dt, SERVO.T
        )
        self.servo_error = .96*self.servo_error + .04*(self.encoder_prediction - raw)**2

        slope = (self.previous_count + raw)/2 - self.launch
        acceleration = self.bias - self.gain*slope - DAMPING*self.velocity
        self.position += dt*self.velocity + .5*dt**2*acceleration
        self.velocity += dt*acceleration
        if stamp > self.frame_time:
            frame_dt = np.clip(stamp - self.frame_time, .025, .15)
            self.frame_time = stamp
            # Evaluate the camera residual at its approximate exposure time.
            expected = self.position - .04*self.velocity + .5*.04**2*acceleration
            expected += .018*(self.older_count - self.launch)
            error = x_mm - expected
            self.camera_error = .95*self.camera_error + .05*error**2
            self.position += .68*error
            self.velocity += .18*error/frame_dt
            self.bias = np.clip(self.bias + .008*error/frame_dt**2, -45, 45)
        self.older_count, self.previous_count = self.previous_count, raw

    def targets(self, elapsed, xy, stamp, enc):
        raw = enc[0]
        self.observe(elapsed, float(xy[0]), stamp, raw)
        servo = int(np.argmin(self.servo_error))
        ball = int(np.argmin(self.camera_error))
        bias = self.bias[ball]
        if (abs(self.position[ball]) <= 2.5 and abs(self.velocity[ball]) <= 1.1
                and abs(bias - self.gain*(raw-self.launch)) < 8):
            self.phase = "hold"
            return np.array([self.command, self.pitch])

        self.phase = "catch"
        count = np.full_like(self.first, float(raw))
        plateau = np.full_like(count, self.plateau[servo])
        goal = np.full_like(count, self.command)
        speed = np.full_like(count, self.velocity[ball])
        x = np.full_like(count, self.position[ball])
        cost = np.zeros_like(count)
        for tick in range(round(self.horizon/DT)):
            target = np.where(tick < self.switch_tick, self.first, self.second)
            goal += np.clip(target - goal, -2, 2)
            future, plateau = step(count, plateau, goal, DT, SERVO[servo])
            acceleration = bias - self.gain*((count+future)/2-self.launch) - DAMPING[ball]*speed
            count = future
            x += DT*speed + .5*DT**2*acceleration
            speed += DT*acceleration
            cost += DT*(x*x + .025*speed*speed + 4*np.maximum(abs(x)-15, 0)**2)
        cost += x*x + self.velocity_weight*speed*speed + .001*(self.first-self.command)**2
        best = self.first[np.argmin(cost)]
        self.command += int(np.clip(best-self.command, -2, 2))
        return np.array([self.command, self.pitch])


class CenterRoundTrip(CenterPredictiveCatch):
    """Track 6 mm right of this release for two seconds, then return to the release point."""

    def __init__(self, initial, frame_time, launch_roll, hold_pitch):
        self.release_x = float(initial[0])
        self.target_offset = 6.
        super().__init__([-self.target_offset, initial[1]], frame_time, launch_roll, hold_pitch,
                         velocity_weight=.4)

    def targets(self, elapsed, xy, stamp, enc):
        offset = 6. if elapsed < 2. else 0.
        # Re-express the position estimates in the new target frame, preserving velocity.
        self.position += self.target_offset - offset
        self.target_offset = offset
        error_xy = [float(xy[0]) - self.release_x - offset, xy[1]]
        return super().targets(elapsed, error_xy, stamp, enc)


class TipDriftRoundTrip(CenterRoundTrip):
    """Use the pulse measured for the current preload on the first tipward excursion."""

    def __init__(self, initial, frame_time, launch_roll, hold_pitch):
        super().__init__(initial, frame_time, launch_roll, hold_pitch)
        durations = {2334: .50, 2322: .30}
        if hold_pitch not in durations:
            raise ValueError("Unmeasured pitch preload")
        self.lift_duration = durations[hold_pitch]
        self.release_y = float(initial[1])
        self.lift_at = None

    def targets(self, elapsed, xy, stamp, enc):
        goals = super().targets(elapsed, xy, stamp, enc)
        if self.lift_at is None and xy[1] - self.release_y >= 1.:
            self.lift_at = elapsed
        if self.lift_at is not None:
            goals[1] = 2314 if elapsed - self.lift_at < self.lift_duration else 2354
        return goals
