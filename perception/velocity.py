import numpy as np

FD_ALPHA = 0.5


class FdVel:
    """Ball velocity from successive positions: smoothed finite differences. The same code runs in training and on the robot."""

    def __init__(self, blade_radius: float = 0.08, dt: float = 1 / 30):
        self.k = blade_radius / dt / 0.5
        self.reset()

    def reset(self):
        self.p, self.v = None, np.zeros(2)

    def update(self, p) -> np.ndarray:
        p = np.asarray(p, np.float64)
        if self.p is not None:
            self.v = (1 - FD_ALPHA) * self.v + FD_ALPHA * (p - self.p) * self.k
        self.p = p.copy()
        return np.r_[p, self.v]


def ball_state(fd, raw, seen, matrix):
    if matrix is None:
        return fd.update(raw)
    if not seen:
        # Before the first detection (including after HOLD), there is no location to transform.
        return np.zeros(4) if fd.p is None else fd.update(fd.p)
    corrected_cm = (raw * 8) @ matrix[:2] + matrix[2]
    return fd.update(corrected_cm / 8)
