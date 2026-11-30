"""Screen a continuation through neutral using paired changes to the measured moving ball."""
import itertools
import json
import numpy as np

from direct_return_screen import DEG, ROOT
from rolling_bias_transfer import DT, GAIN


def reversal(times, encoder):
    peak = np.argmax(encoder)
    j = np.flatnonzero(encoder[peak+1:] < encoder[peak])[0] + peak + 1
    return times[j-1]


def evaluate():
    with np.load(ROOT / "nov30-direct-extended-real.npz") as z:
        start = float(z["action_start_host_s"])
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        motor = z["host_s"][active] - start
        raw = z["present"][active]
        baseline = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
        received = z["xy_mm"][active, 0]
        receipt = motor[np.flatnonzero(received < baseline[0]-1.)[0]]
        frames = z["frame_host_s"] - start
        fresh = np.r_[True, np.diff(frames)>0] & active & np.isfinite(z["xy_mm"]).all(axis=1)
        ft, observed = frames[fresh], z["xy_mm"][fresh]
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    with np.load(ROOT / "right-active-braking.npz") as z:
        braking = z["phase"] == "brake"
        bt = z["host_s"][braking] - z["action_start_host_s"]
        history = z["present"][braking]
        pre = np.flatnonzero(history == history.max())[-1]
        bt, down = bt[pre:]-bt[pre], history[pre:]-history[pre]
    with np.load(ROOT / "nov30-short-boost-empty.npz") as z:
        chosen = z["sequence"] == 1
        u = z["present"][chosen]
        low = np.flatnonzero(u == u.min())[-1]
        recovery = (u[low:]-u.min()) / (u[-1]-u.min())
        rt = z["t"][chosen][low:] - z["t"][chosen][low]
    with np.load(ROOT / "advanced-pitch-preload.npz") as z:
        selected = (z["sequence"] == 2) & np.isin(z["phase"], ["lift", "return"])
        pt = z["t"][selected] - z["t"][selected][0]
        pitch = z["present"][selected].astype(float)
        pitch = (pitch-pitch[0]) / (pitch[0]-pitch.min())
    t = np.arange(0, ft[-1]+1.e-9, DT)
    measured = np.column_stack([np.interp(t, ft, col) for col in observed.T])
    origin = raw[0]
    change = np.interp(t, motor, raw)-origin
    begin = reversal(motor, raw)
    results = []
    for excursion, recovery_s, tip_counts in itertools.product((0, 6, 8), (1., 1.2), (0, 4, 7)):
        if excursion == 0 and recovery_s != 1.:
            continue
        if excursion == 0:
            delta = np.zeros_like(t)
        else:
            descending = np.maximum(-excursion, raw.max()-origin + np.interp(t-begin, bt, down) * (
                raw.max()-origin + excursion) / abs(down.min()))
            returning = -excursion + excursion * np.interp(t-recovery_s, rt, recovery)
            counter = np.where(t < begin, change, np.maximum(descending, returning))
            delta = counter-change
        # Trigger the stored preloaded pitch response on the first >1 mm
        # leftward departure in the real loop, retaining the associated readout lag.
        pitch_delta = tip_counts * np.interp(t-receipt, pt, pitch)
        values = []
        for gain, damping in itertools.product((.7, 1., 1.3), (0., 1.5)):
            a = GAIN * gain * DEG * np.c_[-delta, pitch_delta]
            vel = np.zeros(2)
            offset = np.zeros_like(measured)
            for i in range(1,len(t)):
                next_vel = vel + DT * (a[i-1] - damping * vel)
                offset[i] = offset[i-1] + DT * .5 * (next_vel+vel)
                vel = next_vel
            xy = measured + offset - center
            window = t >= t[-1]-.20
            v = np.polyfit(t[window]-t[-1], xy[window], 1)[0]
            values.append(dict(gain_fraction=gain, damping_s_inv=damping,
                               radial_mm=float(np.linalg.norm(xy[-1])), speed_mm_s=float(np.linalg.norm(v)),
                               end_xy_mm=xy[-1].tolist(), max_from_observer_zero_mm=float(np.linalg.norm(xy+center,axis=1).max())))
        results.append(dict(opposite_roll_counts=excursion, opposite_roll_recovery_s=recovery_s,
                            tip_up_counts=tip_counts, scenarios=values))
    return dict(assumptions="Condition on the same observed onset and the same disturbances until the final "
                "camera receipt before the real guard. Reversal is spliced at the last plateau sample before "
                "descent, using the older right-active-braking stroke scaled to the requested opposite tilt. "
                "Recovery onset and scaled preloaded pitch response are hypothetical encoder paths. "
                "Only incremental gravity and linear differential damping are modelled. This does not "
                "predict the real wrist response, changed contact, later rest or full-episode success.",
                last_compared_s=float(t[-1]), pitch_trigger_replay_s=float(receipt), results=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
