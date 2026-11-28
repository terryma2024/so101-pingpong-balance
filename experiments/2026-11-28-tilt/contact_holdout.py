"""Identify rolling resistance on early trials and score new placements without refitting."""

from pathlib import Path
import argparse
import json
import numpy as np

training = ["193453", "202343", "202911"]
testing = ["204000", "204709"]
dt = 1 / 60


def trace(root, stamp):
    with np.load(root / f"real_{stamp}.npz") as z:
        t = np.r_[z["t"], z["post_t"]]
        receipt = np.r_[z["frame_s"], z["post_frame_s"]]
        det = np.vstack((z["det"], z["post_det"]))
        h = np.c_[det[:, :2], np.ones(len(t))] @ z["centroid_homography"].T
        xy = 10 * (
            h[:, :2] / h[:, 2:] + [0, z["centroid_w_offset_cm"]] - z["physical_zero_cm"]
        )
        q = np.vstack((z["q"], z["post_q"])) - z["marked_home_deg"]
        g = np.c_[q[:, 4], -np.sum(q[:, 1:4], axis=1)]
        done = float(z["control_end_s"])
    fresh = np.r_[True, np.diff(receipt) > 0]
    visible = (det[:, 3] > 0) & (np.linalg.norm(xy, axis=1) < 40)
    stop = np.flatnonzero(fresh & ~visible)
    if len(stop):
        fresh[stop[0] :] = False
    # Relative receipt timing and a single nominal exposure lag, common to all trials.
    tf = receipt[fresh] - 1 / 30
    tm = np.arange(max(tf[0], 0), tf[-1], dt)
    return (
        tm,
        np.column_stack([np.interp(tm, t, x) for x in g.T]),
        np.column_stack([np.interp(tm, tf, x) for x in xy[fresh].T]),
        done,
    )


def simulate(data, parameters):
    t, angles, obs, end = data
    n = len(parameters)
    pos = np.broadcast_to(np.median(obs[t < t[0] + 0.25], axis=0), (n, 2)).copy()
    vel = np.zeros_like(pos)
    sse = np.zeros(n)
    sse_active = np.zeros(n)
    bias = parameters[:, 2:4]
    slope = parameters[:, 4:6] / 20
    static, drag = parameters[:, :2].T
    onset = np.full(n, np.nan)
    for i, a in enumerate(angles):
        distance = np.linalg.norm(pos - obs[0], axis=1)
        onset[(distance > 3) & ~np.isfinite(onset)] = t[i]
        err = np.minimum(np.sum((pos - obs[i]) ** 2, axis=1), 200**2)
        sse += err
        if t[i] < end:
            sse_active += err
        grade = a + bias + np.clip(pos, -40, 40) * slope
        stationary = (np.sum(vel**2, axis=1) < 0.02**2) & (
            np.sum(grade**2, axis=1) <= static**2
        )
        free = vel - 102.73 * dt * grade
        speed = np.linalg.norm(free, axis=1)
        next_vel = (
            free
            * np.maximum(0, 1 - (102.73 * dt * drag) / np.maximum(speed, 1e-10))[
                :, None
            ]
        )
        next_vel[stationary] = 0
        pos += dt * 0.5 * (vel + next_vel)
        vel = next_vel
    return np.sqrt(sse / len(t)), np.sqrt(sse_active / np.sum(t < end)), onset


def identify(data, curved):
    low = np.array([0, 0, -1, -1, -1.5, -1.5])
    hi = np.array([1.6, 0.7, 1, 1, 1.5, 1.5])
    rng = np.random.default_rng(5940)
    population = rng.uniform(low, hi, (512, 6))
    population[0] = 0
    for i in range(5):
        if not curved:
            population[:, 4:6] = 0
        population[:, 1] = np.minimum(population[:, 0], population[:, 1])
        errors = np.array([simulate(data[k], population)[0] for k in training])
        loss = np.mean(np.log1p(errors), axis=0)
        best = population[np.argsort(loss)[:32]]
        if i != 4:
            new = best[rng.integers(len(best), size=480)] + rng.normal(
                size=(480, 6)
            ) * (hi - low) * (0.12 / (i + 1))
            population = np.vstack([best, np.clip(new, low, hi)])
    return best[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = {s: trace(root, s) for s in training + testing}
    r = {
        "fit": training,
        "holdout": testing,
        "parameters": "static_deg, sliding_deg, bias_right_deg, bias_tip_deg, local_slope_right_and_tip_deg_per_20mm",
        "model": "Initially at rest. Drive projected hollow-shell gravity with measured angles. Integrate at 60 Hz; static breakaway then sliding resistance. Score continuous detections before 40 mm. Clip position error at 200 mm for scoring.",
    }
    for name, pars in [
        ("rigid", np.zeros(6)),
        ("uniform", identify(data, False)),
        ("local", identify(data, True)),
    ]:
        rr = {}
        for k, v in data.items():
            err, active, on = simulate(v, pars[None, :])
            observed = np.flatnonzero(np.linalg.norm(v[2] - v[2][0], axis=1) > 3)
            rr[k] = dict(
                full_rmse_mm=err[0],
                action_window_rmse_mm=active[0],
                pred_first_3mm_s=float(on[0]) if np.isfinite(on[0]) else None,
                observed_first_3mm_s=v[0][observed[0]] if len(observed) else None,
            )
        r[name] = {"parameter": pars.tolist(), "trials": rr}
    args.out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
