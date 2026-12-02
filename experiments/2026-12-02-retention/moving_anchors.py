"""Reconstruct admissible moving-wrist takeovers from timestamped encoder and camera prefixes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from fit_moving_motor import advance, trace
from fit_outline_paths import PREVIOUS
from outline_observation import wrist_metric
from right_side_paths import DATA, EARLY, RIGHT
from train_camera_feedback import save

PRIOR = PREVIOUS.parent / "outline-control6"
STEP = "center-step-real"
NAMES = (EARLY, STEP)


def main(out):
    motors = json.loads((out / "moving-motor.json").read_bytes())["models"]
    data = json.loads((out / "moving-side.json").read_bytes())
    f = json.loads((PRIOR / "outline-fit.json").read_bytes())
    p = json.loads((PRIOR / "relative-grade.json").read_bytes())[EARLY]["fits"][0][
        "pose"
    ]
    mapping = dict(
        f["wrist_maps"][EARLY],
        rotation=cv2.Rodrigues(np.array(p[:3]))[0].tolist(),
        translation=p[3:],
    )
    ref_q = np.array(json.loads((PRIOR / "records.json").read_bytes())[RIGHT]["q"])
    results = {}
    for n in NAMES:
        with np.load(DATA / (n + ".npz")) as z:
            t = z["host_s"] - z["action_start_host_s"]
            wt = z["wrist_host_s"] - z["action_start_host_s"]
            raw = z["wrist_silhouette_mm"]
            enc = np.column_stack((z["present"], z["pitch_present"]))
            goals = np.column_stack((z["goal"], z["pitch_goal"]))
            q0 = z["launch_q_deg"]
            initial = int(z["launch_raw"])
        rows = data[n]["rows"]
        st = np.array([r["t"] for r in rows])
        side = np.array([r["xy"] for r in rows])
        gr = np.median([r["grade_deg"] for r in rows if 1.5 <= r["t"] <= 3.0], axis=0)
        valid = (t >= 1.5) & (t <= 3.0)
        final = q0.copy()
        final[4] += (np.median(enc[valid, 0]) - initial) * 360 / 4095
        dq = final - ref_q
        corr = gr - [dq[4], -sum(dq[1:4])]
        roll = enc[:, 0]
        j0 = np.flatnonzero((t > 0.45) & (roll >= 2078) & (goals[:, 0] >= 2076))[0]
        anchors = []
        for j in list(range(j0, j0 + 6)) + [np.flatnonzero(t >= t[j0] + 0.38)[0]]:
            now = t[j]
            ids = np.flatnonzero(
                (wt <= now) & (wt >= now - 0.48) & np.isfinite(raw).all(axis=1)
            )
            xy = wrist_metric(raw[ids], mapping)
            if len(ids) < 3 or np.max(np.linalg.norm(xy, axis=1)) >= 40:
                continue
            assert 2078 <= enc[j, 0] <= 2104 and 2076 <= goals[j, 0] <= 2106
            mt = np.flatnonzero((t >= wt[ids[0]] - 0.10) & (t <= now))
            real_goals = goals[mt].copy()
            real_goals[-1, 1] = 2354
            q = q0.copy()
            q[4] += (enc[j, 0] - initial) * 360 / 4095
            common = {
                "name": n,
                "q": q.tolist(),
                "initial": [initial, int(enc[j, 1])],
                "motor": enc[j].tolist(),
                "goal": real_goals[-1].tolist(),
                "seen_t": (wt[ids] - now - 0.04).tolist(),
                "received_t": (wt[ids] - now).tolist(),
                "seen_xy": xy.tolist(),
                "motor_t": (t[mt] - now).tolist(),
                "motor_xy": enc[mt].tolist(),
                "goal_xy": real_goals.tolist(),
                "frames": ids.tolist(),
                "warm_ticks": int((now - wt[ids[0]]) * 30),
                "receipt_s": float(now),
                "stage": int(j - j0),
                "count": len(ids),
                "grade_delta": corr.tolist(),
                "observed_pitch_goal": int(goals[j, 1]),
            }
            steps = np.flatnonzero((t >= -0.12) & (t <= now))
            rate = np.polyfit(t[j - 2 : j + 1] - now, enc[j - 2 : j + 1, 0], 1)[0]
            states = {}
            for m, (pars, follow) in motors.items():
                pars = np.array(pars)
                _, hist = trace(t[steps], goals[steps, 0], enc[steps, 0], pars, follow)
                # Invert the measured final interval under the fitted first-order lag.
                gain = 1 - (1 - pars[4]) ** (30 * (t[j] - t[j - 1]))
                dynamic = np.clip(
                    enc[j - 1, 0] + (enc[j, 0] - enc[j - 1, 0]) / gain,
                    min(enc[j, 0], goals[j, 0]),
                    max(enc[j, 0], goals[j, 0]),
                )
                for method, plateau in (
                    ("history", hist[-1]),
                    ("rate", dynamic),
                    ("reset", enc[j, 0]),
                ):
                    y = float(enc[j, 0])
                    plat = float(plateau)
                    forecast = []
                    for k in np.flatnonzero((t > now) & (t <= now + 0.30)):
                        y, plat = advance(
                            y, plat, goals[k, 0], t[k] - t[k - 1], pars, follow
                        )
                        forecast.append(float(np.rint(y) - enc[k, 0]))
                    states[m + "/" + method] = {
                        "plateau": float(plateau),
                        "counts_per_s": float(rate),
                        "forecast_errors": forecast,
                    }
            launches = {}
            for window in (3, 4):
                if len(ids) < window:
                    continue
                v = np.polyfit(wt[ids[-window:]] - now, xy[-window:], 1)[0]
                pos = xy[-1] + (now - wt[ids[-1]] + 0.04) * v
                launches["wrist" + str(window)] = [pos.tolist(), v.tolist()]
            pick = np.flatnonzero(st <= now)[-3:]
            v = np.polyfit(st[pick] - now, side[pick], 1)[0]
            launches["side"] = [
                (side[pick[-1]] + (now - st[pick[-1]] + 0.04) * v).tolist(),
                v.tolist(),
            ]
            anchors.append({"common": common, "states": states, "launches": launches})
        results[n] = {
            "anchors": anchors,
            "first_tick": int(j0),
            "grade_delta": corr.tolist(),
            "stable_grade": gr.tolist(),
        }
    save(out / "moving-anchors.json", results)


def case(row, motor, method, launch, seed, models):
    p, f = models[motor]
    c = row["common"]
    pos, v = row["launches"][launch]
    state = row["states"][motor + "/" + method]
    return dict(
        c,
        position=pos,
        velocity=v,
        radius=float(np.linalg.norm(pos)),
        camera_seed=int(seed),
        roll_parameters=p,
        roll_follow_counts=f if motor == "following" else None,
        moving_roll={k: state[k] for k in ("plateau", "counts_per_s")},
        launch_source=launch,
        servo=motor + "/" + method,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
