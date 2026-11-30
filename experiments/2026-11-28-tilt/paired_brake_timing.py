"""Screen achievable roll command timing through the latest real guard exposure."""

import json

import numpy as np

from continuous_wrist_catch import settings
from intermediate_roll import parameter_grid, simulate_readback
from rolling_bias_transfer import ROOT, ball_interval, tray_grade
from servo_brake_transfer import step


def screen():
    summary = json.loads((ROOT / "nov30-paired-hold-real.json").read_text())
    with np.load(ROOT / "nov30-paired-hold-real.npz") as z:
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        t = z["host_s"][active] - z["action_start_host_s"]
        exposure = z["frame_host_s"][active][-1] - z["action_start_host_s"] - .04
        roll, pitch = z["present"][active], z["pitch_present"][active]
        goal = z["goal"][active]
        launch, grade = z["launch_roll_pitch_counts"], tray_grade(z["launch_q_deg"])
    grid = parameter_grid()
    def loss(t, goals, measured):
        predicted = simulate_readback(t, goals, measured[0], grid)
        return np.mean((predicted - measured[:, None])**2, axis=0)
    errors = [loss(t, goal, roll)]
    with np.load(ROOT / "nov30-paired-restart-hil.npz") as z:
        for prefix in ("hold_", "hold-repeat_"):
            use = z[prefix+"t"] <= t[-1]
            errors.append(loss(z[prefix+"t"][use], z[prefix+"goal"][use, 0],
                               z[prefix+"encoder"][use, 0]))
    best = np.argsort(np.mean(errors, axis=0))[:8]
    parms = grid[:, best]
    old, _ = settings()
    fits = [summary["fit_on_this_release"]["contact"],
            old["fitted"]["nov30-middle-real"]["contact"]]
    rows = []
    for brake in (.400, .433, .467, .500, .533, .567):
        for floor in (2082, 2078, 2076):
            pos = np.broadcast_to(summary["baseline_relative_to_center_mm"], (len(best), len(fits), 2)).copy()
            vel = np.zeros_like(pos)
            enc = plateau = np.full(len(best), float(roll[0]))
            command = goal[0]
            history = [pos]
            wrist = [enc]
            for i, dt in enumerate(np.diff(t)):
                target = 2093 if t[i] < .30 else (2106 if t[i] < brake else floor)
                command += int(np.clip(target - command, -2, 2))
                next_enc, plateau = step(enc, plateau, command, dt, parms)
                start_pair = np.column_stack((enc, np.full(len(enc), pitch[i])))[:, None, :]
                next_pair = np.column_stack((next_enc, np.full(len(enc), pitch[i+1])))[:, None, :]
                pos, vel = ball_interval(pos, vel, start_pair, next_pair, launch, grade, fits, dt=dt/4)
                enc = next_enc
                wrist.append(enc)
                history.append(pos)
            j = np.searchsorted(t, exposure)
            weight = (exposure - t[j-1]) / (t[j] - t[j-1])
            tail = history[j-1] + weight*(history[j]-history[j-1])
            radius = np.linalg.norm(tail, axis=-1)
            trajectories = np.stack(wrist)
            rows.append(dict(brake_s=brake, floor=floor, min_peak_count=float(trajectories.max(axis=0).min()),
                             largest_peak_count=float(trajectories.max(axis=0).max()),
                             min_radius_mm=float(radius.min()), max_radius_mm=float(radius.max())))
    return dict(through_exposure_s=float(exposure), servo_parameters=parms.T.tolist(),
                three_run_rmse_counts=np.sqrt(np.array(errors)[:, best]).tolist(), candidates=rows,
                assumptions="Two contact fits and eight servo fits. Pitch follows actual encoders. Brake target held through actual guard exposure only. Predicted transient radius does not measure subsequent settling or validate hardware travel.")


if __name__ == "__main__":
    print(json.dumps(screen(), indent=2, allow_nan=False))
