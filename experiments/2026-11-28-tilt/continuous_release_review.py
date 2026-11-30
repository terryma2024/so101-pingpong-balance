"""Compare measured wrist trajectories and score the scored interval separately from coast after cutoff."""

import json

import numpy as np
from continuous_catch_screen import run_case
from continuous_wrist_catch import settings, trial_settings
from receding_return import camera_trace
from right_return_score import score as wrist_score
from rolling_bias_transfer import ROOT, ball_interval, tray_grade


def first(mask, time):
    return float(time[np.flatnonzero(mask)[0]]) if np.any(mask) else None


def evaluate():
    source = "nov30-continuous-right-real"
    cfg, motors = settings()
    with np.load(ROOT / (source + ".npz")) as z:
        zero = float(z["action_start_host_s"])
        t, ft = z["host_s"] - zero, z["frame_host_s"] - zero
        center = np.array(
            json.loads((ROOT / "nov30-middle-real.json").read_text())["center_mm"]
        )
        score = wrist_score(z, zero, center)
        xy = z["xy_mm"] - center
        enc = np.column_stack([z["present"], z["pitch_present"]])
        goal = np.column_stack([z["goal"], z["pitch_goal"]])
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        obs = z["phase"] == "observe"
        valid = np.r_[True, np.diff(ft) > 0] & np.isfinite(xy).all(axis=1)
        during = valid & active
        after = valid & obs
        last_restart = np.flatnonzero(active & (z["phase"] == "restart"))[-1]
        restart_start = last_restart
        while restart_start > 0 and z["phase"][restart_start - 1] == "restart":
            restart_start -= 1
        min_dist = np.linalg.norm(xy[after], axis=1).min()
        cut = np.flatnonzero(obs)[0]
        valid_guard = after & (np.linalg.norm(z["xy_mm"], axis=1) >= 20)
        guard_end = first(valid_guard, ft)
        active_or_coast = active | obs
        compare = valid & active_or_coast & (ft - 0.04 >= 0) & (ft <= guard_end)
        slope = tray_grade(z["launch_q_deg"])
        launch = z["launch_roll_pitch_counts"]
        fits = np.array([record["contact"] for record in cfg["fitted"].values()])
        initial = np.array(score["baseline_relative_to_center_mm"])
        position = np.tile(initial, (len(fits), 1))
        speed = np.zeros_like(position)
        ticks = t[active_or_coast]
        encoder = enc[active_or_coast]
        traces = [position.copy()]
        for i, dt in enumerate(np.diff(ticks)):
            position, speed = ball_interval(
                position,
                speed,
                encoder[i],
                encoder[i + 1],
                launch,
                slope,
                fits,
                dt=dt / 4,
            )
            traces.append(position.copy())
        traces = np.stack(traces)
        models = {}
        for j, name in enumerate(cfg["fitted"]):
            pred = np.column_stack(
                [np.interp(ft[compare] - 0.04, ticks, axis) for axis in traces[:, j].T]
            )
            error = np.linalg.norm(pred - xy[compare], axis=1)
            mask = during[compare]
            models[name] = dict(
                active_rmse_mm=float(np.mean(error[mask] ** 2) ** 0.5),
                passive_to_guard_rmse_mm=float(np.mean(error[~mask] ** 2) ** 0.5),
                predicted_at_guard_mm=pred[-1].tolist(),
            )
        early = ticks <= 0.70
        hil = {}
        for label in ("right8", "right8p5"):
            with np.load(ROOT / f"nov30-continuous-{label}-hil.npz") as empty:
                difference = encoder[early, 0] - np.interp(
                    ticks[early], empty["t"], empty["encoder"][:, 0]
                )
                hil[label] = float(np.mean(difference**2) ** 0.5)
        coast = dict(
            last_restart_s=float(t[restart_start]),
            first_observe_s=float(t[cut]),
            last_written_counts=goal[cut].tolist(),
            final_active_counts=enc[cut - 1].tolist(),
            passive_peak_roll_count=int(enc[obs, 0].max()),
            passive_closest_mm=float(min_dist),
            first_passive_inside_6_s=first(
                after & (np.linalg.norm(xy, axis=1) <= 6), ft
            ),
            first_passive_20mm_guard_s=guard_end,
            first_lost_after_guard_s=first(
                obs & ~np.isfinite(xy).all(axis=1) & (t > guard_end), t
            ),
        )
    with np.load(ROOT / "nov30-continuous-right-side.npz") as z:
        side_t, side_xy = z["side_s"], z["side_aligned_px"]
        base = np.nanmedian(side_xy[side_t < 0], axis=0)
        delta = np.linalg.norm(side_xy - base, axis=1)
        coast["side_first_over_5px_s"] = first((side_t >= 0) & (delta >= 5), side_t)
        coast["side_first_over_20px_s"] = first((side_t >= 0) & (delta >= 20), side_t)
    camera = camera_trace("nov30-right-return-real")
    return dict(
        scored_interval=score,
        after_control=coast,
        roll_first_070_rmse_counts=hil,
        fixed_models_on_actual_encoders=models,
        protected_simulated_release={
            name: run_case(source, fit["contact"], camera, motors, trial_settings(cfg))
            for name, fit in cfg["fitted"].items()
        },
        assumptions="Time is relative to activation. Post-cutoff ball positions use fresh wrist frames, and side displacement uses registered fan features in pixels. The virtual-contact replay uses the full measured actuator trajectory and a 40 ms wrist exposure lag. Errors after a model would have crossed the guard describe open-loop divergence; they do not certify an alternate policy.",
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
