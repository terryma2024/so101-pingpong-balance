"""Identify the roll response from weak/strong bench pulses and screen a middle pulse."""

import itertools
import json

import numpy as np
from servo_brake_transfer import ROOT, step

TRAIN = ("nov30-direct-empty", "nov30-direct-extended-empty")
CHECK = (
    "nov30-direct-early-trigger-empty",
    "nov30-direct-right-real",
    "nov30-direct-extended-real",
    "nov30-countergrade-real",
)
CUTOFF = 0.70


def traces(name):
    with np.load(ROOT / f"{name}.npz") as z:
        if "sequence" in z:
            t = z["t"]
            masks = [z["sequence"] == k for k in np.unique(z["sequence"])]
        else:
            t = z["host_s"] - z["action_start_host_s"]
            masks = [~np.isin(z["phase"], ["baseline", "observe"])]
        return [
            (t[m], z["goal"][m], z["present"][m])
            for base in masks
            if (m := base & (t <= 1.50)).any()
        ]


def excursion(t, enc):
    times = np.r_[0, t[(t > 0) & (t < CUTOFF)], CUTOFF]
    return float(np.trapezoid(np.maximum(0, np.interp(times, t, enc) - enc[0]), times))


def simulate_readback(t, commands, start, pars):
    encoder = plateau = np.full_like(pars[-1], start, dtype=float)
    positions = [encoder]
    for i in range(1, len(t)):
        encoder, plateau = step(encoder, plateau, commands[i], t[i] - t[i - 1], pars)
        positions.append(encoder)
    return np.array(positions)


def screen_command(
    pars, cap, stop_count, deadline, start, brake_goal=2082, correct=False
):
    t = np.arange(91) / 30
    encoder = plateau = np.full_like(pars[-1], start, dtype=float)
    written = np.full_like(encoder, 2093)
    braking = np.zeros_like(encoder, dtype=bool)
    brake_started = np.full_like(encoder, np.inf)
    holding = np.zeros_like(braking)
    trim = np.zeros_like(encoder)
    positions = []
    for tick in t:
        positions.append(encoder)
        trigger = ~braking & ((np.rint(encoder) >= stop_count) | (tick >= deadline))
        brake_started = np.where(trigger, tick, brake_started)
        braking |= trigger
        holding |= braking & (
            ((tick - brake_started >= 0.15) & (np.rint(encoder) <= 2090))
            | (tick - brake_started >= 0.70)
        )
        target = np.where(holding, 2093, np.where(braking, brake_goal, cap))
        if correct and tick >= 1.20:
            if tick == 1.20:
                trim = np.where(
                    np.rint(encoder) > 2090, -1, np.where(np.rint(encoder) < 2089, 1, 0)
                )
            reached = ((trim < 0) & (np.rint(encoder) <= 2090)) | (
                (trim > 0) & (np.rint(encoder) >= 2089)
            )
            trim = np.where(reached | (tick >= 1.80), 0, trim)
            target = np.where(trim < 0, 2078, np.where(trim > 0, 2102, 2093))
        written = written + np.clip(target - written, -2, 2)
        encoder, plateau = step(encoder, plateau, written, 1 / 30, pars)
    return t, np.array(positions)


def parameter_grid():
    grid = np.array(
        list(
            itertools.product(
                range(9, 16),
                range(10, 19),
                range(4, 9),
                range(5, 11),
                (0.35, 0.55, 0.75, 1.0),
            )
        )
    ).T
    return grid[:, (grid[0] > grid[2]) & (grid[1] > grid[3])]


def evaluate():
    grid = parameter_grid()
    losses = []
    for name in TRAIN:
        for t, g, y in traces(name):
            positions = simulate_readback(t, g, y[0], grid)
            losses.append(np.mean((positions - y[:, None]) ** 2, axis=0))
    rmse = np.sqrt(np.mean(losses, axis=0))
    best = int(np.argmin(rmse))
    # Retain all near fits on training only. This is a sensitivity range.
    eligible = rmse <= rmse[best] + 0.20
    checks = {}
    for name in CHECK:
        checks[name] = []
        for t, g, y in traces(name):
            pred = simulate_readback(t, g, y[0], grid[:, best])
            checks[name].append(
                {
                    "rmse_counts": float(np.sqrt(np.mean((pred - y) ** 2))),
                    "observed_count_s": excursion(t, y),
                    "predicted_count_s": excursion(t, pred),
                }
            )
    best_index = np.flatnonzero(eligible).tolist().index(best)
    candidates = []
    observed_weak = checks["nov30-direct-right-real"][0]["observed_count_s"]
    observed_strong = min(
        checks[k][0]["observed_count_s"]
        for k in ("nov30-direct-extended-real", "nov30-countergrade-real")
    )
    for cap, stop, deadline, brake_goal, correct in itertools.product(
        range(2103, 2108),
        (2096, 2097, 2098, 2099),
        (0.20, 0.24, 0.27, 0.30, 0.33),
        (2076, 2078, 2080, 2082),
        (False, True),
    ):
        nominal = []
        areas = []
        peaks = []
        final = []
        for start in (2089, 2090):
            t, positions = screen_command(
                grid[:, eligible], cap, stop, deadline, start, brake_goal, correct
            )
            window = t <= CUTOFF
            integrals = np.trapezoid(
                np.maximum(positions[window] - start, 0), t[window], axis=0
            )
            nominal.append(
                {
                    "start": start,
                    "area_count_s": float(integrals[best_index]),
                    "peak": float(positions[:, best_index].max()),
                }
            )
            areas.extend(integrals)
            peaks.extend(positions.max(axis=0))
            final.extend(positions[-1])
        low, med, high = np.percentile(areas, [0, 50, 100])
        candidates.append(
            {
                "best_fit_by_start": nominal,
                "cap": cap,
                "brake_goal": brake_goal,
                "one_home_correction": correct,
                "within_observed_area_bracket": bool(
                    low > observed_weak and high < observed_strong
                ),
                "worst_home_error_counts": int(
                    max(max(np.rint(final)) - 2090, 2089 - min(np.rint(final)), 0)
                ),
                "returned_in_start_window": int(
                    np.isin(np.rint(final), [2089, 2090]).sum()
                ),
                "motor_cases": len(final),
                "brake_at": stop,
                "deadline_s": deadline,
                "area_min_median_max_count_s": [float(low), float(med), float(high)],
                "peak_range_counts": [float(min(peaks)), float(max(peaks))],
                "returned_range_counts": [float(min(final)), float(max(final))],
                "worst_distance_to_3_8": float(max(abs(high - 3.8), abs(low - 3.8))),
            }
        )
    candidates.sort(
        key=lambda row: (
            not row["within_observed_area_bracket"],
            row["worst_home_error_counts"],
            -row["returned_in_start_window"],
            row["worst_distance_to_3_8"],
            abs(row["area_min_median_max_count_s"][1] - 3.8),
            max(
                abs(result["area_count_s"] - 3.8) for result in row["best_fit_by_start"]
            ),
        )
    )
    distinct = []
    for row in candidates:
        if all(
            row["best_fit_by_start"] != seen["best_fit_by_start"] for seen in distinct
        ):
            distinct.append(row)
        if len(distinct) == 3:
            break
    return {
        "fit_sources": TRAIN,
        "holdout": checks,
        "training_rmse_counts": float(rmse[best]),
        "parameter_order": [
            "positive_breakaway",
            "negative_breakaway",
            "positive_residual",
            "negative_residual",
            "response_per_tick",
        ],
        "best_parameters": grid[:, best].tolist(),
        "eligible_models": int(eligible.sum()),
        "assumptions": "Goal register read at each tick describes the preceding interval. Screen simulates a fixed pitch and a stationary ball until encoder/deadline brake. Each prediction uses the same 2-count command slew as hardware. Model ranges span the two observed starting encoders and fits within 0.20 counts of best training RMSE. Count-seconds integrate positive measured roll excursion up to 0.70 s. This predicts motor motion only.",
        "candidate_count": len(candidates),
        "ranking": "Keep near-fit launch areas between the measured quiet and overshooting runs, then minimize worst rounded encoder error outside [2089,2090] at 3 seconds, then maximize the number returned, then minimize the worst area error from 3.8 across both starts and all near fits, then the median error and finally the worst error under the best fit. Show the first three distinct nominal responses.",
        "shortlist": distinct,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
