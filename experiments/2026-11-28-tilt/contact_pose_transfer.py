"""Cross-validate whether contact parameters transfer better in a shared encoder frame."""

import argparse
import json
from pathlib import Path
import numpy as np
from contact_holdout import dt, identify, simulate, testing, trace, training

ROOT = Path(__file__).resolve().parent
PULSES = ("single-roll-reversal", "right-release-correction")


def grade(q):
    return np.stack((q[..., 4], -q[..., 1:4].sum(axis=-1)), axis=-1)


def pulse_trace(name, level):
    with np.load(ROOT / (name + ".npz")) as z:
        newer = name == PULSES[1]
        start = z["action_start_host_s" if newer else "pulse_start_host_s"]
        t = z["host_s"] - start
        frame = z["wrist_host_s"] - start - 1 / 30
        detection = z["wrist_detection"]
        h = np.c_[detection[:, :2], np.ones(len(frame))] @ z["centroid_homography"].T
        xy = 10 * (
            h[:, :2] / h[:, 2:] + [0, z["centroid_w_offset_cm"]] - z["physical_zero_cm"]
        )
        # Only wrist roll was commanded or sampled throughout these trials.
        pose = z["reference_q_deg" if newer else "launch_q_deg"].copy()
        angles = np.tile(grade(pose) - grade(level), (len(t), 1))
        angles[:, 0] += (z["present"] - 2080) * 360 / 4095
        end = t[z["phase"] == "observe"][0]
    visible = (detection[:, 3] > 0) & (np.linalg.norm(xy, axis=1) < 40)
    lost = np.flatnonzero((frame >= 0) & ~visible)
    if len(lost):
        visible[lost[0] :] = False
    grid = np.arange(max(0, frame[visible][0]), min(frame[visible][-1], t[-1]), dt)
    return (
        grid,
        np.column_stack([np.interp(grid, t, a) for a in angles.T]),
        np.column_stack(
            [np.interp(grid, frame[visible], col[visible]) for col in xy.T]
        ),
        end,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(ROOT / "real_193453.npz") as z:
        common = z["marked_home_deg"]
    with np.load(ROOT / "relevel-center.npz") as z:
        centered = z["home_deg"]
    trials = training + testing + ["211306", "211746"]
    result = {
        "fit": training,
        "held_out": testing + ["211306", "211746", *PULSES],
        "common_reference_deg": common.tolist(),
        "pulse_local_reference_deg": centered.tolist(),
        "assumptions": "Pitch grade follows the sum of shoulder lift, elbow and wrist flex. Relating different clamping events by encoder angles assumes the fan mount has not shifted. Score through first loss or 40 mm. The two roll pulses sample only the roll encoder during motion.",
    }
    for frame in ("trial_reference", "common_encoder_reference"):
        data = {}
        for trial in trials:
            t, angles, xy, end = trace(ROOT, trial)
            if frame == "common_encoder_reference":
                with np.load(ROOT / f"real_{trial}.npz") as z:
                    angles += grade(z["marked_home_deg"]) - grade(common)
            data[trial] = t, angles, xy, end
        for name in PULSES:
            data[name] = pulse_trace(
                name, common if frame == "common_encoder_reference" else centered
            )
        result[frame] = {}
        for name, curved in [("uniform", False), ("local", True)]:
            pars = identify(data, curved)
            scores = {}
            for key, trial in data.items():
                rms, active, onset = simulate(trial, pars[None, :])
                t, _, xy, _ = trial
                observed = np.flatnonzero(np.linalg.norm(xy - xy[0], axis=1) > 3)
                scores[key] = dict(
                    rmse_mm=rms[0],
                    active_rmse_mm=active[0],
                    predicted_first_3mm_s=float(onset[0])
                    if np.isfinite(onset[0])
                    else None,
                    observed_first_3mm_s=float(t[observed[0]])
                    if len(observed)
                    else None,
                )
            held = [scores[key] for key in result["held_out"]]
            result[frame][name] = dict(
                parameter=pars.tolist(),
                scores=scores,
                heldout_wrist_3mm_classification_correct=sum(
                    (s["predicted_first_3mm_s"] is None)
                    == (s["observed_first_3mm_s"] is None)
                    for s in held
                ),
                heldout_median_rmse_mm=float(np.median([s["rmse_mm"] for s in held])),
            )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
