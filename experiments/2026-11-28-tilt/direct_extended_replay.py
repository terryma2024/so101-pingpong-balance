"""Condition local grade uncertainty on the two stationary right-side releases."""
import itertools
import json
import numpy as np
from direct_return_screen import DEG, ROOT, hybrid_path, recorded, score


def cases():
    base = json.loads((ROOT / "nov30-direct-return-screen.json").read_text())["static_and_rolling"][0]["model"]
    with np.load(ROOT / "nov30-adjacent-starts.npz") as z:
        old_pose = z["rest_pose_samples"][-1]
    with np.load(ROOT / "nov30-direct-right-real.npz") as z:
        direct_pose = z["matched_empty_q_deg"]
    references = [recorded("nov30-right-return-real", old_pose), recorded("nov30-direct-right-real", direct_pose)]
    with np.load(ROOT / "nov30-direct-extended-empty.npz") as z:
        paths = []
        for seq in np.unique(z["sequence"]):
            mask = z["sequence"] == seq
            raw, times = z["present"][mask], z["t"][mask]
            paths.append((z["start_pose"][seq], np.r_[times, 10.4], np.r_[raw, raw[-1]]-raw[0]))
    rows = []
    for dx, dy in itertools.product((-2*DEG, 0., 2*DEG), repeat=2):
        model = dict(base, bias=[dx, dy])
        residuals = []
        for q, times, raw, initial, frames, observed in references:
            t, xy, edge = hybrid_path(q, times, raw, initial, model)
            if edge is not None:
                residuals.append(None)
                continue
            pred = np.column_stack([np.interp(frames, t, col) for col in xy.T])
            residuals.append(float(np.linalg.norm(pred-observed, axis=1).max()))
        runs = []
        if all(value is not None and value <= 1. for value in residuals):
            for seq, (q, times, raw) in enumerate(paths):
                t, xy, edge = hybrid_path(q, times, raw, np.array([9., 0.]), model)
                onset = np.flatnonzero(9.-xy[:, 0] >= 3.)
                runs.append(dict(sequence=seq, first_left_3mm_s=float(t[onset[0]]) if len(onset) else None,
                                 last_xy_mm=xy[-1].tolist(), **score(t, xy, edge)))
        rows.append(dict(grade_bias_deg=[dx, dy], max_observation_error_mm=residuals, forecast=runs))
    return dict(assumptions="Retain uniform grade offsets compatible to within 1 mm with both archived, "
                "independently placed quiet balls. Static and rolling thresholds frozen. Offsets of two encoder "
                "counts per axis are a sensitivity check, not a measured confidence interval. Full empty-tray "
                "trajectories from the longer pulse, including the measured return. An earlier visual brake "
                "may shorten the real excursion. Predicted score checks radius and speed, assuming noiseless "
                "sensing and the same neutral hold for the rest of the episode.", cases=rows)


if __name__ == "__main__":
    print(json.dumps(cases(), indent=2, allow_nan=False))
