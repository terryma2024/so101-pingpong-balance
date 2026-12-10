"""Compare rolling models with the ten recorded wrist trajectories on the current mount."""

import argparse
import gzip
import json
from copy import copy
from pathlib import Path
from types import MethodType

import numpy as np
from check_gpu_rolling_models import PRIOR
from current_motion_fit import AFTER, BEFORE, TRAIN, recordings

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv


def first_motion(times, offsets, valid):
    """Describe the first supported post-command frame at least 3 mm from release."""
    indices = np.flatnonzero(
        valid & (times > 0) & (np.linalg.norm(offsets, axis=1) >= 3)
    )
    if not len(indices):
        return None
    i = indices[0]
    return {"time_s": float(times[i]), "displacement_mm": offsets[i].tolist()}


def replay(
    clip,
    params,
    *,
    roll_angle_gain=1.0,
    include_track=False,
    before=BEFORE,
    after=AFTER,
):
    env = PulseEnv()
    t = np.arange(round(30 * (before + after)) + 1) / 30 - before
    motor = np.column_stack(
        [np.interp(t, clip["t"], v) for v in np.asarray(clip["enc"]).T]
    )
    sources = []
    dq = clip["q"] - env.ref_pose
    for p in params.values():
        env.reset(
            seed=3,
            options={
                "group": "nominal",
                "roll_angle_gain": roll_angle_gain,
                "joints_deg": clip["q"],
                "start_mm": clip["start_mm"],
                "start_counts": motor[0].astype(int),
                "hold_counts": clip["hold"],
                "velocity_mm_s": clip.get("velocity_mm_s", [0, 0]),
                **({"spin_ratio": clip["spin_ratio"]} if "spin_ratio" in clip else {}),
                "grade_deg": env.base_grade + [dq[4], -sum(dq[1:4])] + p[4:6],
                "shape": p[6:9],
                "center_offset_m": p[9],
                "interior_tilt_m": p[10:12] if len(p) >= 12 else None,
                "local_relief_m": p[12:] if len(p) > 12 else None,
                "contact": Contact(*p[:4]),
                "horizon": len(t) / 30,
            },
        )
        src = copy(env)
        src.m, src.d = copy(env.m), copy(env.d)
        sources.append(src)
    batch = WarpRelease(sources[0], 2, sources[1:])

    def imposed(w, goal):
        return motor[min(w.tick + 1, len(t) - 1)] - w.enc

    def frozen(w, goal):
        return np.zeros(2)

    for i, w in enumerate(batch.worlds):
        w._wrist_motion = MethodType(imposed if i % 2 == 0 else frozen, w)
    paths = [[w.truth[-1].copy()] for w in batch.worlds]
    for tick in range(1, len(t)):
        live = np.flatnonzero(~batch.done)
        batch.step([(0, 0)] * batch.size, [False] * batch.size)
        for i in live:
            w = batch.worlds[i]
            paths[i].append(w.truth[-1].copy())
            np.testing.assert_allclose(
                w.enc, motor[tick] if i % 2 == 0 else motor[0], atol=1e-5
            )
    f = np.asarray(clip["camera_s"])
    actual = np.asarray(clip["camera_mm"])
    for i, (w, path) in enumerate(zip(batch.worlds, paths, strict=True)):
        pred = np.column_stack(
            [np.interp(f, t[: len(path)], axis) for axis in np.array(path).T]
        )
        error = np.linalg.norm(pred - actual, axis=1)
        end = (
            t[len(path) - 1]
            if w.fall_s is None
            else min(t[len(path) - 1], w.fall_s - before)
        )
        error[f > end] = 120
        predicted = first_motion(f, pred - clip["start_mm"], f <= end)
        observed = first_motion(
            f, actual - clip["start_mm"], np.ones_like(f, dtype=bool)
        )
        row = {
            "model": list(params)[i // 2],
            "driven": i % 2 == 0,
            "before_rmse": float(np.sqrt(np.mean(error[f <= 0] ** 2)))
            if np.any(f <= 0)
            else None,
            "rmse": float(np.sqrt(np.mean(error[f > 0] ** 2))),
            "pred_moved": predicted is not None,
            "real_moved": observed is not None,
            "predicted_onset": predicted,
            "observed_onset": observed,
        }
        if include_track:
            row["predicted_xy_mm"] = pred.tolist()
            row["last_supported_s"] = float(end)
        yield row


def main(output, *, onset_bank=False):
    bank = json.loads(gzip.decompress((PRIOR / "refined/sweep.json.gz").read_bytes()))[
        "candidates"
    ]
    params = {
        str(r["id"]): r["physics"]
        for r in bank
        if r["center-brake-push"]["pass"] and r["nov30-lifted-pulse-real"]["pass"]
    }
    if onset_bank:
        report = (
            PRIOR.parent.parent
            / "center-recovery/rolling-window/physics-transfer.json.gz"
        )
        eligible = {
            str(r["model"])
            for r in json.loads(gzip.decompress(report.read_bytes()))["models"]
            if r["compatible"]
        }
        params = {key: value for key, value in params.items() if key in eligible}
    else:
        outline = json.loads(
            (PRIOR.parent / "outline-control6/observed-grade-fit.json").read_bytes()
        )
        params.update({k: outline["models"][k] for k in outline["accepted"]})

    rows = []
    for name, clip in recordings().items():
        for gain in (0.92, 1.0, 1.17) if onset_bank else (1.0,):
            for row in replay(
                clip, params, roll_angle_gain=gain, include_track=onset_bank
            ):
                if onset_bank and not row["driven"]:
                    continue
                rows.append(dict(row, name=name, fit=name in TRAIN, gain=gain))
    output.write_bytes(
        gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--onset-bank",
        action="store_true",
        help="Save camera-frame trajectories for the fixed-wrist-compatible models at three optical roll gains",
    )
    args = parser.parse_args()
    main(args.output, onset_bank=args.onset_bank)
