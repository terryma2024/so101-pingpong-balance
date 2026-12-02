"""Check post-return spin decay against disjoint printed-feature transitions in the settled STEP wrist."""

import argparse
import json
from itertools import product
from pathlib import Path

import fit_interior_tilt as still
import mujoco
import numpy as np
from moving_anchors import DATA, PRIOR, STEP
from train_camera_feedback import save


def interpolate(grid, times, values):
    return np.stack([np.interp(grid, times, col) for col in np.array(values).T], axis=1)


def main(out):
    first, last = json.loads((out / "spin-halves.json").read_bytes())
    if any(r.get("status") != "screened" for r in (first, last)):
        save(
            out / "spin-contact.json",
            {"status": "unidentified", "first": first, "last": last, "rows": []},
        )
        return
    lo = last["first_receipt"] - 0.04
    hi = last["last_receipt"] - 0.04
    old = json.loads((out / "lobe-shots.json").read_bytes())[f"{STEP}/3.0"]
    with np.load(DATA / (STEP + ".npz")) as z:
        mt = z["host_s"] - z["action_start_host_s"]
        indices = np.arange(np.searchsorted(mt, lo) - 1, np.searchsorted(mt, hi) + 1)
        if np.ptp(z["present"][indices]) or np.ptp(z["pitch_present"][indices]):
            raise ValueError("split spin check requires a settled wrist")
    obs = json.loads((out / "moving-side.json").read_bytes())[STEP]["rows"]
    t = np.array([r["t"] - 0.04 - lo for r in obs])
    xy = np.array([r["xy"] for r in obs])
    local = abs(t) < 0.26
    poly = np.polyfit(t[local], xy[local], 2)
    duration = hi - lo
    shot = dict(
        old, pos=poly[2].tolist(), v=poly[1].tolist(), horizon=float(duration + 0.04)
    )
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    ids = json.loads((out / "held.json").read_bytes())["models"]
    still.init()
    env = still.ENV
    original = env.m.geom_friction[env.ids, 1].copy()
    rows = []
    settings = [
        (*pair, None)
        for pair in product((0.08, 0.02, 0.005), (0.005, 0.0005, 0.00005, 0.000005))
    ]
    settings.extend((0.08, 0.00005, width) for width in (8, 20))
    center = poly[2] + poly[1] * (duration / 2)
    for k in ids:
        for slide, torsion, width in settings:
            physics = fit["models"][k].copy()
            physics[0] = slide
            patch = (
                [*center.tolist(), width, 0.005 / 0.08, 1.0]
                if width is not None
                else None
            )
            env.m.geom_friction[env.ids, 1] = torsion
            still.reset(dict(shot, slip_patch=patch), physics, first["omega"])
            times = [0.0]
            omegas = [first["omega"]]
            path = [shot["pos"]]
            while times[-1] < duration:
                env.step((0, 0))
                mujoco.mj_forward(env.m, env.d)
                _, n, u, w = env.blade_frame()
                rot = env.d.xmat[env.ball_body].reshape(3, 3)
                omega = (
                    np.array([u, w, n])
                    @ rot
                    @ env.d.qvel[env.ball_vadr + 3 : env.ball_vadr + 6]
                )
                times.append(env.tick / 30)
                omegas.append(omega.tolist())
                path.append(env.truth[-1].copy())
            grid = np.linspace(0, duration, 41)
            average = (
                np.trapezoid(interpolate(grid, times, omegas), grid, axis=0) / duration
            )
            target = np.stack([np.interp(grid, t, axis) for axis in xy.T], axis=1)
            error = (
                np.mean(np.sum((interpolate(grid, times, path) - target) ** 2, axis=1))
                ** 0.5
            )
            rows.append(
                {
                    "model": k,
                    "sliding": slide,
                    "torsion": torsion,
                    "patch_width_mm": width,
                    "omega_mean": average.tolist(),
                    "omega_error": float(np.linalg.norm(average - last["omega"])),
                    "center_rmse_mm": float(error),
                }
            )
    env.m.geom_friction[env.ids, 1] = original
    save(
        out / "spin-contact.json",
        {
            "status": "screened",
            "first": first,
            "last": last,
            "initial": shot["pos"],
            "velocity": shot["v"],
            "patch_center_mm": center.tolist(),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
