"""Compare replay surface relief to the archived ruler transects after removing each placement's outer plane."""

import argparse
from pathlib import Path

import fit_cross_lobe as outer
import fit_interior_tilt as still
import fit_tip_exit as tip
import numpy as np
from fit_rest_return import MOVING, prepare
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_surface import GRID, HALF, RELIEF, TRANSECTS


def relief(env):
    # The four 80 mm locations are mesh vertices on cardinal rays. The inner knots
    # at ±40 mm and the centre are exact central height-field samples.
    outer_xy = np.array([[0, -80], [0, 80], [-80, 0], [80, 0]])
    heights = np.array([1000 * env.outer(xy / 1000) for xy in outer_xy])
    plane = np.linalg.lstsq(
        np.column_stack([np.ones(4), outer_xy]), heights, rcond=None
    )[0]
    grid = env.m.hfield_data.reshape(GRID, GRID)
    rows = {}
    for name, (edges, axis, inner) in TRANSECTS.items():
        loc = np.zeros((3, 2))
        loc[:, axis] = [-40, 0, 40]
        ix, iy = np.rint((loc / (HALF * 1000) + 1) * (GRID - 1) / 2).astype(int).T
        model = (grid[iy, ix] - 0.5) * 2 * RELIEF * 1000 - plane[0] - loc @ plane[1:]
        mount = np.linalg.lstsq(
            np.column_stack([np.ones(4), outer_xy]), edges, rcond=None
        )[0]
        measured = inner - mount[0] - loc @ mount[1:]
        rows[name] = {
            "measured_relief_mm": measured.tolist(),
            "simulated_relief_mm": model.tolist(),
            "rmse_mm": float(np.mean((model - measured) ** 2) ** 0.5),
        }
    return {"outer_local_height_mm": heights.tolist(), "placements": rows}


def main(out, prior):
    tip.init(out, prior)
    c, r = next(iter(outer.prev.TRACK.values()))
    surfaces = {}
    for name in ("baseline", "central", "tip", "late", "contact-surface", "terminal"):
        if name == "baseline":
            still.ENV = outer.CrossLobeEnv(*read(out / "surface-fit.json")["params"][0])
            core = outer.CORE
        else:
            params = [35, 15, 0, 0]
            if name == "contact-surface":
                late = read(out / "late-fit.json")
                params = late["params"][int(np.argmin(late["cpu_scores"]))]
            elif name == "terminal":
                params = read(out / "terminal-fit.json")["params"]
            elif name != "central":
                fit = read(out / (name + "-fit.json"))
                params = fit["params"][fit["selected"]]
            core = tip.environment(params)
        env = prepare((c, core, 0, 0, r))
        surfaces[name] = relief(env)
    save(out / "ruler-check.json", surfaces)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    a = p.parse_args()
    main(a.out, a.prior)
