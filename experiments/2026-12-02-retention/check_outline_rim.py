"""Check the flat outer fan hypothesis on short, recorded rolls beyond the central height field."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fit_interior_tilt as replay
import mujoco
import numpy as np
from fit_outline_paths import TRACKS
from right_side_paths import EARLY, RIGHT
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.env import BalanceEnv
from sim.retention_pulse import PulseEnv
from sim.retention_surface import HALF, fan_spec


class RimEnv(PulseEnv):
    def __init__(
        self, rise, width, right_profile=None, *, right_surface=None, outer_surface=None
    ):
        self.warp_contact_capacity = 512 if outer_surface is not None else 64
        self.outer_surface = outer_surface
        self.right_surface = right_surface
        self.width = width
        self.right_profile = right_profile
        self.rise = rise
        super().__init__()

    def _load_model(self, light, grip_rot_deg, tray, *, measured_mount=False):
        return BalanceEnv._load_model(
            light,
            grip_rot_deg,
            tray,
            measured_mount=measured_mount,
            fan_spec=fan_spec(
                self.rise,
                self.width,
                self.right_profile,
                right_surface=self.right_surface,
                outer_surface=self.outer_surface,
            ),
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        xy = self.initial_xy / 1000
        if np.max(abs(xy)) > HALF:
            # Place the sphere against the compiled facets, including overhang
            # and simultaneous contact at the seam of a narrow edge band.
            normal = self.blade_frame()[1]
            origin = self.d.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
            lo, hi = -0.004, 0.004
            support_normal = None
            for _ in range(16):
                mid = (lo + hi) / 2
                self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = origin + mid * normal
                mujoco.mj_forward(self.m, self.d)
                contacts = [
                    c
                    for c in self.d.contact
                    if self.ball_geom in c.geom
                    and any(g in self.support_ids for g in c.geom)
                    and c.dist <= 0
                ]
                if contacts:
                    lo = mid
                    support_normal = (
                        min(contacts, key=lambda c: c.dist).frame[:3].copy()
                    )
                else:
                    hi = mid
            if support_normal is None or abs(support_normal @ normal) < 0.5:
                raise ValueError(
                    "could not establish support at the measured ball centre"
                )
            self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = origin + hi * normal
            velocity = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
            velocity -= normal * (
                (velocity @ support_normal) / (normal @ support_normal)
            )
            mujoco.mj_forward(self.m, self.d)
        return obs, info


def init(rise, width):
    replay.ENV = RimEnv(rise, width)


def segments(records):
    scans = {}
    for name in (RIGHT, EARLY):
        r = records[name]
        t = np.array([0, *r["times"]])
        xy = np.array([r["pos"], *r["xy"]])
        last = -1
        for j in range(2, len(t) - 3):
            if xy[j, 0] < 60 or abs(xy[j, 1]) > 60 or t[j] - last < 0.25:
                continue
            near = abs(t - t[j]) <= 0.30
            future = (t > t[j]) & (t <= t[j] + 0.70)
            if near.sum() < 4 or future.sum() < 4:
                continue
            coeff = np.polyfit(t[near] - t[j], xy[near], 2)
            scans[f"{name}@{j}"] = {
                "q": r["q"],
                "pos": xy[j].tolist(),
                "v": coeff[1].tolist(),
                "times": (t[future] - t[j]).tolist(),
                "xy": xy[future].tolist(),
                "horizon": float(t[future][-1] - t[j] + 0.01),
                "start_s": t[j],
                "source": name,
            }
            last = t[j]
    return scans


def main(out, workers, band):
    width = 0.008 if band else None
    prefix = "band" if band else "rim"
    rec = json.loads((out / "records.json").read_bytes())
    fit = json.loads((out / "physics.json").read_bytes())
    best = min(fit["check"], key=lambda i: sum(fit["scores"][i]))
    ids = ["5-155", best]
    sub = segments(rec)
    if not band:
        save(out / "rim-segments.json", sub)
    items = sub | {n: rec[n] for n in TRACKS}
    scores, rows = {}, []
    for rise in (-1.2, -0.6, 0.0, 0.6, 1.2):
        pairs = [(i, n) for i in ids for n in items]
        jobs = [(items[n], fit["models"][i], 1) for i, n in pairs]
        with ProcessPoolExecutor(
            workers, initializer=init, initargs=(rise / 1000, width)
        ) as pool:
            cpu = list(pool.map(replay.cpu, jobs, chunksize=2))
        init(rise / 1000, width)
        gpu = replay.gpu(jobs)
        rs = [
            {"model": i, "segment": n, "rise": rise, "cpu": a, "gpu": b}
            for (i, n), a, b in zip(pairs, cpu, gpu, strict=True)
        ]
        rows += rs
        scores[str(rise)] = {
            n: {
                b: float(
                    np.mean(
                        [r[b]["rmse"] for r in rs if r["segment"].startswith(n + "@")]
                    )
                )
                for b in ("cpu", "gpu")
            }
            for n in (RIGHT, EARLY)
        }
    save(out / (prefix + "-sensitivity.json"), {"models": ids, "scores": scores})
    write_rows(out / (prefix + "-paths.jsonl.gz"), rows)
    print(scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--band", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.band)
