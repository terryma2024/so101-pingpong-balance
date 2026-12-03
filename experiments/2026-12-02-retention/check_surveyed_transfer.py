"""Forecast two archived wrist poses with measured rim grades and side-view loss times."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from check_profile_launch import counts
from check_right_low_motion import fit_launch_velocity, predict
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read

from sim.env import follower_angles
from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv


def recordings():
    parent = Path("outputs/ball-response")
    sources = read(parent / "level-table-comparison/results.json")["trials"]
    rows = []
    for trial in sources:
        folder = parent / trial["clip"]
        source = folder.parent
        meta = read(folder / "release-analysis.json")
        ruler = read(source / "height-measurement.json")
        grade = [ruler["axes"][axis]["angle_deg"] for axis in ("u", "w")]
        files = [
            folder / "capture.npz",
            folder / "release-pose.npz",
            source / "height-measurement.json",
            folder / "release-analysis.json",
        ]
        with np.load(files[0]) as cap, np.load(files[1]) as pose:
            ix = np.arange(
                meta["clear_wrist_frames"][0], meta["clear_wrist_frames"][1] + 1
            )
            release = max(cap["side_host_s"][meta["side_release_frames"]])
            stamps = cap["wrist_host_s"][ix]
            assert np.all(stamps > release) and np.all(cap["det"][ix, 3] > 0)
            coords = (
                np.c_[cap["det"][ix, :2], np.ones(len(ix))]
                @ pose["centroid_homography"].T
            )
            xy = 10 * (
                coords[:, :2] / coords[:, 2:] + [0, pose["centroid_w_offset_cm"]]
            )
            np.testing.assert_allclose(xy[0], trial["clear_start_mm"], atol=1e-6)
            side = cap["side_host_s"][meta["side_departure_bracket_frames"]] - stamps[0]
            assert 0 < side[0] < side[1]
            rows.append(
                {
                    "clip": trial["clip"],
                    "grade": grade,
                    "survey_pose": ruler["center_pose_deg"],
                    "joints": pose["home_deg"][:5].tolist(),
                    "start": counts(pose["home_deg"]).tolist(),
                    "hold": counts(pose["hold_goal_deg"]).tolist(),
                    "time": (stamps - stamps[0]).tolist(),
                    "xy": xy.tolist(),
                    "frames": ix.tolist(),
                    "side_loss_s": side.tolist(),
                    "sha256": {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files
                    },
                }
            )
    return rows


def grade_change(env, clips):
    low, high = clips
    env.reset(
        seed=1, options={"joints_deg": low["survey_pose"], "grade_deg": low["grade"]}
    )
    result = {}
    for key, q in [
        ("low", low["survey_pose"]),
        ("wrist_only", low["survey_pose"][:3] + high["survey_pose"][3:]),
        ("high", high["survey_pose"]),
    ]:
        env.d.qpos[env.q_adr] = follower_angles(q)
        mujoco.mj_forward(env.m, env.d)
        _, _, u, w = env.blade_frame()
        result[key] = np.rad2deg(np.arcsin([u[2], w[2]])).tolist()
    np.testing.assert_allclose(result["low"], low["grade"], atol=1e-7)
    return result


def main(out, workers, refined=False):
    last = out.parent / "position-opening6"
    base = read(last / "base-policy.json")
    clips = recordings()
    env = PulseEnv()
    save(
        out / "paired-ruler-records.json",
        {"clips": clips, "frame_grades": grade_change(env, clips)},
    )
    shapes = read(out / "shapes.json")
    a = read(out / "surface-selection.json")
    b = read(last / "mobile-tip-selection.json")
    names = [
        "plane",
        *(a[str(i)]["shape"] for i in (1, 2)),
        *("parent-" + b[str(i)]["shape"] for i in (1, 2)),
    ]
    prefix = "paired-ruler"
    if refined:
        shapes = read(out / "refined-surfaces.json")
        accepted = read(out / "loss-refined-check.json")
        names = [
            "plane",
            *sorted(
                k
                for k, v in accepted.items()
                if all(r["both_in_window"] for rs in v.values() for r in rs)
            ),
        ]
        prefix = "paired-ruler-refined"
    fit = read(out / "high-pitch-return.json")["refit"]
    orig = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    pars = [
        orig[0],
        fit["parameters"][0],
        orig[2],
        fit["parameters"][1],
        fit["parameters"][2],
    ]
    plans = read(out / "lift-selection.json")
    jobs = []
    rows = []
    for i, c in enumerate(clips):
        t = np.array(c["time"])
        xy = np.array(c["xy"])
        for name in dict.fromkeys(names):
            for mu in (0.04, 0.06):
                for spin in (0, 1):
                    opt = {
                        "group": "warp",
                        "joints_deg": c["joints"],
                        "start_counts": c["start"],
                        "settled_hold": True,
                        "hold_counts": c["hold"],
                        "profile": None if name == "plane" else "tip-low",
                        "grade_deg": c["grade"],
                        "shape": [0, 0, 0],
                        "start_mm": xy[0].tolist(),
                        "spin_ratio": spin,
                        "pitch_delay_ticks": 2,
                        "horizon": 60,
                    }
                    if name != "plane":
                        opt.update(shapes[name])
                    physical = dict(opt, contact=Contact(mu, 0.00020, 0.00035))
                    v = fit_launch_velocity(env, physical, t, xy, 3)
                    opt["velocity_mm_s"] = v.tolist()
                    error = None
                    try:
                        curve = predict(env, physical, v, t)
                    except RuntimeError as exc:
                        if str(exc) != "ball fell within forecast window":
                            raise
                    else:
                        diff = (curve[2:] - curve[2]) - (xy[2:] - xy[2])
                        e = np.sum(diff**2, axis=1)
                        error = float(
                            np.sqrt(
                                np.diff(t[2:]) @ ((e[1:] + e[:-1]) / 2) / (t[-1] - t[2])
                            )
                        )
                    case = {
                        "id": f"table-{i}/{name}/{mu}/{spin}",
                        "seed": 681457 + i,
                        "options": opt,
                        "contact": [mu, 0.00020, 0.00035],
                        "group": "warp",
                        "family": 0,
                        "moving": True,
                    }
                    rows.append(
                        {
                            "id": case["id"],
                            "rmse": error,
                            "v": v.tolist(),
                            "side_loss_s": c["side_loss_s"],
                        }
                    )
                    jobs.append((case, {}, "fixed", "recorded"))
                    jobs.append((case, {}, "active", "recorded"))
                    if c["start"][1] >= 2351:
                        for tr in (1, 2):
                            recipe = dict(
                                plans[str(tr)]["options"],
                                empty_pitch_delay_ticks=fit["delay"],
                                empty_pitch_fit=pars,
                            )
                            for actor in ("fixed", "active"):
                                jobs.append((case, recipe, actor, f"lift-{tr}"))
    env.close()
    write_rows(out / f"{prefix}-forecasts.jsonl.gz", rows)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=2))
    write_rows(out / f"{prefix}-cpu.jsonl.gz", results)
    paired = []
    for plane in (True, False):
        ix = [
            i
            for i, j in enumerate(jobs)
            if (j[0]["options"]["profile"] is None) == plane
        ]
        paired.extend(
            gpu_checks(
                [jobs[i] for i in ix], [results[i] for i in ix], base, batch_size=32
            )
        )
    write_rows(out / f"{prefix}-paired.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--refined", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.refined)
