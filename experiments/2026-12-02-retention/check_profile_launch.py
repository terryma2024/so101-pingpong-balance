"""Replay recorded held wrists and camera-initialized releases on the measured surfaces."""

import argparse
import hashlib
from copy import copy
from pathlib import Path

import numpy as np
from check_right_low_motion import fixed_pose_options, predict
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import FixedWrist, finish_batch, outcome


def counts(angles):
    return np.rint(2047.5 + np.asarray(angles)[[4, 3]] * 4095 / 360).astype(int)


def cases(out):
    source = out.parent / "cross-profile6"
    older = load(source / "camera.jsonl.gz")
    tracks = {
        (r["clip"], r["geometry"], tuple(r["contact"]), r["spin"]): r
        for r in load(out / "profile-tracks.jsonl.gz")
    }
    fitted = load(out / "rounded-tracks.jsonl.gz")
    shapes = read(out / "rounded-shapes.json")
    folds = read(out / "rounded-fit.json")
    right = read(out / "profile-tracks.json")["right-low"]["folds"]
    manifest = []
    result = []
    env = PulseEnv()
    for i, c in enumerate(read(source / "clips.json")):
        rep, name = c["repeat"], c["measured_profile"]
        folder = (
            Path("outputs/ball-response")
            / c["source"]
            / f"repeat-{rep:02d}"
            / c["clip"]
        )
        path = folder / "release-pose.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"][path.name]
        with np.load(path) as z:
            np.testing.assert_allclose(z["home_deg"][:5], c["joints_deg"])
            start, hold = counts(z["home_deg"]), counts(z["hold_goal_deg"])
        env.reset(seed=1, options={"start_counts": start, "hold_counts": hold})
        manifest.append(
            {
                "clip": c["clip"],
                "profile": name,
                "repeat": rep,
                "start": start.tolist(),
                "hold": hold.tolist(),
                "guard": env.hold_reason,
                "pose_sha256": c["sha256"][path.name],
            }
        )
        if env.hold_reason:
            continue
        variants = []
        if name == "right-low":
            names = ["smooth-measured", *(f["selected"] for f in right)]
            for r in older:
                if r["clip"] == c["clip"] and r["geometry"] in names:
                    tag, contact, spin = r["geometry"], r["contact"], r["spin_ratio"]
                    future = tracks[c["clip"], tag, tuple(contact), spin][
                        "predicted_mm"
                    ]
                    opt = fixed_pose_options(
                        c, r["profile"], contact, spin, r["relief_scale"]
                    )
                    variants.append((tag, opt, r["v_mm_s"], contact, spin, future))
        elif name == "tip-low":
            keys = ["0,0,0", *(f["selected"] for f in folds[name]["folds"])]
            for r in fitted:
                if (r["profile"], r["repeat"]) == (name, rep) and r["key"] in keys:
                    key, contact, spin = r["key"], r["contact"], r["spin"]
                    opt = fixed_pose_options(c, name, contact, spin, 1.0) | shapes[key]
                    variants.append(
                        (key, opt, r["fit_v"], contact, spin, r["positions"][2:])
                    )
        assert len(variants) == 24
        for tag, opt, v, contact, spin, future in variants:
            opt.update(
                start_counts=start.tolist(),
                hold_counts=hold.tolist(),
                velocity_mm_s=v,
                horizon=60,
                pitch_delay_ticks=2,
            )
            opt["grade_deg"] = np.asarray(opt["grade_deg"]).tolist()
            passive = predict(env, opt, v, c["time_s"])
            np.testing.assert_allclose(passive[2:], future, atol=1e-6)
            del opt["contact"]
            result.append(
                {
                    "id": f"{name}/{rep}/{tag}/{contact[0]}/{contact[1]}/{spin}",
                    "seed": 580999 + i,
                    "options": opt,
                    "contact": contact,
                }
            )
    env.close()
    assert len(result) == 96
    return manifest, result


def run(out):
    manifest, scenes = cases(out)
    save(out / "loaded-poses.json", manifest)
    write_rows(out / "loaded-cases.jsonl.gz", scenes)
    selection = read(out / "profile-selection.json")
    bank = read(out / "profile-policies.json")
    labels = list(
        dict.fromkeys(
            ["base", "fixed", *(k for k in selection["chosen"].values() if k)]
        )
    )
    configs = {name: bank[name] for name in labels}
    loaded = read(out / "loaded-selection.json")
    rows = []
    env = PulseEnv()
    for i in range(0, len(scenes), 8):
        worlds = []
        chunk = scenes[i : i + 8]
        fold = loaded[str(3 - int(chunk[0]["id"].split("/")[1]))]
        assert all(
            c["id"].split("/")[:2] == chunk[0]["id"].split("/")[:2] for c in chunk
        )
        local_configs = dict(configs, held_opening=fold["policy"])
        records = []
        actors = []
        for c in chunk:
            opt = dict(c["options"], contact=Contact(*c["contact"]))
            for label in ["passive", *local_configs]:
                actor = (
                    FixedWrist()
                    if label == "passive"
                    else EdgePulseFeedback(local_configs[label])
                )
                obs, _ = env.reset(seed=c["seed"], options=opt)
                assert env.preparation is None and env.hold_reason is None
                actors.append(
                    FixedWrist()
                    if label == "passive"
                    else EdgePulseFeedback(local_configs[label])
                )
                while True:
                    tick = env.tick
                    action = (0, 0) if env.hold_reason else actor.step(obs)
                    obs, _, term, trunc, _ = env.step(
                        action, start_pulse=actor.started == tick
                    )
                    if term or trunc:
                        break
                records.append({"id": c["id"], "policy": label, "cpu": outcome(env)})
            first_obs, _ = env.reset(seed=c["seed"], options=opt)
            w = copy(env)
            w.m, w.d = copy(env.m), copy(env.d)
            worlds.append(w)
            np.testing.assert_array_equal(w.obs(), first_obs)
        for w in worlds:
            assert w.tick == 0 and len(w.samples) == 1 and w.samples[0][0] <= 0
            np.testing.assert_array_equal(w.truth[-1], w.initial_xy)
        batch = WarpRelease(worlds[0], len(local_configs) + 1, worlds[1:])
        finish_batch(batch, actors)
        for r, w in zip(records, batch.worlds, strict=True):
            rows.append(dict(r, gpu=outcome(w)))
    env.close()
    write_rows(out / "loaded-cpu-gpu.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--verify-inputs", action="store_true")
    a = p.parse_args()
    if a.verify_inputs:
        cases(a.out)
    else:
        run(a.out)
