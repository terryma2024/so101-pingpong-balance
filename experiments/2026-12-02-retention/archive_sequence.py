"""Verify frozen checkpoints, paired development releases, and the single-pulse opening gate."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from archive_wrist_study import (
    OUT,
    ROOT,
    RUNS,
    index,
    pack,
    policy_stats,
    read_rows,
    require_keys,
)


def save_examples(dest, primary, cases, comparison_rows, baseline):
    from sim.eval_retention import init_worker, run_one

    fitted = {r["id"]: r for r in comparison_rows}
    ids = list(fitted)
    hard = [
        i
        for i in ids
        if cases[i]["group"] == "combined"
        and cases[i]["moving"]
        and cases[i]["options"].get("profile") == "right-low"
    ]
    gain = lambda i: fitted[i]["time_s"] - baseline[i]["time_s"]
    picks = {
        "shortest_right_low": min(hard, key=lambda i: fitted[i]["time_s"]),
        "largest_gain": max(ids, key=gain),
        "largest_loss": min(ids, key=gain),
    }
    sources = [
        ("v5", str(ROOT / "launch-pulse-policy/s1-12.json")),
        (primary, str(dest / (primary + ".json"))),
    ]
    init_worker(sources, True)
    traces, index_rows = {}, []
    for i in dict.fromkeys(picks.values()):
        for label, _ in sources:
            trace = []
            result = run_one((cases[i], label), trace=trace)
            original = fitted[i] if label == primary else baseline[i]
            if (
                result["time_s"] != original["time_s"]
                or result["latched_low"] != original["latched_low"]
            ):
                raise ValueError(
                    "selected trace did not reproduce the original rollout"
                )
            key = i + "_" + label
            traces[key] = np.asarray(trace)
            index_rows.append({"key": key, "result": result, "case": cases[i]})
    np.savez_compressed(dest / "example-traces.npz", **traces)
    (dest / "examples.json").write_text(
        json.dumps(
            {
                "selection": picks,
                "columns": [
                    "time_s",
                    "true_right_mm",
                    "true_tip_mm",
                    "camera_right_mm",
                    "camera_tip_mm",
                    "roll_encoder",
                    "pitch_encoder",
                    "roll_goal",
                    "pitch_goal",
                ],
                "runs": index_rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def pose_stats(pose_file, label, digest):
    pose = index(
        [r for r in read_rows(pose_file) if r["policy"] == label], lambda r: r["id"]
    )
    new = json.loads(
        gzip.decompress(pose_file.with_suffix(".manifest.json.gz").read_bytes())
    )
    previous = json.loads(
        gzip.decompress((ROOT / "evaluation/poses.manifest.json.gz").read_bytes())
    )
    require_keys(pose, {c["id"] for c in previous["cases"]})
    if new["cases"] != previous["cases"] or new["controllers"][label] != digest:
        raise ValueError("pose study did not use the same cases and frozen primary")
    ids = sorted({c["base_id"] for c in new["cases"]})
    return {
        "pose_releases": len(ids),
        "pose_replays": len(pose),
        "pose_low_latches": sum(r["latched_low"] for r in pose.values()),
        "compliant_all_five": sum(
            all(
                pose[f"{i}-p{j}"]["censored"] and not pose[f"{i}-p{j}"]["latched_low"]
                for j in range(5)
            )
            for i in ids
        ),
        "pose_combined_moving_full60": sum(
            r["censored"] and not r["latched_low"]
            for r in pose.values()
            if r["group"] == "combined" and r["moving"]
        ),
    }


def followup_cohorts(
    dest,
    weight,
    selected_dev,
    long_file,
    pose_file,
    pose_label="sequence",
    long_archive="long-dev.jsonl.gz",
):
    from development_long_hold import manifest as long_manifest

    long = index(read_rows(long_file), lambda r: r["id"])
    require_keys(long, {c["id"] for c in long_manifest()})
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    for i, r in long.items():
        if (
            r["policy"] != "sequence"
            or ("policy_sha256" in r and r["policy_sha256"] != digest)
            or min(60, r["time_s"]) != selected_dev[i]["time_s"]
        ):
            raise ValueError("long replay differs in its first 60 seconds")
    stats = {
        "long_releases": len(long),
        "full300": sum(r["censored"] for r in long.values()),
        "mean300_s": float(np.mean([r["time_s"] for r in long.values()])),
        "falls_after60": sum(60 <= r["time_s"] < 300 for r in long.values()),
        **pose_stats(pose_file, pose_label, digest),
    }
    pack(long_file, dest / long_archive)
    pack(pose_file, dest / "five-poses.jsonl.gz")
    return stats


def audit_timing(dest, switch_file, primary, rows, ref, cases):
    digest = hashlib.sha256((dest / (primary + ".json")).read_bytes()).hexdigest()
    cpu = index(rows, lambda r: r["id"])
    tests = read_rows(switch_file)
    switches = index(tests, lambda r: (r["direction"], *r["switch"]))
    modes = ("actor-first", "script-first")
    ticks = (0, 3, 5, 6, 8, 10, 12, 16, 25, 38, 48)
    require_keys(switches, {(d, m, t) for d in range(8) for m in modes for t in ticks})
    original = switches[6, "actor-first", 48]
    if (
        any(
            r["policy_sha256"] != digest or r["case"] != original["case"] for r in tests
        )
        or original["time_s"] != cpu[original["case"]]["time_s"]
    ):
        raise ValueError("directional replay does not match frozen policy")
    for direction in range(8):
        for a, b in ((0, 48), (48, 0)):
            left, right = (
                switches[direction, modes[0], a],
                switches[direction, modes[1], b],
            )
            for key in ("time_s", "pulse_tick", "actor_inputs", "latched_low"):
                if left[key] != right[key]:
                    raise ValueError("equivalent instructions differed")
    pack(switch_file, dest / "switch-directions.jsonl.gz")
    spread = {}
    for t in (0, 3, 5):
        x = np.stack(
            [dict(switches[d, modes[0], 48]["actor_inputs"])[t] for d in range(8)]
        )
        span = np.ptp(x, axis=0)
        spread[t] = {
            "xy_span_mm": (span[:2] * 40).tolist(),
            "velocity_span_mm_s": (span[2:4] * 80).tolist(),
        }
    backend = json.loads(
        gzip.decompress((dest / "backend-comparison.json.gz").read_bytes())
    )
    paired = index(backend["rows"], lambda r: (r["id"], r["policy"]))
    require_keys(
        paired,
        {
            (i, label)
            for i, c in cases.items()
            if c["group"] == "combined"
            for label in ("v5", "sequence")
        },
    )
    if (
        backend["policy_sha256"]["sequence"] != digest
        or backend["horizon_s"] != 9
        or backend["policy_sha256"]["v5"]
        != hashlib.sha256(
            (ROOT / "launch-pulse-policy/s1-12.json").read_bytes()
        ).hexdigest()
        or backend["manifest_sha256"]
        != hashlib.sha256(
            (ROOT / "mjwarp-robust-policy/dev.manifest.json.gz").read_bytes()
        ).hexdigest()
    ):
        raise ValueError("backend comparison used a different cohort or policy")
    agreement = {}
    for label, baseline in (("sequence", cpu), ("v5", ref)):
        records = [r for (i, k), r in paired.items() if k == label]
        if any(
            min(9, baseline[r["id"]]["time_s"]) != r["cpu"]["time_s"] for r in records
        ):
            raise ValueError("short CPU run disagrees with original falls")
        agreement[label] = {
            "both_held": sum(
                r["cpu"]["censored"] and r["gpu"]["censored"] for r in records
            ),
            "both_fell": sum(
                not r["cpu"]["censored"] and not r["gpu"]["censored"] for r in records
            ),
            "cpu_only_held": sum(
                r["cpu"]["censored"] and not r["gpu"]["censored"] for r in records
            ),
            "gpu_only_held": sum(
                not r["cpu"]["censored"] and r["gpu"]["censored"] for r in records
            ),
        }
    return {
        "paired_backends_9s": agreement,
        "directional_observation_spread": spread,
        "compliant_switches": [
            list(key)
            for key, r in switches.items()
            if r["time_s"] == 60 and not r["latched_low"]
        ],
    }


def main(files, long_file=None, pose_file=None, refined=False, switch_file=None):
    archive = ROOT / "mjwarp-robust-policy"
    manifest = json.loads(
        gzip.decompress((archive / "dev.manifest.json.gz").read_bytes())
    )["cases"]
    cases = index(manifest, lambda r: r["id"])
    archive_rows = [
        json.loads(l)
        for l in gzip.decompress((archive / "dev.jsonl.gz").read_bytes()).splitlines()
    ]
    ref = {r["id"]: r for r in archive_rows if r["policy"] == "v5"}
    prefix, run = ("fine", "fine-sequence") if refined else ("seq", "sequence-ruler")
    checkpoints = (8, 16) if refined else (8, 16, 24)
    expected = {
        f"{prefix}{s}-{k}": RUNS / f"{run}-{s}" / f"policy-{k}.json"
        for s in (1, 2, 3)
        for k in checkpoints
    }
    rows = {label: [] for label in expected}
    for path in files:
        meta = json.loads(path.with_suffix(".manifest.json").read_text())
        if meta["cases"] != manifest:
            raise ValueError(f"development manifest differs: {path}")
        for label, digest in meta["controllers"].items():
            if hashlib.sha256(expected[label].read_bytes()).hexdigest() != digest:
                raise ValueError(f"wrong checkpoint: {label}")
        for r in read_rows(path):
            if r["policy"] not in meta["controllers"]:
                raise ValueError("unregistered row")
            rows[r["policy"]].append(r)
    results = {}
    for label, records in rows.items():
        stats = policy_stats(records, ref, cases)
        values = np.sort([r["time_s"] for r in records])
        stats["worst_decile_s"] = float(values[:54].mean())
        results[label] = stats
    if refined:
        previous_rows = [
            json.loads(line)
            for line in gzip.decompress(
                (OUT / "sequence/dev.jsonl.gz").read_bytes()
            ).splitlines()
        ]
        for seed in (1, 2, 3):
            parent = {
                r["id"]: r for r in previous_rows if r["policy"] == f"seq{seed}-24"
            }
            for step in checkpoints:
                label = f"fine{seed}-{step}"
                results[label]["paired_vs_parent"] = policy_stats(
                    rows[label], parent, cases
                )["paired_vs_v5"]
    dest = OUT / ("fine-sequence" if refined else "sequence")
    dest.mkdir(exist_ok=True, parents=True)
    used = {c["seed"] for c in manifest}
    total_rows = 0
    if refined:
        for n in (1, 2, 3):
            used.update(
                r["seed"]
                for r in read_rows(RUNS / f"sequence-ruler-{n}" / "train.jsonl")
            )
    for s in (1, 2, 3):
        train_path = RUNS / f"{run}-{s}" / "train.jsonl"
        train = read_rows(train_path)
        total_rows += len(train)
        ids = index([r for r in train if not r.get("replay")], lambda r: r["seed"])
        if len(ids) != checkpoints[-1] * 28 or set(ids) & used:
            raise ValueError("overlapping or incomplete training release IDs")
        used.update(ids)
        rescued = set()
        for k in range(1, checkpoints[-1] + 1):
            rs = [r for r in train if r["update"] == k]
            fresh = [r for r in rs if not r.get("replay")]
            repeat = [r for r in rs if r.get("replay")]
            if (
                len(fresh) != 28
                or len(repeat) != (min(6, len(rescued)) if refined else 0)
                or any(len(r["seconds"]) != 12 or len(r["locked"]) != 12 for r in rs)
            ):
                raise ValueError("invalid paired group size")
            if not {r["seed"] for r in repeat} <= rescued:
                raise ValueError("unexpected repeated release")
            if refined:
                rescued.update(
                    r["seed"]
                    for r in fresh
                    if r["seconds"][0] + 0.5 < r["horizon"]
                    and any(
                        t == r["horizon"] and not v
                        for t, v in zip(r["seconds"][1:], r["locked"][1:], strict=True)
                    )
                )
        if refined:
            parent = (OUT / "sequence" / f"seq{s}-24.json").read_bytes()
            for k in checkpoints:
                cfg = json.loads(expected[f"{prefix}{s}-{k}"].read_bytes())
                if cfg["parent_sha256"] != hashlib.sha256(parent).hexdigest() or cfg[
                    "decision_ticks"
                ] != [0, 3, 5, 6, 8, 10, 12, 16, 25, 38]:
                    raise ValueError(
                        "refinement used a different decision schedule or parent"
                    )
        pack(train_path, dest / f"seed{s}-train.jsonl.gz")
    for label, path in expected.items():
        (dest / f"{label}.json").write_bytes(path.read_bytes())
    joined = (
        "\n".join(
            json.dumps(r, allow_nan=False) for records in rows.values() for r in records
        )
        + "\n"
    )
    (dest / "dev.jsonl.gz").write_bytes(gzip.compress(joined.encode(), mtime=0))
    rank = lambda label: (
        -results[label]["low_latches"],
        results[label]["mean_s"],
        results[label]["worst_decile_s"],
    )
    winners = [
        max((f"{prefix}{s}-{k}" for k in checkpoints), key=rank) for s in (1, 2, 3)
    ]
    primary = max(winners, key=rank)
    hard = [g + "/" + m for g in ("slippery", "combined") for m in ("rest", "moving")]
    passed = results[primary]["full60"]["nominal/rest"] >= 52 and all(
        results[w]["low_latches"] == 0
        and min(results[w]["full60"][cell] for cell in hard) >= 44
        for w in winners
    )
    summary = {
        "physics": "MJWarp train, CPU MuJoCo dev",
        "train_episodes": total_rows * 12,
        "distinct_training_releases": 3 * checkpoints[-1] * 28,
        "rollouts_per_release": 12,
        "updates_per_seed": checkpoints[-1],
        "development_releases": 540,
        "winners": winners,
        "primary": primary,
        "open_final": passed,
        "results": results,
    }
    if refined:
        all_candidates = {}
        for r in [*previous_rows, *(r for records in rows.values() for r in records)]:
            all_candidates.setdefault(r["id"], []).append(r)
        selected = index(rows[primary], lambda r: r["id"])
        prior_primary = json.loads((OUT / "sequence/selection.json").read_bytes())[
            "primary"
        ]
        previously_selected = {
            r["id"]: r for r in previous_rows if r["policy"] == prior_primary
        }

        def retained(r):
            return r["censored"] and not r["latched_low"]

        breakdown = {}
        for moving in (False, True):
            for profile in sorted(
                {
                    c["options"].get("profile") or "synthetic"
                    for c in cases.values()
                    if c["group"] == "combined"
                }
            ):
                ids = [
                    i
                    for i, c in cases.items()
                    if c["group"] == "combined"
                    and c["moving"] == moving
                    and (c["options"].get("profile") or "synthetic") == profile
                ]
                if any(len(all_candidates[i]) != 15 for i in ids):
                    raise ValueError(
                        "expected nine original and six refined checkpoints"
                    )
                breakdown[f"{'moving' if moving else 'rest'}/{profile}"] = {
                    "releases": len(ids),
                    "v5_full60": sum(retained(ref[i]) for i in ids),
                    "previous_primary_full60": sum(
                        retained(previously_selected[i]) for i in ids
                    ),
                    "refined_primary_full60": sum(retained(selected[i]) for i in ids),
                    "no_compliant_hold_among_15": [
                        i for i in ids if not any(map(retained, all_candidates[i]))
                    ],
                }
        summary["combined_profiles"] = breakdown
        study_path = RUNS / "trigger-timing-directions.jsonl"
        timings = read_rows(study_path)
        original = [r for r in timings if r["direction"] is None]
        sweep = index(
            [r for r in timings if r["direction"] is not None],
            lambda r: (r["direction"], r["requested"]),
        )
        require_keys(sweep, {(a, t) for a in range(8) for t in (0, 3, 5, 6, 8, 10, 12)})
        if (
            len(original) != 2
            or original[0]["observations"][:6] != original[1]["observations"][:6]
        ):
            raise ValueError("timing comparison diverged before the actions differed")
        summary["timing_counterfactual"] = {
            "original_release": [
                {
                    k: r[k]
                    for k in ("decision_ticks", "pulse_tick", "time_s", "latched_low")
                }
                for r in original
            ],
            "rotated_full60": [
                list(key)
                for key, r in sweep.items()
                if r["time_s"] == 60 and not r["latched_low"]
            ],
            "rotated_trials": len(sweep),
        }
        pack(study_path, dest / "trigger-timing-directions.jsonl.gz")
    if long_file is not None or pose_file is not None:
        if long_file is None or pose_file is None:
            raise ValueError("both follow-up cohorts are required")
        selected_dev = index(rows[primary], lambda r: r["id"])
        summary["primary_followup"] = followup_cohorts(
            dest, expected[primary], selected_dev, long_file, pose_file
        )
    save_examples(dest, primary, cases, rows[primary], ref)
    if switch_file is not None:
        summary["timing_and_backends"] = audit_timing(
            dest, switch_file, primary, rows[primary], ref, cases
        )
    (dest / "selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--long", type=Path)
    p.add_argument("--pose", type=Path)
    p.add_argument("--refined", action="store_true")
    p.add_argument("--switch", type=Path)
    args = p.parse_args()
    main(args.files, args.long, args.pose, args.refined, args.switch)
