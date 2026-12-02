"""Replay recorded empty-tray encoder histories and audit the paired preparation study."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from archive_wrist_study import (
    OUT,
    ROOT,
    index,
    pack,
    policy_stats,
    read_rows,
    require_keys,
)
from preposition_pitch_fit import fit
from preposition_study import (
    FINE,
    MODES,
    PARENTS,
    RUNDIR,
    cohort,
    fresh,
    frozen_policy,
    setup,
    write,
)
from qualify_wrists import DATA, step
from summarize_retention import comparison


def recorded_start_admission():
    from historical_releases import launches

    from sim.retention_contact import Contact
    from sim.retention_pulse import PulseEnv

    rows = {}
    env = PulseEnv()
    try:
        for c in launches():
            name = c["recording"]
            if name in rows:
                continue
            opt = dict(
                c["options"],
                contact=Contact(*c["contact"]),
                empty_wrist_directions=[0, -1],
            )
            try:
                env.reset(seed=c["seed"], options=opt)
            except ValueError:
                if not env.hold_reason:
                    raise
            rows[name] = {
                "source_sha256": hashlib.sha256(
                    (DATA / (name + ".npz")).read_bytes()
                ).hexdigest(),
                "initial_counts": opt["start_counts"],
                "hold_goal": opt["hold_counts"],
                "stop": env.hold_reason,
                "goal_after_attempt": env.goal.tolist(),
                "encoder_after_attempt": env.enc.tolist(),
                "preparation_completed": env.preparation is not None,
            }
    finally:
        env.close()
    return rows


def recorded():
    paths = [
        "nov30-countergrade-empty",
        "nov30-middle-visual-empty",
        "nov30-pitch-travel-empty",
    ]
    pars = json.loads((ROOT / "wrist-refit.json").read_bytes())["parameters"]
    history = []
    for name in paths:
        path = DATA / (name + ".npz")
        with np.load(path) as z:
            if "sequence" in z:
                blocks = []
                for seq in np.unique(z["sequence"]):
                    ids = z["sequence"] == seq
                    blocks.append(
                        (
                            str(seq),
                            z["t"][ids],
                            np.stack([z["goal"][ids], z["pitch_goal"][ids]], 1),
                            np.stack([z["present"][ids], z["pitch_present"][ids]], 1),
                        )
                    )
            else:
                blocks = [
                    (k[:-8], z[k[:-8] + "_t"], z[k[:-8] + "_goal"], z[k])
                    for k in z.files
                    if k.endswith("_encoder")
                ]
            for seq, t, g, y in blocks:
                if min(np.diff(t)) <= 0:
                    raise ValueError("nonmonotonic capture")
                pred = np.zeros_like(y)
                for axis, label in enumerate(("roll", "pitch")):
                    pos = plateau = float(y[0, axis])
                    pred[0, axis] = round(pos)
                    for j in range(1, len(t)):
                        pos, plateau = step(
                            pos, plateau, g[j, axis], t[j] - t[j - 1], pars[label]
                        )
                        pred[j, axis] = round(float(pos))
                history.append(
                    {
                        "source": name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "sequence": seq,
                        "samples": len(t),
                        "commands_min": g.min(0).tolist(),
                        "commands_max": g.max(0).tolist(),
                        "encoder_min": y.min(0).tolist(),
                        "encoder_max": y.max(0).tolist(),
                        "end_goal": g[-1].tolist(),
                        "measured_end": y[-1].tolist(),
                        "predicted_end": pred[-1].tolist(),
                        "max_transient_error": np.abs(pred - y).max(0).tolist(),
                    }
                )
                if name == "nov30-middle-visual-empty":
                    low = np.flatnonzero(g[:, 1] < 2314)[0]
                    first = low + np.flatnonzero(g[low:, 1] == 2319)[0]
                    next_write = first + np.flatnonzero(g[first:, 1] != 2319)[0]
                    history[-1]["first_return_to_2319"] = {
                        "start_encoder": int(y[0, 1]),
                        "encoder": int(y[first, 1]),
                        "next_write_s": float(t[next_write] - t[first]),
                    }
    return history


def read_gz(path):
    return [
        json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()
    ]


def held(r):
    return r["censored"] and not r["latched_low"]


def ranking(stats):
    return (-stats["low_latches"], stats["mean_s"], stats["worst_decile_s"])


def evidence(run, follow, reference_run=None):
    ordinary = not json.loads((run / "recipe1.json").read_bytes()).get(
        "allow_loaded_pulse", True
    )
    reference_run = (reference_run or RUNDIR) if ordinary else run
    dest = OUT / ("preposition-ordinary" if ordinary else "preposition")
    dest.mkdir(parents=True, exist_ok=True)
    dev = index(cohort("dev"), lambda c: c["id"])
    prev = index(read_gz(FINE / "dev.jsonl.gz"), lambda r: (r["id"], r["policy"]))
    seen = {c["seed"] for c in [*dev.values(), *cohort("poses")]}
    for stage in ("sequence", "fine-sequence", "opening"):
        for f in (OUT / stage).glob("*-train.jsonl.gz"):
            seen.update(r["seed"] for r in read_gz(f))
    if ordinary:
        for n in (1, 2, 3):
            seen.update(r["seed"] for r in read_rows(reference_run / f"train{n}.jsonl"))
    labels = {}
    for n, label in enumerate(PARENTS, 1):
        cfg = json.loads((run / f"recipe{n}.json").read_bytes())
        train = read_rows(run / f"train{n}.jsonl")
        seed_root, modes = setup(n, ordinary)
        roots = {c["seed"] for c in fresh(seed_root)}
        if (
            len(roots) != 216
            or roots & seen
            or cfg["release_seed"] != seed_root
            or cfg.get("allow_loaded_pulse", True) == ordinary
            or cfg["policy"] != label
            or cfg["policy_sha256"]
            != hashlib.sha256((FINE / (label + ".json")).read_bytes()).hexdigest()
        ):
            raise ValueError("invalid training or parent checkpoint")
        seen.update(roots)
        lookup = index(train, lambda r: (r["seed"], tuple(r["mode"])))
        require_keys(lookup, {(seed, m) for seed in roots for m in modes})
        checks = []
        for m in modes:
            group = [lookup[seed, m] for seed in roots]
            rates = [
                mean(
                    held(r)
                    for r in group
                    if r["group"] == "combined" and r["moving"] == moving
                )
                for moving in (False, True)
            ]
            checks.append(
                (
                    (
                        -sum(r["latched_low"] for r in group),
                        min(rates),
                        mean(r["time_s"] for r in group),
                        m == (0, 0),
                    ),
                    m,
                )
            )
        if list(max(checks)[1]) != cfg["mode"]:
            raise ValueError("selected preparation differs from the prespecified rule")
        labels[label] = cfg
        model = frozen_policy(cfg)
        path = run / f"policy{n}.json"
        if path.exists() and json.loads(path.read_bytes()) != model:
            raise ValueError("frozen preparation checkpoint differs")
        write(dest / f"policy{n}.json", model)
        write(dest / f"recipe{n}.json", cfg)
        pack(run / f"train{n}.jsonl", dest / f"train{n}.jsonl.gz")
    devdata = read_rows(run / "dev.jsonl")
    devrows = index(
        [r for r in devdata if r["arm"] == "prepared"], lambda r: (r["id"], r["policy"])
    )
    same_guard = prev
    if ordinary:
        same_guard = index(
            [r for r in devdata if r["arm"] == "unchanged"],
            lambda r: (r["id"], r["policy"]),
        )
        require_keys(same_guard, devrows)
        if any(
            r["mode"] != [0, 0] or r["release_seed"] != dev[r["id"]]["seed"]
            for r in same_guard.values()
        ):
            raise ValueError("incorrect unprepared control")
        if any(
            r["pulse_tick"] is not None or r["low_ticks"] or r["latched_low"]
            for r in devdata
        ):
            raise ValueError("ordinary-only trial left the ordinary pitch range")
    require_keys(devrows, {(i, p) for i in dev for p in labels})
    diagnostics = index(
        read_rows(reference_run / "diagnose.jsonl"),
        lambda r: (r["id"], tuple(r["mode"])),
    )
    require_keys(
        diagnostics,
        {
            (i, m)
            for i, c in dev.items()
            for m in (MODES if c["group"] == "combined" else [(0, 0)])
        },
    )
    primary_before = json.loads((FINE / "selection.json").read_bytes())["primary"]
    for i in dev:
        orig = prev[i, primary_before]
        if any(orig[k] != diagnostics[i, (0, 0)][k] for k in orig):
            raise ValueError("no-motion reference differs from archived trajectory")
    stats = {}
    for label, cfg in labels.items():
        rs = [devrows[i, label] for i in dev]
        if any(
            r["mode"] != cfg["mode"] or r["release_seed"] != dev[r["id"]]["seed"]
            for r in rs
        ):
            raise ValueError("unmatched release or incorrect preparation")
        old = {i: prev[i, label] for i in dev}
        s = policy_stats(rs, old, dev)
        s["paired_vs_original"] = s.pop("paired_vs_v5")
        s["paired_vs_unchanged"] = (
            policy_stats(rs, {i: same_guard[i, label] for i in dev}, dev)[
                "paired_vs_v5"
            ]
            if ordinary
            else s["paired_vs_original"]
        )
        s["worst_decile_s"] = mean(sorted(r["time_s"] for r in rs)[:54])
        right = [
            i
            for i, c in dev.items()
            if c["group"] == "combined"
            and c["moving"]
            and c["options"].get("profile") == "right-low"
        ]
        s["right_low_moving"] = [
            sum(held(old[i]) for i in right),
            sum(held(devrows[i, label]) for i in right),
        ]
        motion = np.stack(
            [
                np.subtract(r["preparation"]["encoder"], r["preparation"]["initial"])
                for r in rs
            ]
        )
        s["median_encoder_change"] = np.median(motion, axis=0).tolist()
        s["range_encoder_change"] = [motion.min(0).tolist(), motion.max(0).tolist()]
        stats[label] = s
    best = max(stats, key=lambda p: ranking(stats[p]))
    hard = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    passed = stats[best]["full60"]["nominal/rest"] >= 52 and all(
        s["low_latches"] == 0 and min(s["full60"][k] for k in hard) >= 44
        for s in stats.values()
    )
    diag = {}
    for mode in MODES:
        diag[str(mode)] = {
            group: sum(
                held(diagnostics[i, mode])
                for i, c in dev.items()
                if c["group"] == "combined" and c["moving"] == moving
            )
            for group, moving in (("rest", False), ("moving", True))
        }
    summary = {
        "primary": best,
        "development_gate": passed,
        "results": stats,
        "combined_by_mode_for_previous_primary": diag,
        "training_trajectories": 3 * 216 * len(modes),
        "unchanged_reproduced": len(dev),
    }
    alternate = index(
        read_rows(reference_run / "sensitivity.jsonl"),
        lambda r: (r["id"], tuple(r["mode"])),
    )
    require_keys(
        alternate,
        {(i, m) for i, c in dev.items() if c["group"] == "combined" for m in MODES},
    )
    for (i, m), row in alternate.items():
        if row["release_seed"] != dev[i]["seed"] or row["policy"] != primary_before:
            raise ValueError(
                "different release or policy in empty-tray sensitivity study"
            )
        if m == (0, 0) and any(
            row[k] != prev[i, primary_before][k] for k in prev[i, primary_before]
        ):
            raise ValueError("empty-tray fit affected unadjusted policy")
    summary["combined_alternate_empty_fit"] = {
        str(m): {
            key: sum(
                held(alternate[i, m])
                for i, c in dev.items()
                if c["group"] == "combined" and c["moving"] == moving
            )
            for key, moving in (("rest", False), ("moving", True))
        }
        for m in MODES
    }
    write(dest / "empty-pitch-fit.json", fit())
    if not ordinary:
        drift = index(
            read_rows(run / "drift.jsonl"), lambda r: (r["id"], float(r["arm"]))
        )
        fractions = (0.0, 0.5, 0.75, 1.0)
        hard_ids = [i for i, c in dev.items() if c["group"] == "combined"]
        require_keys(drift, {(i, f) for i in hard_ids for f in fractions})
        for (i, f), r in drift.items():
            if (
                r["release_seed"] != dev[i]["seed"]
                or r["policy"] != primary_before
                or r["mode"] != [0, -1]
            ):
                raise ValueError("invalid drift counterfactual")
            if f in (0, 1):
                original = diagnostics[i, (0, -1) if f else (0, 0)]
                if any(
                    r[k] != original[k]
                    for k in ("time_s", "latched_low", "pulse_tick", "end_mm")
                ):
                    raise ValueError(
                        "drift endpoints do not reproduce the existing trajectories"
                    )
        summary["fraction_of_pitch_retained"] = {
            str(f): {
                key: sum(
                    held(drift[i, f]) for i in hard_ids if dev[i]["moving"] == moving
                )
                for key, moving in (("rest", False), ("moving", True))
            }
            for f in fractions
        }
        pack(run / "drift.jsonl", dest / "drift.jsonl.gz")
    if follow:
        if not ordinary:
            cs = index(cohort("fresh_dev"), lambda c: c["id"])
            if len(cs) != 540 or {c["seed"] for c in cs.values()} & seen:
                raise ValueError(
                    "fresh confirmation reused training or development releases"
                )
            paired = index(
                read_rows(run / "fresh_dev.jsonl"), lambda r: (r["id"], r["arm"])
            )
            require_keys(
                paired, {(i, a) for i in cs for a in ("prepared", "unchanged")}
            )
            for (i, a), r in paired.items():
                if (
                    r["policy"] != primary_before
                    or r["release_seed"] != cs[i]["seed"]
                    or r["mode"] != ([0, -1] if a == "prepared" else [0, 0])
                ):
                    raise ValueError("incorrect confirmation cohort or recipe")
            old = {i: paired[i, "unchanged"] for i in cs}
            confirm = policy_stats([paired[i, "prepared"] for i in cs], old, cs)
            confirm["paired_vs_unchanged"] = confirm.pop("paired_vs_v5")
            confirm["unchanged_full60"] = policy_stats(list(old.values()), old, cs)[
                "full60"
            ]
            confirm["unchanged_mean_s"] = mean(r["time_s"] for r in old.values())
            confirm["unchanged_low_latches"] = sum(
                r["latched_low"] for r in old.values()
            )
            summary["fresh_confirmation"] = confirm
            pack(run / "fresh_dev.jsonl", dest / "fresh_dev.jsonl.gz")
        for name, horizon in (("poses", 60), ("long", 300)):
            cs = index(cohort(name), lambda c: c["id"])
            rows = index(
                read_rows(run / (name + ".jsonl")),
                lambda r: (r["id"], r["policy"], r["arm"]),
            )
            checked = sorted({k[1] for k in rows})
            require_keys(
                rows,
                {
                    (i, p, a)
                    for i in cs
                    for p in checked
                    for a in ("prepared", "unchanged")
                },
            )
            if best not in checked:
                raise ValueError("missing primary")
            result = {}
            for p in checked:
                arms = {}
                for a in ("prepared", "unchanged"):
                    rs = [rows[i, p, a] for i in cs]
                    for r in rs:
                        if (
                            r["mode"]
                            != (labels[p]["mode"] if a == "prepared" else [0, 0])
                            or r["release_seed"] != cs[r["id"]]["seed"]
                        ):
                            raise ValueError("follow-up recipe or release differs")
                        if name == "long":
                            reference = (
                                devrows[r["id"], p]
                                if a == "prepared"
                                else same_guard[r["id"], p]
                            )
                            if min(60, r["time_s"]) != reference["time_s"]:
                                raise ValueError("60-second prefix differs")
                    counts = {
                        "mean_s": mean(r["time_s"] for r in rs),
                        "held": sum(held(r) for r in rs),
                        "low_latches": sum(r["latched_low"] for r in rs),
                    }
                    if name == "poses":
                        base = {c["base_id"] for c in cs.values()}
                        counts["held_all_five"] = sum(
                            all(held(rows[f"{i}-p{j}", p, a]) for j in range(5))
                            for i in base
                        )
                    arms[a] = counts
                if name == "long":
                    groups = {}
                    for i, c in cs.items():
                        group = groups.setdefault(
                            (c["group"], c["moving"]), {"prepared": [], "unchanged": []}
                        )
                        for a in group:
                            group[a].append(rows[i, p, a])
                    arms["paired_difference"] = comparison(
                        groups.values(), "unchanged", "prepared", horizon
                    )
                result[p] = arms
            summary[name] = result
            pack(run / (name + ".jsonl"), dest / (name + ".jsonl.gz"))
    for name in ("dev",) if ordinary else ("dev", "diagnose", "sensitivity"):
        pack(run / (name + ".jsonl"), dest / (name + ".jsonl.gz"))
    write(dest / "measured-empty-replay.json", recorded())
    if not ordinary:
        write(dest / "historical-start-admission.json", recorded_start_admission())
    write(dest / "selection.json", summary)
    print(best, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNDIR)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="first-stage run for the ordinary-only comparison",
    )
    a = parser.parse_args()
    evidence(a.out, a.follow, a.reference_run)
