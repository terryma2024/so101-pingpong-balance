"""Audit complete paired results, including 60 s censoring, 300 s retention and robustness gates."""

import argparse
import json
from pathlib import Path

import numpy as np


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    denom = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / denom
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, middle - spread), min(1.0, middle + spread)]


def stats(group, tau):
    t = np.array([r["time_s"] for r in group])
    survived = (t > tau) | np.array(
        [r["censored"] and r["time_s"] >= tau for r in group]
    )
    c = np.minimum(t, tau)
    k = int(survived.sum())
    return {
        "n": len(c),
        "survived": k,
        "rate": k / len(c),
        "rate_ci": wilson(k, len(c)),
        "rmst": float(c.mean()),
        "worst_decile_s": float(
            np.sort(c)[: max(1, int(np.ceil(0.1 * len(c))))].mean()
        ),
        "guarded": sum(r["guard_s"] is not None and r["guard_s"] <= tau for r in group),
        "missing": sum(
            r["stop"] in ("stale", "missing") and r["stop_s"] <= tau for r in group
        ),
        "fell": len(c) - k,
    }


def comparison(cells, reference, primary, tau, seed=0):
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(5000)
    means = []
    for paired in cells:
        a = np.minimum([r["time_s"] for r in paired[primary]], tau)
        b = np.minimum([r["time_s"] for r in paired[reference]], tau)
        delta = a - b
        means.append(delta.mean())
        bootstrap += delta[
            rng.integers(0, len(delta), (len(bootstrap), len(delta)))
        ].mean(axis=1) / len(cells)
    return {
        "estimate": float(np.mean(means)),
        "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def summarize(files, primary, replicas, per_cell):
    if per_cell < 200:
        raise ValueError("formal evaluation requires at least 200 releases per cell")
    if len(replicas) != 2 or len({primary, *replicas, "fixed", "rule"}) != 5:
        raise ValueError(
            "formal evaluation requires three independent policy labels and two baselines"
        )
    rows = {}
    horizons = {}
    expected_cases = None
    for path in files:
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        scenarios = {r["id"]: r for r in manifest["cases"]}
        if len(scenarios) != len(manifest["cases"]):
            raise ValueError("duplicate release ID in manifest")
        if len({r["seed"] for r in manifest["cases"]}) != len(scenarios):
            raise ValueError("duplicate release seed in manifest")
        if expected_cases is None:
            expected_cases = scenarios
        elif set(scenarios) != set(expected_cases):
            raise ValueError("unpaired scenario IDs")
        for cid, case in scenarios.items():
            original = json.loads(json.dumps(expected_cases[cid]))
            original["options"]["horizon"] = case["options"]["horizon"]
            if original != case:
                raise ValueError(f"different launch for {cid}")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            cid, p = r["id"], r["policy"]
            if cid not in scenarios or p not in manifest["labels"] or (cid, p) in rows:
                raise ValueError(f"unexpected/duplicate {cid}/{p}")
            if any(
                r[key] != scenarios[cid][key] for key in ("group", "moving", "family")
            ):
                raise ValueError(f"result differs from launch metadata for {cid}")
            h = scenarios[cid]["options"]["horizon"]
            if p in horizons and horizons[p] != h:
                raise ValueError("mixed observation horizons within a controller")
            if not 0 <= r["time_s"] <= h or (r["censored"] and r["time_s"] != h):
                raise ValueError("invalid duration/censor flag")
            rows[cid, p] = r
            horizons[p] = h
    cells = {}
    policies = ["fixed", "rule", primary, *replicas]
    if any(horizons.get(p, 0) < 300 for p in ("fixed", "rule", primary)) or any(
        horizons.get(p, 0) < 60 for p in replicas
    ):
        raise ValueError("incomplete formal observation horizon")
    for cid, case in sorted(expected_cases.items()):
        key = case["group"] + ("/moving" if case["moving"] else "/rest")
        cell = cells.setdefault(key, {p: [] for p in policies})
        for p in policies:
            cell[p].append(rows[cid, p])
    if len(cells) != 10 or any(len(c[primary]) != per_cell for c in cells.values()):
        raise ValueError("incomplete cell counts")
    m60 = {k: {p: stats(g, 60) for p, g in c.items()} for k, c in cells.items()}
    m300 = {
        k: {p: stats(c[p], 300) for p in ("fixed", "rule", primary)}
        for k, c in cells.items()
    }
    moving = [c for k, c in cells.items() if k.endswith("/moving")]
    diffs = {p: comparison(moving, p, primary, 60) for p in ("fixed", "rule")}
    longdiff = {
        p: comparison(list(cells.values()), p, primary, 300) for p in ("fixed", "rule")
    }
    gates = {
        "nominal_static": m60["nominal/rest"][primary]["rate"] >= 0.95,
        "moving_over_fixed": diffs["fixed"]["ci95"][0] > 0,
        "moving_vs_rule": diffs["rule"]["ci95"][0] >= -1,
    }
    for p in [primary, *replicas]:
        for group in ["slippery", "combined"]:
            for release in ["rest", "moving"]:
                k = f"{group}/{release}"
                gates[f"{p}_{k}_80pct"] = m60[k][p]["rate"] >= 0.80
    for k in ["slippery/moving", "combined/moving"]:
        gates[f"{k}_tail"] = (
            m60[k][primary]["worst_decile_s"]
            >= max(m60[k][p]["worst_decile_s"] for p in ("fixed", "rule")) - 2.0
        )
    gates["long_over_baselines"] = all(d["estimate"] >= 0 for d in longdiff.values())
    # A retrospective chooser sees outcomes in advance. This measures the coverage of
    # these five controllers on identical releases, not what a deployable policy attains.
    library = {}
    for k, cell in cells.items():
        retained = np.array(
            [
                [
                    r["time_s"] > 60 or (r["censored"] and r["time_s"] >= 60)
                    for r in cell[p]
                ]
                for p in policies
            ]
        )
        library[k] = {
            "n": per_cell,
            "any_retained_60": int(retained.any(axis=0).sum()),
            "all_retained_60": int(retained.all(axis=0).sum()),
        }
    profiles = {}
    for cid, case in expected_cases.items():
        if case["group"] != "combined" or not case["moving"]:
            continue
        name = case["options"].get("profile") or "synthetic"
        by_policy = profiles.setdefault(name, {p: [] for p in policies})
        for p in policies:
            by_policy[p].append(rows[cid, p])
    return {
        "primary": primary,
        "per_cell": per_cell,
        "paired_cases": len(expected_cases),
        "metrics60": m60,
        "metrics300": m300,
        "differences60": diffs,
        "differences300": longdiff,
        "gates": gates,
        "five_controller_coverage": library,
        "combined_moving_by_profile": {
            name: {p: stats(group, 60) for p, group in by_policy.items()}
            for name, by_policy in profiles.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--primary", required=True)
    p.add_argument("--replica", action="append", default=[])
    p.add_argument("--per-cell", type=int, default=200)
    a = p.parse_args()
    print(
        json.dumps(
            summarize(a.files, a.primary, a.replica, a.per_cell),
            indent=2,
            allow_nan=False,
        )
    )
