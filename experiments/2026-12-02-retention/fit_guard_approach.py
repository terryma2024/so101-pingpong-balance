"""Fit a single wrist-observable split to paired returns, then select on unseen simulated releases."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_guard_approach import LEADS, OFFSETS, domains, rule
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read

from sim.retention_edge_pulse import GuardApproach


def load_rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz"), "rt") as stream:
        return list(map(json.loads, stream))


def matrices(data, a):
    choices = len(OFFSETS)
    rows = [r for r in data if r["policy"].startswith(f"{a}/")]
    obs = []
    for i in range(0, len(rows), choices):
        part = rows[i : i + choices]
        if any(
            r["policy"] != f"{a}/{j}"
            or r["approach_tick"] != part[0]["approach_tick"]
            or r["approach_reading"] != part[0]["approach_reading"]
            for j, r in enumerate(part)
        ):
            raise ValueError("counterfactual branches have different prefixes")
        features = part[0]["approach_reading"]
        obs.append(
            features if features is not None else [np.nan] * len(GuardApproach.features)
        )
    times = np.asarray([r["time_s"] for r in rows]).reshape(-1, choices)
    low = np.asarray([r["latched_low"] for r in rows]).reshape(-1, choices)
    return np.array(obs), times - times[:, :1], low & ~low[:, :1]


def train(out):
    raw = []
    for name in ("terminal", "legacy"):
        data = load_rows(out, name + "-train")
        for record in sorted({r["name"] for r in data}):
            raw.append([r for r in data if r["name"] == record])
    raw += [load_rows(out, f"generic-train-{s}") for s in (337829, 691193)]
    candidates = []
    bank = read(out / "bank.json")
    for a, (lead, radius) in enumerate(bank.get("gates", [(x, 40) for x in LEADS])):
        cells = [matrices(rows, a) for rows in raw]
        values = np.vstack([o for o, _, _ in cells])
        for f, feature in enumerate(GuardApproach.features):
            valid = values[np.isfinite(values[:, f]), f]
            if not len(valid):
                continue
            for threshold in np.unique(
                np.round(np.quantile(valid, [0.15, 0.30, 0.5, 0.7, 0.85]), 2)
            ):
                mean = []
                risk = np.zeros((len(OFFSETS), len(OFFSETS)), bool)
                for obs, delta, low in cells:
                    left = obs[:, f] <= threshold
                    right = obs[:, f] > threshold
                    mean.append(
                        (delta[left].sum(0)[:, None] + delta[right].sum(0)[None, :])
                        / len(obs)
                    )
                    risk |= low[left].any(0)[:, None] | low[right].any(0)[None, :]
                gains = np.stack(mean)
                generic = gains[-2:].mean(0)
                recorded = gains[:4].mean(0)
                score = (
                    (generic + recorded) / 2
                    + 0.7 * np.minimum(generic, recorded)
                    + 0.35 * gains.min(0)
                )
                # Keep one decision per feature/threshold, plus a candidate for each tradeoff.
                for weight in (0.0, 0.55, -0.55):
                    v = np.where(risk, -np.inf, score + weight * (generic - recorded))
                    i, j = np.unravel_index(v.argmax(), v.shape)
                    if i == j == 0:
                        continue
                    candidates.append(
                        {
                            "lead": lead,
                            "radius": radius,
                            "feature": feature,
                            "split": float(threshold),
                            "choices": [int(i), int(j)],
                            "score": float(score[i, j]),
                            "cells": gains[:, i, j].tolist(),
                        }
                    )
    chosen = []
    for mode in ("score", "generic", "recorded", "worst"):

        def score(r, mode=mode):
            cells = r["cells"]
            return {
                "score": r["score"],
                "generic": np.mean(cells[-2:]),
                "recorded": np.mean(cells[:4]),
                "worst": min(cells),
            }[mode]

        seen = set()
        for r in sorted(candidates, key=score, reverse=True):
            key = (r["lead"], r["radius"], r["feature"], *r["choices"])
            if key in seen:
                continue
            seen.add(key)
            if r not in chosen:
                chosen.append(r)
            if len(seen) == 3:
                break
    save(out / "shortlist.json", chosen)
    return chosen


def select(out, workers):
    base = read(MOVING / "joint-policy.json")
    top = train(out)
    pol = [("joint", base)] + [
        (
            str(i),
            rule(
                base,
                r["lead"],
                *(OFFSETS[k] for k in r["choices"]),
                r["feature"],
                r["split"],
                r["radius"],
            ),
        )
        for i, r in enumerate(top)
    ]
    cells = []
    for name, cases, init in domains(822781, False):
        save(out / f"{name}-select-inputs.json", {"cases": spec(cases)})
        rr = paired(cases, pol, 14, workers, initialize=init)
        write_rows(out / f"{name}-select.jsonl.gz", rr)
        for n, b in itertools.product(
            sorted({c[0]["name"] for c in cases}), ("cpu", "gpu")
        ):
            cells.append(
                [(r["cpu"]["policy"], r[b]) for r in rr if r["cpu"]["name"] == n]
            )
    for s in (434573, 663041):
        rr = generic(hard(s, 72, 12), pol, workers)
        write_rows(out / f"generic-select-{s}.jsonl.gz", rr)
        cells.append([(r["policy"], r) for r in rr])
    scores = {}
    for k, _ in pol:
        delta = []
        unsafe = 0
        for cell in cells:
            pairs = zip(
                [r for v, r in cell if v == k],
                [r for v, r in cell if v == "joint"],
                strict=True,
            )
            ds = []
            for x, y in pairs:
                ds.append(x["time_s"] - y["time_s"])
                unsafe += int(
                    x.get("latched_low", False) and not y.get("latched_low", False)
                )
            delta.append(float(np.mean(ds)))
        records = np.array(delta[:8]).reshape(2, 2, 2)
        domains_mean = [*records.mean(axis=1).ravel(), *delta[-2:]]
        score = np.mean(domains_mean) + 0.80 * min(domains_mean) + 0.20 * min(delta)
        scores[k] = {"score": float(score), "gains": delta, "new_latches": unsafe}
    winner = max(
        (k for k in scores if scores[k]["new_latches"] == 0),
        key=lambda k: scores[k]["score"],
    )
    save(out / "guard-policy.json", dict(pol)[winner])
    save(out / "selection.json", {"selected": winner, "scores": scores})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    select(a.out, a.workers)
