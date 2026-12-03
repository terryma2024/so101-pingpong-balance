"""Evaluate first-view policies after selection, including cold launches in the calibrated archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_ready_launch import archived
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_position_opening import CHECK
from train_return_axis import hard, read

from sim import eval_retention as ev


def freeze(out):
    sel = read(out / "selection.json")
    labels = [k for k in sel["selected"].values() if k not in (None, "base")]
    diag = False
    if not labels:
        diag = True
        labels = [k for k in sel["best_nonbase"].values() if k is not None]
    best = max(labels, key=lambda k: sel["scores"][k]["score"]) if labels else "base"
    keys = list(dict.fromkeys(["base", *labels]))
    bank = read(out / "candidates.json")
    for k in keys:
        save(out / f"{k}-policy.json", bank[k])
    save(
        out / "frozen.json",
        {
            "selected": sel["selected"],
            "diagnostic_only": diag,
            "tested": keys,
            "representative": best,
        },
    )
    return keys, best


def main(out, workers, replay):
    if replay:
        names = read(out / "frozen.json")["tested"]
        pol = [(k, read(out / f"{k}-policy.json")) for k in names]
        archived(out, workers, pol, "calibrated-cold.jsonl.gz")
        return
    names, best = freeze(out)
    files = [(k, out / f"{k}-policy.json") for k in names]
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(files, True)
    ) as pool:

        def evaluate(cases, keys):
            return list(
                pool.map(ev.run_one, [(c, k) for c in cases for k in keys], chunksize=3)
            )

        for seed in CHECK:
            write_rows(
                out / f"fresh-{seed}.jsonl.gz", evaluate(hard(seed, 72, 60), names)
            )
        dev = list(ev.cases("dev6", 72, 60, True))

        def critical(c):
            return c["group"] == "combined" or (
                c["group"] == "nominal" and not c["moving"]
            )

        first = evaluate([c for c in dev if critical(c)], names)
        write_rows(out / "dev-core.jsonl.gz", first)
        rest = ["base", best]
        for k in names:
            r = [x for x in first if x["policy"] == k]
            if sum(
                x["time_s"] >= 60 and x["group"] == "combined" and x["moving"]
                for x in r
            ) >= 58 and not any(x["latched_low"] for x in r):
                rest.append(k)
        rest = list(dict.fromkeys(rest))
        write_rows(
            out / "dev-rest.jsonl.gz",
            evaluate([c for c in dev if not critical(c)], rest),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.replay)
