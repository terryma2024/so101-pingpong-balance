"""Evaluate frozen empty preparation on untouched release seeds and four measured launches."""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import (
    EDGE,
    SEEDS,
    action,
    archive,
    init,
    make_case,
    measured_models,
    reference,
    run,
)

from sim import eval_retention as ev


def selection(out):
    levels = {
        s: json.loads((out / f"level-{s}.json").read_bytes())["empty_level_policy"]
        for s in SEEDS
    }
    votes = Counter(tuple(v) for v in levels.values())
    primary = max(SEEDS, key=lambda s: votes[tuple(levels[s])])
    return primary, levels


def evaluate(task):
    case, opt, actor, tag = task
    row = run((case, opt, actor))
    return dict(
        row,
        condition=tag,
        source=case.get("source"),
        spin=case["options"]["spin_ratio"],
        delay=case["options"].get("pitch_delay_ticks", 0),
    )


def main(out, workers):
    init()
    primary, levels = selection(out)
    unique = {tuple(v): s for s, v in reversed(levels.items())}
    controllers = [
        ("edge", EDGE),
        *((str(s), out / f"level-{s}.json") for s in unique.values()),
    ]
    save(
        out / "selection.json",
        {
            "method": "most training seeds selecting identical vector; first seed breaks ties",
            "primary": primary,
            "equivalent": [s for s in SEEDS if levels[s] == levels[primary]],
        },
    )
    historical = archive()
    models = measured_models()
    jobs = []
    for name, m, spin, delay in itertools.product(historical, models, (0, 1), range(3)):
        seed = 550300 + 6 * m + 3 * spin + delay
        case = make_case(name, historical[name], models[m], m, seed, spin, delay, 60)
        direct = {"empty_wrist_directions": [0, 0]}
        for opt, actor, tag in [
            (direct, "fixed", "original-fixed"),
            (direct, "edge", "original-active"),
            (reference(case), "edge", "previous-active"),
            (action(case, levels[primary]), "fixed", "prepared-fixed"),
            *[({}, str(s), f"prepared-{s}") for s in unique.values()],
        ]:
            jobs.append((case, opt, actor, tag))
    dev = list(ev.cases("dev6", 72, 60, True))
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(controllers, True)
    ) as pool:
        write_rows(
            out / "historical.jsonl.gz", list(pool.map(evaluate, jobs, chunksize=2))
        )
        generic = [
            (c, {}, str(s), f"prepared-{s}")
            for c in dev
            for s in unique.values()
            if s == primary or (c["moving"] and c["group"] == "combined")
        ]
        write_rows(out / "dev.jsonl.gz", list(pool.map(evaluate, generic, chunksize=2)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
