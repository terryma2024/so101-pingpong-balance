"""Evaluate frozen wrist replanners on independent releases and pre-stop recorded handoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_ready_launch import archived
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_handoff_travel import group
from train_return_axis import hard, read
from train_visual_replan import CHECK, PRIOR, TRAIN

from sim import eval_retention as ev


def freeze(out):
    selection = read(out / "selection-2.json")["chosen"]
    bank = read(out / "policies-2.json")
    configs = {"base": read(PRIOR)}
    labels = {}
    for seed in TRAIN:
        cfg = bank[selection[str(seed)]["key"]]
        key = next((k for k, v in configs.items() if v == cfg), str(seed))
        labels[str(seed)] = key
        configs[key] = cfg
    onset = read(out / "onset-selection.json")["chosen"]
    options = read(out / "onset-policies.json")
    for seed in TRAIN:
        name = f"onset-{seed}"
        winner = onset[str(seed)]
        if winner is None:
            labels[name] = None
            continue
        cfg = options[winner]
        key = next((k for k, v in configs.items() if v == cfg), name)
        labels[name] = key
        configs[key] = cfg
    files = []
    for k, cfg in configs.items():
        path = out / f"{k}-policy.json"
        save(path, cfg)
        files.append((k, path))
    save(out / "frozen-labels.json", labels)
    return files


def main(out, workers, replay):
    if replay:
        labels = read(out / "frozen-labels.json")
        keys = dict.fromkeys(["base", *(k for k in labels.values() if k is not None)])
        configs = {k: read(out / f"{k}-policy.json") for k in keys}
        group(
            out,
            "prestop",
            985391,
            [0, 1, 2],
            "wrist-late",
            480,
            "fitted",
            configs,
            60,
            workers,
            require_pre_stop=True,
        )
        archived(out, workers, list(configs.items()), "cold-archive.jsonl.gz")
        return

    files = freeze(out)
    batches = [(f"check-{seed}", hard(seed, 72, 60)) for seed in CHECK]
    batches.append(("dev", list(ev.cases("dev6", 72, 60, True))))
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(files, True)
    ) as pool:
        for name, cases in batches:
            jobs = [(c, label) for c in cases for label, _ in files]
            rows = list(pool.map(ev.run_one, jobs, chunksize=3))
            write_rows(out / f"{name}.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=26)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.replay)
