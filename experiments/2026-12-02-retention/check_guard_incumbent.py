"""Run the two earlier pitch-hold alternatives on exactly the independent releases used for the approach rule."""

import argparse
from pathlib import Path

from settled_roll_study import write_rows
from train_guard_approach import CROSS
from train_projected_roll import generic
from train_return_axis import hard, read


def main(out, workers):
    pol = [(k, read(CROSS / (k + "-policy.json"))) for k in ("axis", "settled-axis")]
    for seed in (593387, 925183, 364711):
        write_rows(
            out / f"incumbent-{seed}.jsonl.gz",
            generic(hard(seed, 72, 60), pol, workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
