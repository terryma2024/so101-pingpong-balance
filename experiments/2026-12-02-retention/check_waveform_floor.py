"""At the same pitch preparation and waveform decision, compare the measured waveform with an ordinary floor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_pitch_waypoint import initialize, metrics, run
from train_return_axis import hard, read

from sim import eval_retention as ev
from sim.retention_pulse import PulseEnv


class OrdinaryFloor(PulseEnv):
    def _pulse_action(self, action, start_pulse):
        action = super()._pulse_action(action, start_pulse)
        action[1] = max(action[1], np.clip(2314 - int(self.goal[1]), -2, 0) / 2)
        return action


def init():
    initialize()
    ev.ENV.close()
    ev.ENV = OrdinaryFloor()


def main(out, workers):
    recipes = read(out / "recipes.json")
    choice = read(out / "training.json")["challenger"]
    names = ["original", choice] if choice else ["original"]
    # Fixed wrists need the same empty preparation as their active counterparts.
    options = {n: {"empty_wrist_directions": [0, -1], **recipes[n]} for n in names}
    result = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for seed in (169859, 970997, 441281):
            tasks = [
                (c, n, options[n], k)
                for c in hard(seed, 72, 60)
                for n in names
                for k in ("original", "fixed")
            ]
            rows = list(pool.map(run, tasks, chunksize=3))
            write_rows(out / f"floor-{seed}.jsonl.gz", rows)
            result[seed] = {
                n: {
                    k: metrics(
                        [r for r in rows if r["recipe"] == n and r["policy"] == k]
                    )
                    for k in ("original", "fixed")
                }
                for n in names
            }
    save(out / "floor.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
