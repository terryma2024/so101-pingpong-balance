"""Compare matched counterfactual wrist controls on the multi-rate calibrated model at coarse and fine clocks."""

import argparse
from functools import partial
from pathlib import Path

import fit_interior_tilt as still
from check_optical_handoff import install
from check_return_momentum import handoff_cases_from_core
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_printed_feedback import spec
from train_return_axis import read


def initialize(out, model, tau, method, hz):
    core = install(out, model, method)
    e = still.ENV
    e.m.geom_solref[e.ids, 0] = tau
    e.m.opt.timestep = 1 / hz
    e.n_substeps = hz // 30
    return core


def main(out, workers):
    model, tau = read(out / "compliance-fit.json")["selected"]
    policies = [
        ("fixed", None),
        ("joint", read(MOVING / "joint-policy.json")),
        ("early", read(out / "early/guard-policy.json")),
    ]
    seed = 653713
    all_inputs = []
    result = []
    for hz in (480, 1920):
        for method in ("old-early", "wrist-late"):
            start = partial(initialize, out, model, tau, method, hz)
            core = start()
            _, cases, meta = handoff_cases_from_core(core, seed, [0, 5])
            subset, notes = [], []
            for c, r in zip(cases, meta, strict=True):
                if (
                    r["spin_source"]
                    != ("cpu", "gpu")[
                        (int(r["mode"] == "camera") + int(r["stage"] == 5)) % 2
                    ]
                ):
                    continue
                subset.append(c)
                notes.append(dict(r, hz=hz, method=method))
            all_inputs.append(
                {
                    "seed": seed,
                    "model": model,
                    "tau_s": tau,
                    "cases": spec(subset),
                    "meta": notes,
                }
            )
            rs = paired(subset, policies, 60, workers, initialize=start)
            result.extend(
                dict(notes[i // len(policies)], **r) for i, r in enumerate(rs)
            )
    save(out / "multirate-handoff-inputs.json", all_inputs)
    write_rows(out / "multirate-handoff-60.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
