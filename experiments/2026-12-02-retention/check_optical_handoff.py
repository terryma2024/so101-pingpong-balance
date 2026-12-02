"""Hold camera history fixed while varying the measured resting ball centre and calibrated dynamics."""

import argparse
from functools import partial
from pathlib import Path

import check_return_corridors as prev
import fit_interior_tilt as still
import recorded_takeover
from check_return_momentum import handoff_cases_from_core
from fit_rest_return import MOVING
from fit_rest_uncertainty import init, physics
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_printed_feedback import spec
from train_return_axis import read


def install(out, index, method):
    init(out)
    fit = read(out / "uncertainty-fit.json")
    core, prev.PATCH = physics(fit["params"][index])
    data = read(out / "rest-centres.json")
    for n, (c, r) in list(prev.TRACK.items()):
        xy = data[n]["centres"][method]
        prev.TRACK[n] = (dict(c, position=xy), dict(r, pos=xy))
    recorded_takeover.ENV = still.ENV
    return core


def main(out, workers, horizon):
    joint = read(MOVING / "joint-policy.json")
    guarded = read(out / "guard-policy.json")
    early = read(out / "early/guard-policy.json")
    pol = [("fixed", None), ("joint", joint), ("approach", guarded), ("early", early)]
    best = read(out / "uncertainty-fit.json")["selected"]
    seed = 491327
    cases = []
    notes = []
    # Contact coefficients are per world. All conditions use the same compiled terminal surface.
    for idx in dict.fromkeys([0, best]):
        for method in ("old-early", "wrist-late", "physical-late"):
            core = install(out, idx, method)
            _, rows, meta = handoff_cases_from_core(core, seed, [0, 3, 5])
            for c, r in zip(rows, meta, strict=True):
                # Pair exactly the same camera/motor prefix and spin source across centre estimates.
                if (
                    r["spin_source"]
                    != ("cpu", "gpu")[
                        (int(r["mode"] == "camera") + [0, 3, 5].index(r["stage"])) % 2
                    ]
                ):
                    continue
                cases.append(c)
                notes.append(dict(r, surface=idx, origin=method))
    save(
        out / "optical-handoff-inputs.json",
        {"seed": seed, "cases": spec(cases), "meta": notes},
    )
    result = []
    for i in range(0, len(cases), 12):
        # install recreates the shape. The job supplies its own grade, friction and launch state.
        result.extend(
            paired(
                cases[i : i + 12],
                pol,
                horizon,
                workers,
                initialize=partial(install, out, 0, "old-early"),
            )
        )
    write_rows(
        out / f"optical-handoff-{horizon}.jsonl.gz",
        [dict(notes[i // len(pol)], **r) for i, r in enumerate(result)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--horizon", type=int, default=60)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers, a.horizon)
