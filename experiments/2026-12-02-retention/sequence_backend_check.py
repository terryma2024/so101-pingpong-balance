"""Compare a frozen actor and v5 at the final training horizon on paired hard releases."""

import argparse
import gzip
import hashlib
import json
from copy import copy
from pathlib import Path

from archive_wrist_study import ROOT, index

from sim.eval_retention import init_worker, run_one
from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import LaunchPulseController, PulseEnv
from sim.retention_sequence import PreparedSequencePolicy, SequencePolicy
from sim.train_retention_pulse import finish_batch, outcome


def compare(policy, out):
    paths = {"v5": ROOT / "launch-pulse-policy/s1-12.json", "sequence": policy}
    configs = {k: json.loads(p.read_bytes()) for k, p in paths.items()}
    actor_config = configs["sequence"]
    actor_class = {
        "sequence-pulse-v1": SequencePolicy,
        "prepared-wrist-sequence-v1": PreparedSequencePolicy,
    }[actor_config["kind"]]
    preparation = {}
    if "empty_wrist_directions" in actor_config:
        preparation["empty_wrist_directions"] = actor_config["empty_wrist_directions"]
    manifest = ROOT / "mjwarp-robust-policy/dev.manifest.json.gz"
    cases = [
        dict(c, options=dict(c["options"], horizon=9.0, **preparation))
        for c in json.loads(gzip.decompress(manifest.read_bytes()))["cases"]
        if c["group"] == "combined"
    ]
    init_worker(list(paths.items()), single_pulse=True)
    env = PulseEnv()
    rows = []
    try:
        # Releases sharing a height-field collider can carry distinct measured surfaces.
        for offset in range(0, len(cases), 12):
            chunk = cases[offset : offset + 12]
            groups = {}
            for case in chunk:
                env.reset(
                    seed=case["seed"],
                    options=dict(case["options"], contact=Contact(*case["contact"])),
                )
                src = copy(env)
                src.m, src.d = copy(env.m), copy(env.d)
                groups.setdefault(frozenset(src.support_ids), []).append((case, src))
            for group in groups.values():
                sources = [s for _, s in group]
                batch = WarpRelease(sources[0], 2, sources[1:])
                controllers = []
                for _ in sources:
                    controllers.extend(
                        [
                            LaunchPulseController(configs["v5"]["gains"]),
                            actor_class(actor_config),
                        ]
                    )
                finish_batch(batch, controllers)
                for i, (case, _) in enumerate(group):
                    for j, label in enumerate(paths):
                        cpu = run_one((case, label))
                        gpu = outcome(batch.worlds[2 * i + j])
                        fields = (
                            "time_s",
                            "censored",
                            "stop",
                            "pulse_tick",
                            "latched_low",
                        )
                        rows.append(
                            {
                                "id": case["id"],
                                "profile": case["options"].get("profile"),
                                "moving": case["moving"],
                                "policy": label,
                                "cpu": {k: cpu[k] for k in fields},
                                "gpu": {k: gpu[k] for k in fields},
                            }
                        )
    finally:
        env.close()
    paired = index(rows, lambda r: (r["id"], r["policy"]))
    if set(paired) != {(c["id"], k) for c in cases for k in paths} or len(cases) != 108:
        raise ValueError("incomplete paired cohort")
    result = {
        "horizon_s": 9,
        **preparation,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "policy_sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()
        },
        "rows": rows,
    }
    out.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.policy, args.out)
