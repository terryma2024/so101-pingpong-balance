"""Check every dev6 release's first observable through the normal configuration loader."""

import argparse
from pathlib import Path

import numpy as np
from train_camera_feedback import save
from train_wrist_response import base

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback


def main(out):
    ev.init_worker([("switch", out / "moving-entry-policy.json")], True)
    actor, cfg = ev.PULSES["switch"]
    if {k: v for k, v in cfg.items() if k != "wrist_response"} != base():
        raise ValueError("fallback policy mismatch")
    active = []
    cases = list(ev.cases("dev6", 72, 60, True))
    for c in cases:
        options = dict(
            c["options"],
            contact=Contact(*c["contact"]),
            empty_wrist_directions=ev.PREPARATIONS["switch"],
        )
        obs, _ = ev.ENV.reset(seed=c["seed"], options=options)
        policy = actor(cfg)
        action = policy.step(obs)
        if policy.wrist_response.admitted:
            active.append(c["id"])
        else:
            np.testing.assert_array_equal(action, EdgePulseFeedback(base()).step(obs))
    save(
        out / "dev-entry.json",
        {
            "releases": len(cases),
            "two_stage_admitted": active,
            "fallback": len(cases) - len(active),
            "speed_mm_s": cfg["wrist_response"]["entry_speed_mm_s"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
