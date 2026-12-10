"""Test releasing wrist feedback when the camera sees an inward return to center."""

import argparse
import gzip
import json

import numpy as np
from check_gpu_rolling_models import MOTION, PRIOR, STUDY
from check_recorded_push_feedback import evaluate, quiet_prefix_poses
from historical_releases import launches

from sim.retention_rolling_window import MotionGainController, RollingController


class CaptureController(RollingController):
    def __init__(self, config):
        super().__init__(config)
        self.radius = config["capture_radius_mm"]
        self.outside = False
        self.holding = False

    def step(self, obs):
        action = super().step(obs)
        if obs[8] > 0.15:
            return action
        xy = obs[:2] * 40
        radius = np.linalg.norm(xy)
        if radius >= 12:
            self.outside = True
            self.holding = False
        elif self.outside and radius <= self.radius and xy @ obs[2:4] < 0:
            self.holding = True
        if self.holding:
            return (0, 0)
        return action


class PreviewController(RollingController):
    """Respond earlier by feeding a bounded camera extrapolation to the controller."""

    def __init__(self, config):
        super().__init__(config)
        self.preview_s = config["preview_s"]

    def step(self, obs):
        if self.tick >= 24 and obs[8] <= 0.15:
            pos, vel = obs[:2] * 40, obs[2:4] * 80
            if pos @ vel > 0 and np.linalg.norm(vel) > 5:
                obs = obs.copy()
                obs[:2] += np.clip(vel * self.preview_s, -12, 12) / 40
        return super().step(obs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gain-study", choices=("fit", "transfer"))
    parser.add_argument("--gain", nargs=2, type=float, metavar=("ROLL", "PITCH"))
    group.add_argument("--preview", choices=("fit", "transfer"))
    args = parser.parse_args()
    if bool(args.gain) != (args.gain_study == "transfer"):
        parser.error(
            "--gain ROLL PITCH is required specifically for --gain-study transfer"
        )
    folder = STUDY / "evaluation/center-recovery/rolling-window"
    config = json.loads((folder / "fine-preparation-candidate.json").read_text())
    records = json.loads((PRIOR / "refined/recordings.json").read_text())
    vectors = {name: records[name]["v"] for name in MOTION}
    poses = {
        r["recording"]: r["options"]
        for r in launches()
        if r["within_controller_window"] and not r["moving"]
    }
    poses.update(quiet_prefix_poses())
    with gzip.open(PRIOR / "refined/sweep.json.gz") as stream:
        models = {r["id"]: r["physics"] for r in json.load(stream)["candidates"]}
    rows = []
    splits = ((1317, 773), (1318, 1553))
    if "transfer" in (args.preview, args.gain_study):
        splits = ((1318, 773), (1317, 1553))
    if args.gain_study:
        name, cls, param = "push-gain-" + args.gain_study, MotionGainController, "gain"
        values = (
            [(1, 0.5), (0.5, 1), (1, 0)] if args.gain_study == "fit" else [args.gain]
        )
    elif args.preview:
        name, cls, param, values = (
            "camera-preview-" + args.preview,
            PreviewController,
            "preview_s",
            (-0.25, 0.25),
        )
    else:
        name, cls, param, values = (
            "camera-capture",
            CaptureController,
            "capture_radius_mm",
            (6, 9),
        )
    for model, seed in splits:
        for value in values:
            for row in evaluate(
                model,
                models[model],
                poses,
                vectors,
                dict(config, **{param: value}),
                15,
                seed,
                controller=cls,
            ):
                rows.append(dict(row, **{param: value}))
    (folder / (name + ".json.gz")).write_bytes(
        gzip.compress(json.dumps(rows).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
