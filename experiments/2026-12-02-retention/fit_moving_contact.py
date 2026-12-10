"""Constrain rolling resistance with quiet releases, fall times, and moving wrist clips."""

import gzip
import json

from check_gpu_rolling_models import PRIOR, recordings, replay, summarize
from check_gpu_wrist_tracks import replay as replay_wrist
from check_moving_wrist_replay import moving_windows
from check_slow_ball_recovery import FOLDER
from current_motion_fit import recordings as wrist_tapes


def main():
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        originals = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    proposals = {}
    for model in (151, 1317, 1318):
        for drag, transition in ((1, 1), (0.5, 1), (1.5, 1), (1, 0.5), (1, 2)):
            params = originals[model].copy()
            params[1] *= drag
            params[3] *= transition
            proposals[f"{model}/{drag}/{transition}"] = params
    historical = []
    for name, record, duration, spins in recordings():
        historical.extend(replay(name, record, duration, spins, proposals))
    history = summarize(historical, proposals)
    eligible = {r["model"]: proposals[r["model"]] for r in history if r["compatible"]}
    rows = []
    for name, launch in wrist_tapes().items():
        for onset, phase, clip in moving_windows(name, launch):
            for spin in (0, 0.5, 1):
                for r in replay_wrist(
                    dict(clip, spin_ratio=spin), eligible, before=0, after=1
                ):
                    rows.append(dict(r, tape=name, t=onset, phase=phase, spin=spin))
    result = {"models": eligible, "historical": history, "rows": rows}
    (FOLDER / "moving-contact-fit.json.gz").write_bytes(
        gzip.compress(json.dumps(result).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
