"""Compare measured tray placements on held-out wrist-camera displacements."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_low_motion import compare, extract

from sim.retention_env import RetentionEnv
from sim.retention_surface import TRANSECTS, measured_profile

STUDY = Path(__file__).resolve().parent
SOURCES = {
    "right-low": "lateral-profile-20261127-162514-GvQG",
    "left-low": "left-low-20261127-164858-hKSc",
    "tip-low": "tip-low-repeat-20261127-154900-Se9i",
}


def hypotheses(profile):
    axis = TRANSECTS[profile][1]
    along = np.array([-0.04, 0, 0.04])
    xy = (0, along) if axis else (along, 0)
    offset_mm = 1000 * max(abs(measured_profile(profile, *xy)[1]))
    delta = min(1, 0.5 / offset_mm)
    yield "plane", None, 1.0
    for chord in (False, True):
        for label, scale in zip(
            ("weaker", "measured", "stronger"), (1 - delta, 1, 1 + delta)
        ):
            yield (
                ("chord" if chord else "smooth") + "-" + label,
                profile + ("-chord" if chord else ""),
                scale,
            )


def init():
    global ENV
    ENV = RetentionEnv()


def forecast(task):
    clip, geometry, shape, scale, mu, drag, spin = task
    try:
        row = compare(ENV, clip, shape, [mu, drag, 0.0008], spin, 3, scale)
        error = float(np.linalg.norm(row["error_mm"]))
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        row = {"clip": clip["clip"], "contact": [mu, drag, 0.0008], "spin_ratio": spin}
        error = None
    return dict(
        row,
        geometry=geometry,
        measured_profile=clip["measured_profile"],
        repeat=clip["repeat"],
        endpoint_error_mm=error,
    )


def summarize(rows):
    out = {}
    for profile in SOURCES:
        data = [r for r in rows if r["measured_profile"] == profile]
        # Average the unknown contact/spin settings equally; never choose spin from the endpoint.
        means = {}
        for geom, _, _ in hypotheses(profile):
            means[geom] = []
            for rep in (1, 2):
                cell = [
                    r["endpoint_error_mm"]
                    for r in data
                    if r["geometry"] == geom and r["repeat"] == rep
                ]
                assert len(cell) == 8
                means[geom].append(float(np.mean(cell)) if None not in cell else None)
        folds = []
        for tr in (0, 1):
            valid = [
                g for g, pair in means.items() if g != "plane" and pair[tr] is not None
            ]
            best = min(valid, key=lambda g: means[g][tr])
            folds.append(
                {
                    "train_repeat": tr + 1,
                    "test_repeat": 2 - tr,
                    "selected": best,
                    "test_error_mm": means[best][1 - tr],
                    "nominal_error_mm": means["smooth-measured"][1 - tr],
                }
            )
        out[profile] = {"mean_error_mm": means, "held_out": folds}
    return out


def extract_all():
    clips = []
    for profile, directory in SOURCES.items():
        source = STUDY.parents[1] / "outputs/ball-response" / directory
        for rep, c in enumerate(extract(source, side_review=profile == "tip-low"), 1):
            clips.append(
                dict(c, measured_profile=profile, repeat=rep, source=directory)
            )
    return clips


def main(out, workers, archived=None):
    clips = json.loads(archived.read_bytes()) if archived else extract_all()
    tasks = [
        (c, g, s, a, mu, d, spin)
        for c in clips
        for g, s, a in hypotheses(c["measured_profile"])
        for mu, d, spin in itertools.product((0.04, 0.06), (0.00030, 0.00035), (0, 1))
    ]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(pool.map(forecast, tasks, chunksize=4))
    out.mkdir(exist_ok=True, parents=True)
    (out / "clips.json").write_text(json.dumps(clips, indent=2) + "\n")
    (out / "camera.jsonl.gz").write_bytes(
        gzip.compress(
            ("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n").encode(),
            mtime=0,
        )
    )
    (out / "camera-summary.json").write_text(
        json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--clips",
        type=Path,
        help="use archived reviewed tracks instead of raw captures",
    )
    args = parser.parse_args()
    main(args.out, args.workers, args.clips)
