"""Replay a two-frame motion confirmation using only the eyes and timestamps available live."""

import json

import numpy as np

from launch_motion_score import support_rows
from launch_inertia_transfer import GROUPS, HOLDOUT, ROOT, balanced_accuracy, fit_threshold, weights


def motion_score(name, cutoff):
    with np.load(ROOT / f"{name}.npz") as z:
        start = z["action_start_host_s"] if "action_start_host_s" in z else z["pulse_start_host_s"]
        t = z["host_s"] - start
        frame = z["frame_host_s"] - start
        pos = z["xy_mm"]
    rows, support, _, _ = support_rows(t, frame, pos, cutoff)
    if not len(rows):
        raise ValueError(f"Too few live frames from {name}")
    return t[rows], support


def compare(inertia):
    deadlines = (.35, .50, .65, .80)
    names = list(GROUPS)
    actual = np.array([inertia["trials"][n][1]["peak_mm"] >= 3. for n in names])
    label = {n: inertia["trials"][n][1] for n in (*names, *HOLDOUT)}
    rows = {n: ({d: float(motion_score(n, d)[1].max()) for d in deadlines}, label[n])
            for n in (*names, *HOLDOUT)}
    report = {}
    for d in deadlines:
        outcomes = {}
        for group in set(GROUPS.values()):
            train = [n for n in names if GROUPS[n] != group]
            threshold = fit_threshold(rows, train, d)
            outcomes.update((n, rows[n][0][d] >= threshold) for n in names if GROUPS[n] == group)
        pred = np.array([outcomes[n] for n in names])
        report[d] = dict(accuracy=balanced_accuracy(actual, pred, weights(names)),
                         correct=int(sum(pred == actual)), threshold_mm=fit_threshold(rows, names, d))
    # Break ties in training accuracy in favor of the earlier causal deadline.
    chosen = max(report, key=lambda d: report[d]["accuracy"])
    threshold = report[chosen]["threshold_mm"]
    held = {}
    for n in HOLDOUT:
        t, scores = motion_score(n, 1.0)
        hits = np.flatnonzero(scores >= threshold)
        held[n] = dict(observed_peak_mm=label[n]["peak_mm"], confirmed_at_deadline=rows[n][0][chosen]>=threshold,
                       first_support_host_s=float(t[hits[0]]) if len(hits) else None,
                       two_frame_support_at_deadlines_mm=rows[n][0])
    return dict(fit_groups=GROUPS, target="predict 3 mm of travel within 1 s of activation",
                deadlines_s=report, selected_deadline_s=chosen, threshold_mm=threshold, held_out=held,
                interpretation="Clock is the actual control-loop read time. Delayed cameras and repeated motor samples never backdate a confirmation. Two-frame displacement confirms incipient motion; this is not a pre-motion forecast.")


if __name__ == "__main__":
    print(json.dumps(compare(json.loads((ROOT/"launch-inertia-transfer.json").read_text())),
                     indent=2, allow_nan=False))
