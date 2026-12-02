"""Replay frozen actuator fits on archived independent goal/readback sequences, without hardware."""
import json
from pathlib import Path
import sys

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "2026-11-28-tilt"
sys.path.insert(0, str(DATA))
from servo_brake_transfer import step


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def traces():
    with np.load(DATA / "nov30-countergrade-empty.npz") as z:
        for sequence in np.unique(z["sequence"]):
            take = z["sequence"] == sequence
            for axis, prefix in (("roll", ""), ("pitch", "pitch_")):
                yield f"countergrade-empty/{sequence}", axis, z["t"][take], z[prefix + "goal"][take], z[prefix + "present"][take]
    with np.load(DATA / "nov30-short-roll-empty.npz") as z:
        for k in z.files:
            if k.endswith("_t"):
                name = k[:-2]
                yield "short-roll-empty/" + name, "roll", z[k], z[name + "_goal"], z[name + "_present"]
    with np.load(DATA / "nov30-counter-dwell-hil.npz") as z:
        for key in ("hold", "hold-repeat"):
            for i, axis in enumerate(("roll", "pitch")):
                yield "counter-dwell-hil/" + key, axis, z[key + "_t"], z[key + "_goal"][:, i], z[key + "_encoder"][:, i]
    with np.load(DATA / "nov30-paired-hold-real.npz") as z:
        t = z["host_s"] - z["action_start_host_s"]
        take = (t >= 0) & (z["phase"] != "observe")
        for axis, prefix in (("roll", ""), ("pitch", "pitch_")):
            yield "paired-hold-real", axis, t[take], z[prefix + "goal"][take], z[prefix + "present"][take]


def events(t, counts):
    """First count away from launch, then first count back from a running extreme."""
    moved = np.flatnonzero(counts != counts[0])
    if not len(moved):
        return []
    first = moved[0]
    sign = int(np.sign(counts[first] - counts[0]))
    signed = sign * counts[first:]
    reverse = np.flatnonzero(signed < np.maximum.accumulate(signed))
    out = [(sign, float(t[first]))]
    if len(reverse):
        out.append((-sign, float(t[first + reverse[0]])))
    return out


def evaluate(parameters):
    rows = []
    for source, axis, t, goals, observed in traces():
        t = t - t[0]
        pos = plateau = float(observed[0])
        prediction = [int(pos)]
        # Goal_Position at this read was in effect during the preceding interval.
        for j in range(1, len(t)):
            pos, plateau = step(pos, plateau, goals[j], t[j] - t[j-1], parameters[axis])
            prediction.append(int(np.rint(pos)))
        actual = events(t, observed)
        predicted = events(t, np.array(prediction))
        tail_err = abs(int(observed[-1]) - prediction[-1])
        extremum_err = max(abs(min(prediction) - int(min(observed))), abs(max(prediction) - int(max(observed))))
        scored = []
        for j, (sign, stamp) in enumerate(actual):
            delay = None
            if j < len(predicted) and predicted[j][0] == sign:
                delay = predicted[j][1] - stamp
            scored.append(dict(sign=sign, measured_s=stamp, timing_error_s=delay,
                               passed=delay is not None and abs(delay) <= .10 and max(tail_err, extremum_err) <= 2))
        rows.append(dict(source=source, axis=axis, predicted_events=predicted, events=scored,
                         false_events=max(0, len(predicted)-len(actual)), final_error=tail_err,
                         extrema_error=extremum_err))
    return rows


if __name__ == "__main__":
    params = dict(roll=read("nov30-rebound-screen")["empty_fit_parameters"],
                  pitch=read("servo-brake-transfer")["pitch"]["parameter"])
    rows = evaluate(params)
    groups = {}
    for axis in params:
        for sign in (-1, 1):
            group = [e["passed"] for r in rows if r["axis"] == axis for e in r["events"] if e["sign"] == sign]
            groups[f"{axis}/{sign:+d}"] = [sum(group), len(group)]
    print(json.dumps(dict(parameters=params, passed_total_by_direction=groups, traces=rows), indent=2))
