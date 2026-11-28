"""Screen the lateral catch on independent servo, contact and placement conditions."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from paired_control_sim import ROOT, episode

SERVOS = json.loads((ROOT / "center-step-replay.json").read_text())["servo"]
CONTACTS = (None, .6268, .9564)
MODELS = ("original", "fitted_on_center_step")


def run(case):
    settings, servo, resistance, x, y, grade, pitch = case
    result = episode(resistance, pitch, True, initial_mm=(x, y), roll_grade=grade,
                     roll_servo=SERVOS[servo], predictive=settings)
    return dict(settings=settings, servo=servo, resistance=resistance, roll_grade=grade, tip_grade=pitch, **result)


def rank(rows):
    return (sum(row["passed"] for row in rows), sum(row["seconds_until_stop"] == 10.4 for row in rows),
            -sum(row["tail_peak_radius_mm"] for row in rows))


if __name__ == "__main__":
    candidates = [(8., .15, .85), (8., .08, 1.1), (7., .25, .75)]
    with ProcessPoolExecutor(6) as pool:
        train = list(pool.map(run, product(candidates, MODELS, CONTACTS, [-9.], [-2.], [0.], [0.])))
        selected = max(candidates, key=lambda settings: rank([r for r in train if r["settings"] == settings]))
        varied = list(pool.map(run, product([selected], MODELS, CONTACTS, [-8., -11.], [1.], [-.15, .15], [0.])))
        oblique = list(pool.map(run, product([selected], MODELS, CONTACTS, [-7.5, -10.5], [-1.5], [.08], [-.08, .08])))
    report = dict(selected=selected, train=train, varied_roll=varied, oblique=oblique)
    (ROOT / "center-predictive-screen.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
