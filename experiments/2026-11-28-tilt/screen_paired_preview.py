"""Select wrist feedback parameters on one placement and score them on new placements and grades."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

from paired_control_sim import ROOT, episode


def evaluate(case):
    resistance, grade, roll_grade, xy, settings, active = case
    return dict(resistance_deg=resistance, tip_grade_deg=grade, roll_grade_deg=roll_grade,
                **episode(resistance, grade, active, settings, xy, roll_grade))


def score(rows):
    cost = sum(row["tail_peak_radius_mm"] + .22 * row["tail_peak_speed_mm_s"]
               + 2 * (10.4 - row["seconds_until_stop"]) for row in rows) / len(rows)
    return dict(passed=sum(row["passed"] for row in rows),
                full_length=sum(row["seconds_until_stop"] == 10.4 for row in rows),
                mean_cost=cost)


def screen(workers):
    reference = json.loads((ROOT / "contact-pose-transfer.json").read_text())
    static, drag = reference["common_encoder_reference"]["uniform"]["parameter"][:2]
    conditions = list(product((drag, static), (-.25, 0., .25), (0.,), ((-14., 7.),)))
    holdout = list(product((drag, static), (0.,), (-.25, .25), ((-12., 4.), (-16., 5.))))
    gains = list(product((.22, .45, .75), (.2, .4, .65), (4, 8)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = [(*condition, settings, True) for settings in gains for condition in conditions]
        all_rows = list(pool.map(evaluate, cases))
        training = {}
        ranking = []
        for i, settings in enumerate(gains):
            batch = all_rows[i*len(conditions):(i+1)*len(conditions)]
            training[settings] = batch
            ranking.append(dict(settings=settings, **score(batch)))
        ranking.sort(key=lambda row: (-row["passed"], -row["full_length"], row["mean_cost"]))
        selected = ranking[0]["settings"]
        validation = {}
        for name, settings, active in (("selected", selected, True), ("timed_pulse", None, True),
                                       ("passive", None, False)):
            rows = list(pool.map(evaluate, [(*condition, settings, active) for condition in holdout]))
            validation[name] = dict(**score(rows), cases=rows)
    return dict(parameter_order=["gain_counts_per_mm", "velocity_lookahead_s", "maximum_offset_counts"],
                selection="Rank by number passing the two-second settling test, then completed episodes, then lowest mean of peak tail radius + 0.22 * peak tail speed + 2 * seconds lost to early stopping. Ties use grid order.",
                training_ranking=ranking, selected_training_cases=training[selected], holdout=validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(screen(args.workers), indent=2, allow_nan=False) + "\n")
