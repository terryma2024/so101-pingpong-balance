import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from center_step_replay import summary
from paired_control_sim import ROOT, episode

ref = json.loads((ROOT / "center-step-replay.json").read_text())["servo"]


def case(args):
    settings, servo, r, rg, tg = args
    row = episode(
        r, tg, True, initial_mm=(-1.96, -2.56), roll_grade=rg, roll_servo=ref[servo], center_feedback=settings
    )
    row["displaced_and_settled"] = bool(row["passed"] and 3 <= row["max_right_displacement_mm"] <= 9)
    return dict(servo=servo, resistance=r, roll_grade=rg, tip_grade=tg, **row)


if __name__ == "__main__":
    settings = list(product((0.3, 0.7), (0.4, 0.65), (3, 5), (16,), (10,), (0.0, 4.5), (2.5,)))
    ranks = []
    with ProcessPoolExecutor(6) as pool:
        for s in settings:
            rows = list(
                pool.map(
                    case,
                    product(
                        (s,), ("original", "fitted_on_center_step"), (None, 0.6268, 0.9564), (0.0,), (0.0,)
                    ),
                )
            )
            ranks.append(dict(settings=s, **summary(rows), rows=rows))
        ranks.sort(key=lambda x: (-x["displaced_and_settled"], -x["completed"], x["mean_cost"]))
        winner = ranks[0]["settings"]
        held = list(
            pool.map(
                case,
                product(
                    (winner,),
                    ("original", "fitted_on_center_step"),
                    (None, 0.6268, 0.9564),
                    (-0.15, 0.15),
                    (-0.1, 0.1),
                ),
            )
        )
    report = dict(
        ranking=[{k: v for k, v in row.items() if k != "rows"} for row in ranks],
        selected_train=ranks[0],
        holdout=dict(**summary(held), rows=held),
    )
    print(report["ranking"][:3], summary(held))
    (ROOT / "center-servo-feedback.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
