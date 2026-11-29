"""Score the predeclared center placement and shadow trigger from recorded motor-loop samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from launch_motion_score import support_rows

# Fixed for the prospective repeat. Sources: matched-launch-side.json (moving release)
# and launch-visual-confirmation.json (threshold selected on the earlier trajectories).
TARGET_MM = np.array([-2.313156968942792, 1.999823587042556])
TOLERANCE_MM = 2.
THRESHOLD_MM = 0.9847573980310755


def in_target(xy):
    return bool(np.linalg.norm(xy - TARGET_MM) <= TOLERANCE_MM and np.linalg.norm(xy) <= 6.)


def assess(data, start):
    # Exclude all rows from the read-only observation following termination.
    use = data["phase"] != "observe"
    t = data["host_s"][use] - start
    frame = data["frame_host_s"][use] - start
    xy = data["xy_mm"][use]

    rows, support, valid, baseline = support_rows(t, frame, xy, np.inf)
    result = dict(target_mm=TARGET_MM.tolist(), tolerance_mm=TOLERANCE_MM, threshold_mm=THRESHOLD_MM,
                  baseline_xy_mm=None, placement_error_mm=None, placement_matched=False,
                  shadow_evaluable=bool(valid.any()), shadow_motion_s=None, shadow_tip_s=None)
    if not baseline.any():
        return result
    base = np.median(xy[baseline], axis=0)
    result.update(baseline_xy_mm=base.tolist(), placement_error_mm=float(np.linalg.norm(base - TARGET_MM)),
                  placement_matched=in_target(base))
    hit = valid & (support >= THRESHOLD_MM)
    upper = np.max(xy[baseline, 1])
    tip = hit & (xy[rows, 1] > upper)
    if hit.any():
        result["shadow_motion_s"] = float(t[rows[hit][0]])
    if tip.any():
        result["shadow_tip_s"] = float(t[rows[tip][0]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="实机采集目录，或已归档的试验 NPZ")
    path = parser.parse_args().trial
    if path.is_dir():
        marker = path / "activation-host-s"
        if not marker.is_file():
            parser.exit(message="本轮没有启动闭环，无法计算动作阶段的信号。\n")
        start = float(marker.read_text())
        path = path / "motor.npz"
    else:
        start = None
    with np.load(path) as data:
        print(json.dumps(assess(data, float(data["action_start_host_s"]) if start is None else start),
                         indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
