"""Estimate changes to the measured pulse, conditional on the same ball breakaway."""
import json
from pathlib import Path

import numpy as np

from kinematic_replay import prescribed_motion
from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent


def simulate(env, grade, times, poses, sample):
    q = np.stack([follower_angles(p) for p in poses])
    clock, path, edge = prescribed_motion(env, times, q, [0., 0.], grade)
    if edge is not None and edge < sample[-1]:
        return None
    return 1000 * np.column_stack([np.interp(sample, clock, c) for c in path.T])


def screen(measured_short=False):
    reference = json.loads((ROOT / "nov30-height-forecast.json").read_text())["cases"][1]["grade_deg"]
    with np.load(ROOT / "nov30-lifted-pulse-real.npz") as z:
        t = z["host_s"] - z["action_start_host_s"]
        ft = z["frame_host_s"] - z["action_start_host_s"]
        start = z["launch_q_deg"]
        first = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
        valid = np.r_[True, np.diff(ft)>0] & np.isfinite(z["xy_mm"]).all(axis=1)
        stop = t[np.flatnonzero(z["phase"]=="restore")[-1]]
        use = valid & (ft>=0) & (ft<=stop)
        sample, actual = ft[use], z["xy_mm"][use]-first
        raw = z["present"]
    roll = {"loaded": (t, raw)}
    with np.load(ROOT / "nov30-early-return-empty.npz") as bench:
        for seq in (1, 2):
            mask = (bench["sequence"]==seq) & np.isin(bench["phase"], ["drive","restore"])
            roll[f"early_{seq}"] = (bench["t"][mask], bench["present"][mask])
    extra_angles = (0., .18, .35, .53, .72, 1.07)
    if measured_short:
        roll = {"loaded": (t, raw)}
        with np.load(ROOT / "nov30-short-boost-empty.npz") as bench:
            pitch_change = float(np.sum((start - bench["reference_deg"])[1:4]))
            for seq in (1, 2, 3):
                mask = (bench["sequence"] == seq) & np.isin(bench["phase"], ["drive", "restore"])
                roll[f"short_{seq}"] = bench["t"][mask], bench["present"][mask]
        extra_angles = (0., pitch_change)
    grid = np.linspace(0., stop+.01, 180)
    rows = []
    for resistance in (0., .6268, .9564):
        env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
        try:
            if resistance:
                ids = [env.ball_geom, *env.contact_geoms]
                env.m.geom_condim[ids] = 6
                env.m.geom_friction[ids,2] = env.ball_radius*np.tan(np.radians(resistance))
            # First encoder movement and first clear ball motion bracket the uncertain onset.
            for onset in (.30,.50):
                use_grid = grid >= onset
                tt = grid[use_grid]
                after = sample >= tt[0]
                st = sample[after]-tt[0]
                base = None
                for name,(tr,enc) in roll.items():
                    raw_path = np.interp(tt,tr,enc)
                    pose = np.tile(start, (len(tt),1))
                    pose[:,4] += (raw_path-2089)*360/4095
                    for extra in extra_angles:
                        slope = np.array(reference) + [(raw_path[0]-2089)*360/4095, extra]
                        new = simulate(env,slope,tt-tt[0],pose,st)
                        if name=="loaded" and extra==0.:
                            base = new
                        row = dict(resistance=resistance,onset_s=onset,roll=name,extra_tip_up_deg=extra)
                        if new is None or base is None:
                            rows.append(dict(row,exited_simulation=True))
                            continue
                        anchored = actual[after] + new - base
                        rows.append(dict(row,end_delta_right_tip_mm=anchored[-1].tolist(),
                                         peak_from_start_mm=float(np.linalg.norm(anchored,axis=1).max())))
        finally:
            env.close()
    return dict(assumptions="Measured trajectory plus simulated paired difference, scored through last valid "
                "guard frame, assuming identical initial sticking and onset. Extra tip-up is a hypothetical "
                "static relevel relative to recorded setup, not another application of the same servo goal. "
                "Early roll traces are previous empty-tray responses; their endpoints differ. These are "
                "counterfactuals, without a continuation or proof of settling.",cases=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured-short", action="store_true")
    args = parser.parse_args()
    print(json.dumps(screen(args.measured_short), indent=2, allow_nan=False))
