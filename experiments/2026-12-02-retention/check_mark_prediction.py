"""Score simulated rotation against later wrist frames and an independently segmented ink mask."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from measure_printed_spin import CENTER, RADIUS, normal, pairs, sphere_center
from rolling_video import LIFTED, RAW, fixed_dark_mask, mark_mask, source
from scipy.spatial.transform import Rotation


def projection(vec, row, cal):
    xyz = sphere_center(row, cal["f"]) + RADIUS * vec
    return CENTER + cal["f"] * xyz[:, :2] / xyz[:, 2:]


def turn(data, t1, t2, omega, cal):
    steps = max(1, int(np.ceil((t2 - t1) * 120)))
    vec = data
    for j in range(steps):
        tau = t1 + (j + 0.5) * (t2 - t1) / steps
        if np.ndim(omega) == 1:
            w = omega
        else:
            w = np.array(
                [
                    np.interp(tau, np.arange(len(omega)) / 30, col)
                    for col in np.array(omega).T
                ]
            )
        vec = Rotation.from_rotvec(
            np.array(cal["rotation"]) @ w * ((t2 - t1) / steps)
        ).apply(vec)
    return vec


def glyph(frame, row, hardware):
    c = np.array(row["center_px"])
    rad = row["radius_px"]
    ink = mark_mask(frame, c, rad, hardware)
    yy = np.arange(ink.shape[0])
    ink[(yy > c[1] + 0.44 * rad) | (yy < c[1] - 0.78 * rad), :] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, l, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n < 2:
        return np.empty((0, 2))
    i = 1 + np.argmax(stats[1:, 4])
    return np.array(np.nonzero(l == i))[::-1].T


def main(out):
    obs = json.loads((out / "observations.json").read_bytes())[LIFTED]
    print_fit = json.loads((out / "measured-spin.json").read_bytes())[LIFTED]
    cal = print_fit["camera"]
    rows = obs["frames"]
    lookup = {r["i"]: r for r in rows}
    data = pairs(rows, LIFTED, 0.0, 0.55, cal, 1.0)
    group = {}
    for i, dt, vec, _, _, pixel in data:
        group.setdefault(i, ([], []))
        group[i][0].append(vec)
        group[i][1].append(pixel)
    frames = [r for r in rows if 0 <= r["t"] <= 0.45]
    cap = cv2.VideoCapture(str(RAW / obs["source"] / "wrist.mp4"))
    _, video_time, _, _ = source(LIFTED)
    hardware = fixed_dark_mask(
        RAW / obs["source"] / "wrist.mp4", np.flatnonzero(video_time > 3.15)
    )
    masks = []
    images = []
    for r in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["i"])
        ok, img = cap.read()
        if not ok:
            raise ValueError("missing print frame")
        images.append(img)
        masks.append(glyph(img, r, hardware))
    cap.release()
    start = frames[0]
    src = [normal(p, start, cal["f"], 1.0) for p in masks[0]]
    src = np.stack([n for n in src if n is not None])
    launch = json.loads((out / "launch.json").read_bytes())
    v = launch["velocity"]["archive-3"]
    plans = {
        "stationary": np.zeros(3),
        "constant-measured": launch["omega"]["print"],
        "constant-rolling": [-v[1] / 20, v[0] / 20, 0],
    }
    with gzip.open(out / "fixed.jsonl.gz") as f:
        fixed = list(map(json.loads, f))
    for r in fixed:
        if r["spin"] in ("zero", "rolling", "print") and r["velocity"] in (
            "archive-3",
            "radius-3",
        ):
            for b in ("cpu", "gpu"):
                plans["|".join([r["model"], r["velocity"], r["spin"], b])] = r[b][
                    "omega"
                ]
    for filename in (
        "relief-spin.jsonl.gz",
        "breakaway-spin.jsonl.gz",
        "refine-spin.jsonl.gz",
        "closest-spin.jsonl.gz",
    ):
        if (out / filename).exists():
            with gzip.open(out / filename) as f:
                for row in map(json.loads, f):
                    for backend in ("cpu", "gpu"):
                        plans[f"fitted|{row['model']}|{backend}"] = row[backend][
                            "omega"
                        ]
    scores = {}
    for key, w in plans.items():
        errs = []
        for i, (vs, pix) in group.items():
            a, b = lookup[i], lookup[i + 1]
            pred = projection(turn(np.array(vs), a["t"], b["t"], w, cal), b, cal)
            errs.extend(np.linalg.norm(pred - np.array(pix), axis=1))
        held = []
        for row, mask in zip(frames[1:], masks[1:], strict=True):
            pred = turn(src, start["t"], row["t"], w, cal)
            points = projection(pred, row, cal)
            pred_mask = np.zeros(images[0].shape[:2], np.uint8)
            pp = np.rint(points).astype(int)
            pred_mask[pp[:, 1], pp[:, 0]] = 1
            pred_mask = cv2.morphologyEx(
                pred_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
            )
            truth = np.zeros_like(pred_mask)
            truth[mask[:, 1], mask[:, 0]] = 1
            iou = np.sum(truth & pred_mask) / max(1, np.sum(truth | pred_mask))
            held.append(
                {
                    "time": row["t"],
                    "iou": float(iou),
                    "centroid_error_px": float(
                        np.linalg.norm(points.mean(axis=0) - mask.mean(axis=0))
                    ),
                }
            )
        scores[key] = {
            "flow_rmse_px": float(np.sqrt(np.mean(np.array(errs) ** 2))),
            "mask": held,
        }
    (out / "mark-replay.json").write_text(
        json.dumps(
            {
                "first_mask_time": start["t"],
                "point_count": len(src),
                "pair_count": sum(len(x[0]) for x in group.values()),
                "scores": scores,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    closest = json.loads((out / "closest-holdout.json").read_bytes())["model"]
    panels = []
    for ix in [0, len(frames) // 2, len(frames) - 1]:
        r = frames[ix]
        img = images[ix].copy()
        for key, col in [
            (f"fitted|{closest}|cpu", (40, 220, 30)),
            ("151/0/0|archive-3|print|cpu", (235, 70, 200)),
        ]:
            if ix == 0:
                continue
            pts = projection(turn(src, start["t"], r["t"], plans[key], cal), r, cal)
            stencil = np.zeros(img.shape[:2], np.uint8)
            pt = np.rint(pts).astype(int)
            stencil[pt[:, 1], pt[:, 0]] = 255
            cs, _ = cv2.findContours(
                cv2.morphologyEx(stencil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(img, cs, -1, col, 1)
        cx, cy = np.rint(r["center_px"]).astype(int)
        crop = img[cy - 65 : cy + 65, cx - 65 : cx + 65].copy()
        cv2.putText(
            crop, f"{r['t']:+.2f} s", (4, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        panels.append(cv2.resize(crop, (260, 260)))
    cv2.imwrite(str(out / "printed-mark.jpg"), np.hstack(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
