"""Transfer a side-camera ball-plane calibration from the pushed ball to two other recordings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rolling_video import DATA, RAW, RIGHT

EARLY = "center-early-real"
GRADE = "center-grade-release"
# Receipt timestamps of the last conservatively supported and first clearly fallen frame.
SOURCES = {
    RIGHT: (
        "center-countergrade-jU6WLf/push/release-stationary-20261129-005019-442431",
        580,
        584,
        -0.4841553,
    ),
    EARLY: ("center-early-vhOvns/early", 193, 196, 0.80),
    GRADE: (
        "center-grade-tHNKov/release-stationary-20261129-004227-677027",
        487,
        490,
        -0.149,
    ),
}


def side_circle(img):
    roi = img[45:235, 215:520]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 137, 85), (29, 255, 255))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    matches = []
    for c in cs:
        area = cv2.contourArea(c)
        if not 490 < area < 5000 or len(c) < 18:
            continue
        (cx, cy), (a, b), _angle = cv2.fitEllipse(c)
        if min(a, b) / max(a, b) < 0.75 or 4 * area / (np.pi * a * b) < 0.78:
            continue
        matches.append((area, [215 + cx, 45 + cy, (a + b) / 4]))
    return max(matches)[1] if matches else None


def circles(name):
    folder, lo, hi, clear = SOURCES[name]
    with np.load(DATA / (name + ".npz")) as z:
        if name == EARLY:
            st = z["side_host_s"] - z["action_start_host_s"]
            wt = z["wrist_host_s"] - z["action_start_host_s"]
            xy = z["wrist_silhouette_mm"]
        else:
            st, wt, xy = z["side_s"], z["wrist_s"], z["wrist_mm"]
    cap = cv2.VideoCapture(str(RAW / folder / "side.mp4"))
    if len(st) != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError("side frames and host clock disagree")
    indices = np.flatnonzero((st >= clear - 0.02) & (np.arange(len(st)) <= hi))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    rows = []
    review = []
    for j in indices:
        ok, img = cap.read()
        if not ok:
            raise ValueError("missing side frame")
        circle = side_circle(img)
        if j <= lo and circle:
            rows.append({"i": int(j), "t": float(st[j]), "circle": circle})
        if j in [indices[0], indices[len(indices) // 2], lo, hi]:
            if circle:
                cx, cy, r = np.rint(circle).astype(int)
                cv2.circle(img, (cx, cy), r, (30, 200, 50), 1)
            panel = img[42:224, 214:517].copy()
            cv2.putText(
                panel,
                f"#{j}  {st[j]:+.2f} s",
                (5, 18),
                0,
                0.45,
                (35, 190, 35),
                1,
                cv2.LINE_AA,
            )
            review.append(panel)
    cap.release()
    return rows, wt, xy, [float(st[lo]), float(st[hi])], np.hstack(review)


def correspondences(rows, wt, xy, lag):
    use = []
    values = []
    for j, row in enumerate(rows):
        t = row["t"] + lag
        k = int(np.searchsorted(wt, t))
        if (
            k == 0
            or k == len(wt)
            or wt[k] - wt[k - 1] > 0.14
            or not np.isfinite(xy[k - 1 : k + 1]).all()
        ):
            continue
        w = (t - wt[k - 1]) / (wt[k] - wt[k - 1])
        use.append(j)
        values.append(xy[k - 1] + w * (xy[k] - xy[k - 1]))
    return np.array(use), np.stack(values)


def transform(src, dst, kind):
    if kind == "perspective":
        h, _ = cv2.findHomography(src[:, :2], dst, 0)
    else:
        h = np.eye(3)
        h[:2] = np.linalg.lstsq(
            np.column_stack([src[:, :2], np.ones(len(src))]), dst, rcond=None
        )[0].T
    return h


def project(h, src):
    v = np.column_stack([src[:, :2], np.ones(len(src))]) @ h.T
    return v[:, :2] / v[:, 2:]


def main(out):
    data = {n: circles(n) for n in SOURCES}
    rows, wt, xy, _, _ = data[RIGHT]
    uv = np.array([r["circle"] for r in rows])
    scores = {}
    alternatives = {}
    for lag in (-0.06, -0.03, 0, 0.03, 0.06):
        idx, target = correspondences(rows, wt, xy, lag)
        for kind in ("affine", "perspective"):
            errors = []
            # Omit adjacent frame pairs together. Each fold spans the whole supported path.
            for k in range(3):
                test = (idx // 2) % 3 == k
                h = transform(uv[idx[~test]], target[~test], kind)
                errors.extend(
                    np.linalg.norm(project(h, uv[idx[test]]) - target[test], axis=1)
                )
            key = f"{kind}/{lag}"
            scores[key] = float(np.sqrt(np.mean(np.square(errors))))
            alternatives[key] = (transform(uv[idx], target, kind), lag)
    best = min(scores, key=scores.get)
    h, lag = alternatives[best]
    records = {}
    for n, (rows, wt, xy, bounds, board) in data.items():
        uv = np.array([r["circle"] for r in rows])
        position = project(h, uv)
        idx, known = correspondences(rows, wt, xy, lag)
        err = position[idx] - known
        records[n] = {
            "source": SOURCES[n][0],
            "support_frames": list(SOURCES[n][1:3]),
            "fall_receipt_s": bounds,
            "rows": [
                dict(r, xy_mm=v.tolist()) for r, v in zip(rows, position, strict=True)
            ],
            "matches": idx.tolist(),
            "wrist_mm": known.tolist(),
            "bias_mm": np.mean(err, axis=0).tolist(),
            "residual_rmse_mm": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        }
    facts = {
        "selection_record": RIGHT,
        "held_recordings": [EARLY, GRADE],
        "rmse_cv": scores,
        "selected": best,
        "matrix": h.tolist(),
        "wrist_minus_side_time_s": lag,
        "records": records,
    }
    (out / "side-paths.json").write_text(
        json.dumps(facts, indent=2, allow_nan=False) + "\n"
    )
    cv2.imwrite(str(out / "side-falls.jpg"), np.vstack([d[-1] for d in data.values()]))
    print(
        best,
        scores[best],
        [(n, len(r["rows"]), r["residual_rmse_mm"]) for n, r in records.items()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
