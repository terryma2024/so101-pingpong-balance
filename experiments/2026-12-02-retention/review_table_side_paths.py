"""Independently locate balls from the photographed fan contour in four November 27 side videos."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from check_rest_centres import limb
from fit_fan_outline import CENTER, HANDLE, RIM, forward, locate, solve

RAW = Path("outputs/ball-response")


def read(p):
    return json.loads(p.read_bytes())


def clips(out):
    for i, c in enumerate(read(out / "recordings.json")):
        folder = RAW / c["clip"]
        meta = read(folder / "release-analysis.json")
        yield (
            f"table-{i}",
            folder,
            meta["clear_wrist_frames"][0],
            meta["side_departure_bracket_frames"],
            c["time"],
            c["xy"],
        )
    windows = read(out.parent / "surveyed-tip6/tip-departures.json")
    for c in read(out.parent / "cross-profile6/clips.json"):
        if c["measured_profile"] != "tip-low":
            continue
        rep = c["repeat"]
        folder = RAW / c["source"] / f"repeat-{rep:02d}" / c["clip"]
        win = windows[rep - 1]
        yield (
            f"tip-{rep}",
            folder,
            win["wrist_frame"],
            win["frames"][::3],
            c["time_s"],
            c["xy_mm"],
        )


def main(out):
    result = {}
    pictures = []
    anchor = {
        "table-0": (154, 100),
        "table-1": (156, 109),
        "tip-1": (165, 108),
        "tip-2": (165, 108),
    }
    focal = read(out.parent / "outline-control6/outline-fit.json")["focal_px"]
    for key, folder, start, window, t, xy in clips(out):
        movie = folder / "side.mp4"
        cap = cv2.VideoCapture(str(movie))
        cap.set(1, window[1] + 5)
        ok, img = cap.read()
        assert ok
        crop = img[61:181, 112:349]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        mask = cv2.inRange(lab, (213, 108, 122), (255, 134, 150))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = max(contours, key=cv2.contourArea)[:, 0, :] + [112, 61]
        grip = np.array(anchor[key])
        keep = (
            (pts[:, 0] > grip[0] + 26)
            | (pts[:, 1] > grip[1] + 12)
            | (pts[:, 0] < grip[0] - 20)
        )
        uv = pts[keep][::2]
        with np.load(folder / "capture.npz") as capdata:
            delta = capdata["side_host_s"] - capdata["wrist_host_s"][start]
        assert len(delta) == int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Use the conservative last-supported frame. The first side point has an actual wrist timestamp on either side.
        frames = np.flatnonzero((delta >= 0) & (np.arange(len(delta)) <= window[0]))
        circles = []
        limb_scores = []
        init_t = 0.92 * (np.median(uv, axis=0) - CENTER)
        nominal, _, _ = solve(uv, focal, grip, translation=[*init_t, 0.92 * focal])
        cap.set(1, int(frames[0]))
        for j in frames:
            ok, im = cap.read()
            assert ok
            roi = im[35:195, 110:350]
            orange = cv2.inRange(
                cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (4, 137, 85), (29, 255, 255)
            )
            regions, _ = cv2.findContours(
                orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            blob = max(regions, key=cv2.contourArea)
            assert cv2.contourArea(blob) > 490
            x, y, w, _h = cv2.boundingRect(blob)
            seed = [110 + x + (w - 1) / 2, 35 + y + (w - 1) / 2, (w - 1) / 2]
            circle, _, score = limb(im, seed, focal, nominal)
            # The fitted radius is the projected minor axis. Compare apparent mean radii consistently.
            circle[2] *= (
                1 + np.sum(((np.array(circle[:2]) - CENTER) / focal) ** 2)
            ) ** 0.25
            circles.append(circle)
            limb_scores.append(score)
        cap.release()
        circles = np.array(circles)
        fits = {}
        for f, offset in [(focal, 0), (300, 0), (520, 0), (focal, -5), (focal, 5)]:
            origin = 0.92 * (np.median(uv, axis=0) - CENTER)
            pose, train, held = solve(
                uv, f, grip + [offset, 0], translation=[*origin, 0.92 * f]
            )
            coord, rad = locate(circles, pose, f)
            fits[f"{f}/{offset}"] = {
                "pose": pose.tolist(),
                "rim_fit_px": train,
                "rim_held_px": held,
                "radius_rmse_px": float(np.mean((rad - circles[:, 2]) ** 2) ** 0.5),
                "xy": coord.tolist(),
            }
            if (f, offset) == (focal, 0):
                panel = img.copy()
                cv2.polylines(
                    panel,
                    [np.rint(forward(RIM, pose, f)).astype(np.int32)],
                    True,
                    (250, 40, 40),
                    1,
                )
                for u, v in uv:
                    cv2.circle(panel, (int(u), int(v)), 1, (30, 160, 30), -1)
                for u, v in circles[:, :2]:
                    cv2.circle(panel, (round(u), round(v)), 2, (0, 70, 230), -1)
                for pt, col in [
                    (HANDLE[0], (0, 0, 0)),
                    ([50, 0, 0], (0, 0, 230)),
                    ([0, 50, 0], (0, 150, 0)),
                ]:
                    c = np.rint(forward(np.array([pt]), pose, f)[0]).astype(int)
                    cv2.circle(panel, tuple(c), 3, col, -1)
                cv2.drawMarker(
                    panel, tuple(grip), (190, 20, 180), cv2.MARKER_CROSS, 8, 1
                )
                panel = panel[48:187, 106:356].copy()
                cv2.putText(panel, key, (6, 14), 0, 0.43, (5, 5, 5), 1, cv2.LINE_AA)
                pictures.append(panel)
        result[key] = {
            "movie_sha256": hashlib.sha256(movie.read_bytes()).hexdigest(),
            "clip": str(folder.relative_to(RAW)),
            "outline_frame": window[1] + 5,
            "handle_px": grip.tolist(),
            "focal": focal,
            "frames": frames.tolist(),
            "t": delta[frames].tolist(),
            "circles": circles.tolist(),
            "limb": limb_scores,
            "wrist_t": t,
            "wrist_xy": xy,
            "outline": uv.tolist(),
            "fits": fits,
        }
    cv2.imwrite(
        str(out / "table-side-fit.jpg"),
        cv2.resize(
            np.vstack([np.hstack(pictures[:2]), np.hstack(pictures[2:])]),
            None,
            fx=2,
            fy=2,
        ),
    )
    (out / "side-paths.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k, v in result.items():
        z = v["fits"][f"{focal}/0"]
        print(
            k,
            len(v["frames"]),
            z["rim_held_px"],
            z["radius_rmse_px"],
            np.round(np.array(z["xy"])[[0, -1]], 1).tolist(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
