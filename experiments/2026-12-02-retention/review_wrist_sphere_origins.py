"""Reconstruct the wrist ball centre from its outer silhouette using labeled physical placements."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from wrist_silhouette import sphere_image

OLD = Path("experiments/2026-11-28-tilt")
PP = np.array([320.0, 240.0])
R = 20.0


def xyz_from_circle(obs, f):
    c = np.atleast_2d(obs)
    ray = (c[:, :2] - PP) / f
    minor = c[:, 2] / (1 + (ray**2).sum(axis=1)) ** 0.25
    z = R * np.sqrt(1 + (f / minor) ** 2)
    return np.column_stack((ray * ((z * z - R * R) / z)[:, None], z))


def project(xy, p, f):
    rot = Rotation.from_rotvec(p[:3]).as_matrix()
    xyz = np.atleast_2d(xy) @ rot[:, :2].T + p[3:]
    z = xyz[:, 2]
    off = xyz[:, :2] * (z / (z * z - R * R))[:, None]
    radius = (
        f
        * R
        / np.sqrt(z * z - R * R)
        * (1 + (xyz[:, :2] ** 2).sum(axis=1) / (z * z - R * R)) ** 0.25
    )
    return np.c_[PP + f * off, radius]


def fit(xy, im, f):
    src = np.c_[xy, np.zeros(len(xy))]
    dst = xyz_from_circle(im, f)
    u, _, v = np.linalg.svd((src - src.mean(0)).T @ (dst - dst.mean(0)))
    sign = np.sign(np.linalg.det(v.T @ u.T))
    rot = v.T @ np.diag([1.0, 1.0, sign]) @ u.T
    p = np.r_[Rotation.from_matrix(rot).as_rotvec(), dst.mean(0) - rot @ src.mean(0)]
    return least_squares(
        lambda a: (project(xy, a, f) - im).ravel(), p, loss="soft_l1", f_scale=1.5
    ).x


def inverse(c, p, f):
    r = Rotation.from_rotvec(p[:3]).as_matrix()
    initial = ((xyz_from_circle(c, f) - p[3:]) @ r)[0, :2]
    return least_squares(lambda xy: (project(xy, p, f) - c).ravel(), initial).x


def main(out):
    cv2.setNumThreads(1)
    prior = out.parent / "table-pair6"
    cal = OLD / "silhouette-calibration.json"
    previous = json.loads(cal.read_bytes())
    rows = [r for r in previous["points"] if r["circle"] is not None]
    train, test = [
        [r for r in rows if r["group"] == g]
        for g in ("20261126-round2", "20261126-round2-five")
    ]
    assert len(train) == 9 and len(test) == 5
    xy = 10 * np.array([r["target_cm"] for r in train])
    pix = np.array([r["circle"] for r in train])
    models = {}
    for focal in (250, 300, 350, 400, 450, 500, 550, 650, 800):
        loo = []
        for i in range(len(train)):
            sel = np.arange(len(train)) != i
            p = fit(xy[sel], pix[sel], focal)
            loo.append(np.linalg.norm(inverse(pix[i], p, focal) - xy[i]))
        p = fit(xy, pix, focal)
        models[focal] = {
            "pose": p.tolist(),
            "leave_one_out_mm": loo,
            "score": float(np.mean(loo)),
        }
    f = min(models, key=lambda k: models[k]["score"])
    p = np.array(models[f]["pose"])
    wt = np.array(previous["models"]["center"]["weights"])
    valid = {}
    for r in test:
        c = np.array(r["circle"])
        label = 10 * np.array(r["target_cm"])
        valid[r["name"]] = {
            "target_mm": label.tolist(),
            "sphere_mm": inverse(c, p, f).tolist(),
            "affine_mm": (np.r_[c[:2], 1.0] @ wt).tolist(),
        }
    rec = json.loads((prior / "side-paths.json").read_bytes())
    references = json.loads((prior / "recordings.json").read_bytes())
    clips = json.loads((prior.parent / "cross-profile6/clips.json").read_bytes())
    trace = {}
    for k, data in rec.items():
        g, i = k.split("-")
        frames = (
            references[int(i)]["frames"]
            if g == "table"
            else next(
                v["frames"]
                for v in clips
                if v["measured_profile"] == "tip-low" and v["repeat"] == int(i)
            )
        )
        folder = Path("outputs/ball-response") / data["clip"]
        movie = folder / "wrist.mp4"
        with np.load(folder / "capture.npz") as z:
            t = z["wrist_host_s"][frames]
            det = z["det"][frames]
        np.testing.assert_allclose(t - t[0], data["wrist_t"], atol=1e-6)
        cap = cv2.VideoCapture(str(movie))
        cap.set(1, frames[0])
        gr = []
        for j in range(frames[0], frames[-1] + 1):
            ok, img = cap.read()
            assert ok
            if j in frames:
                a = sphere_image(img, det[frames.index(j)])
                if a is None:
                    gr.append(None)
                else:
                    gr.append(a.tolist())
        cap.release()
        use = np.array([c is not None for c in gr])
        assert use[0] and use.sum() >= 3
        circles = np.array([c for c in gr if c is not None])
        trace[k] = {
            "sha256": hashlib.sha256(movie.read_bytes()).hexdigest(),
            "frames": np.array(frames)[use].tolist(),
            "missing": np.array(frames)[~use].tolist(),
            "wrist_t": (t[use] - t[0]).tolist(),
            "circles": circles.tolist(),
            "sphere_xy": [inverse(c, p, f).tolist() for c in circles],
            "affine_xy": (np.c_[circles[:, :2], np.ones(len(circles))] @ wt).tolist(),
        }
    result = {
        "calibration_sha256": hashlib.sha256(cal.read_bytes()).hexdigest(),
        "focal": f,
        "models": models,
        "validation": valid,
        "paths": trace,
    }
    (out / "wrist-sphere.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
