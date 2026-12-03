"""Export the side frames bracketing loss of tray support and align their receipt times to the wrist."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def main(out):
    clips = json.loads((out.parent / "cross-profile6/clips.json").read_bytes())
    refs = json.loads(
        (out.parent / "position-opening6/side-release-windows.json").read_bytes()
    )
    sheet = Image.new("RGB", (4 * 260, 2 * 168), "white")
    draw = ImageDraw.Draw(sheet)
    rows = []
    for c in clips:
        if c["measured_profile"] != "tip-low":
            continue
        rep = c["repeat"]
        frames = ([564, 565, 566, 567], [106, 107, 108, 109])[rep - 1]
        folder = (
            Path("outputs/ball-response")
            / c["source"]
            / f"repeat-{rep:02d}"
            / c["clip"]
        )
        movie = folder / "side.mp4"
        video = cv2.VideoCapture(str(movie))
        capture = folder / "capture.npz"
        capture_sha = hashlib.sha256(capture.read_bytes()).hexdigest()
        assert capture_sha == c["sha256"]["capture.npz"]
        with np.load(capture) as z:
            assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == len(z["side_host_s"])
            wrist = z["wrist_host_s"][refs[f"tip-low/{rep}"]["first_frame"]]
            times = z["side_host_s"][frames] - wrist
        for j, k in enumerate(frames):
            video.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = video.read()
            assert ok
            cropped = Image.fromarray(
                cv2.cvtColor(img[64:210, 148:408], cv2.COLOR_BGR2RGB)
            )
            x, y = 260 * j, (rep - 1) * 168
            sheet.paste(cropped, (x, y))
            draw.text(
                (x + 6, y + 148),
                f"release {rep}   frame {k}   +{times[j]:.3f} s",
                fill="black",
            )
        video.release()
        rows.append(
            {
                "clip": c["clip"],
                "repeat": rep,
                "wrist_frame": refs[f"tip-low/{rep}"]["first_frame"],
                "frames": frames,
                "time_s": times.tolist(),
                "bracket_s": times[[0, -1]].tolist(),
                "video_sha256": hashlib.sha256(movie.read_bytes()).hexdigest(),
                "capture_sha256": capture_sha,
            }
        )
    sheet.save(out / "tip-departures.jpg", quality=93)
    (out / "tip-departures.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
