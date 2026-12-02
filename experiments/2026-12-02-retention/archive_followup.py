"""Archive three independently trained follow-up policies and their paired development evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent


def archive(root, recipe):
    screen = root / (recipe + "-screen")
    selection = json.loads((screen / "selection.json").read_text())
    directory = DIRECTORY / (recipe + "-policy")
    directory.mkdir(exist_ok=True)
    rows = [
        json.loads(l) for l in (screen / "baselines.jsonl").read_text().splitlines()
    ]
    manifest = json.loads((screen / "baselines.manifest.json").read_text())
    if len(manifest["cases"]) != 320 or len(rows) != 960:
        raise ValueError("baseline batch incomplete")
    for seed, s in selection["winners"].items():
        generation = int(s["label"].split("-")[-1])
        stage = screen / f"generation-{generation:02d}.jsonl"
        also = json.loads(stage.with_suffix(".manifest.json").read_text())
        if also["cases"] != manifest["cases"]:
            raise ValueError("different paired scenarios")
        weight = (
            root / "feedback" / (s["label"] + ".json")
            if recipe == "feedback"
            else root.parent
            / "controller"
            / f"dec02-retention-residual-s{seed}"
            / f"candidate-{generation:04d}.pt"
        )
        raw = weight.read_bytes()
        if (
            hashlib.sha256(raw).hexdigest() != s["sha256"]
            or also["controllers"][s["label"]] != s["sha256"]
        ):
            raise ValueError("weight mismatch")
        dest = directory / (f"seed{seed}" + weight.suffix)
        if dest.exists() and dest.read_bytes() != raw:
            raise ValueError("refusing to replace previously archived policy")
        dest.write_bytes(raw)
        label = f"{recipe}-s{seed}"
        group = [json.loads(l) for l in stage.read_text().splitlines()]
        selected = [dict(r, policy=label) for r in group if r["policy"] == s["label"]]
        if len(selected) != 320 or len({r["id"] for r in selected}) != 320:
            raise ValueError("incomplete selected development results")
        rows.extend(selected)
        manifest["labels"].append(label)
        manifest["controllers"][label] = s["sha256"]
        if recipe == "residual":
            for src, suffix in (("args.json", "args.json"), ("log.csv", "curve.csv")):
                (directory / f"seed{seed}-{suffix}").write_text(
                    (weight.parent / src).read_text()
                )
    (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    if recipe == "feedback":
        (directory / "config.json").write_bytes(
            (root / "feedback/config.json").read_bytes()
        )
    for n, buf in (
        ("dev.manifest.json", json.dumps(manifest)),
        ("dev.jsonl", "\n".join(map(json.dumps, rows))),
    ):
        (directory / (n + ".gz")).write_bytes(
            gzip.compress((buf + "\n").encode(), mtime=0)
        )
    print(
        f"{recipe}: primary seed {selection['primary']}, eligible for formal tests: {selection['open_final']}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("recipe", choices=("feedback", "residual"))
    a = p.parse_args()
    archive(a.root, a.recipe)
