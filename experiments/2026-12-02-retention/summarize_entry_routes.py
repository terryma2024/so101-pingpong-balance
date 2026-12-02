"""Count paired retention, pulse starts, and guard outcomes for each frozen entry route."""

import argparse
import json
from pathlib import Path

from fit_wrist_response import load
from recorded_takeover import DATA
from train_camera_feedback import save


def scores(rows, horizon):
    result = {}
    for policy in dict.fromkeys(r["cpu"]["policy"] for r in rows):
        group = [r for r in rows if r["cpu"]["policy"] == policy]
        result[policy] = {}
        for backend in ("cpu", "gpu"):
            runs = [r[backend] for r in group]
            if policy != "fixed":
                assert all("pulse_tick" in r and "latched_low" in r for r in runs)
            result[policy][backend] = {
                "count": len(runs),
                "full": sum(r["time_s"] >= horizon for r in runs),
                "mean": sum(r["time_s"] for r in runs) / len(runs),
                "uninterrupted": sum(
                    r["time_s"] >= horizon and r["stop"] is None for r in runs
                ),
                "pulses": sum(r.get("pulse_tick") is not None for r in runs),
                "latches": sum(r.get("latched_low", False) for r in runs),
            }
    return result


def transfer(rows):
    return {
        n: scores([r for r in rows if r["cpu"]["name"] == n], 60)
        for n in dict.fromkeys(r["cpu"]["name"] for r in rows)
    }


def main(out):
    groups = {}
    for label, h in (
        ("check-side", 60),
        ("check-wrist", 60),
        ("check-fine", 60),
        ("previous-837169", 60),
        ("previous-116527", 60),
        ("direction-long", 300),
        ("priority-right", 60),
    ):
        groups[label] = scores(load(out / f"roll-{label}.jsonl.gz"), h)
    priority = load(out / "priority-transfer-60.jsonl.gz")
    entries = [r for r in priority if r["cpu"]["policy"] == "pulse-ready"]
    groups["actual_priority"] = {
        n: sum(r["cpu"]["pulse_entry"] for r in entries if r["cpu"]["name"] == n)
        for n in dict.fromkeys(r["cpu"]["name"] for r in entries)
    }
    for i in range(0, len(priority), 4):
        fixed, right, old, r = priority[i : i + 4]
        assert [v["cpu"]["policy"] for v in [fixed, right, old, r]] == [
            "fixed",
            "rightward",
            "original-pulse",
            "pulse-ready",
        ]
        expected = (old if r["cpu"]["pulse_entry"] else right)["cpu"]
        for field in ("time_s", "stop", "pulse_tick", "latched_low"):
            assert r["cpu"][field] == expected[field], (i, field)
    groups["transfer"] = transfer(load(out / "transfer-60.jsonl.gz"))
    groups["priority_transfer"] = transfer(priority)
    extended = load(out / "priority-lifted-300.jsonl.gz")
    short = [r for r in priority if r["cpu"]["name"] == "nov30-lifted-pulse-real"]
    for earlier, later in zip(short, extended, strict=True):
        for key in ("policy", "model", "delay", "spin"):
            assert earlier["cpu"][key] == later["cpu"][key]
        assert earlier["cpu"]["time_s"] == min(60, later["cpu"]["time_s"])
    groups["lifted_long"] = scores(extended, 300)
    cells = load(out / "pulse-ready-dev.jsonl.gz")
    reference = load(out.parent / "cross-lobe6/axis-other.jsonl.gz") + [
        r
        for r in load(out.parent / "wrist-response6/check-dev.jsonl.gz")
        if r["policy"] == "base"
    ]
    ref = {r["id"]: r for r in reference}
    assert len(cells) == len(ref) == 720
    for r in cells:
        assert not r["pulse_entry"]
        for field in ("time_s", "stop", "pulse_tick", "latched_low", "writes"):
            assert r[field] == ref[r["id"]][field], (r["id"], field)
    groups["development"] = {}
    for g, moving in dict.fromkeys((r["group"], r["moving"]) for r in cells):
        rows = [r for r in cells if (r["group"], r["moving"]) == (g, moving)]
        key = f"{g}/{'moving' if moving else 'static'}"
        groups["development"][key] = {
            "full": sum(r["censored"] for r in rows),
            "count": len(rows),
            "latches": sum(r["latched_low"] for r in rows),
        }
    for tag in ("leftward", "conservative"):
        rows = load(out / f"{tag}-transfer-60.jsonl.gz")
        for name in {r["source"] for r in rows}:
            record = json.loads((DATA / f"{name}.json").read_text())
            for key in ("end_control_s", "guard_time_s", "active_end_s", "stop_s"):
                if isinstance(record.get(key), (int, float)):
                    assert all(
                        r["time"] <= record[key] for r in rows if r["source"] == name
                    )
        domains = sorted({r["set"] for r in rows})
        groups[tag] = {
            d: scores([r for r in rows if r["set"] == d], 60) for d in domains
        }
        groups[tag]["all"] = scores(rows, 60)
    config = json.loads((out / "entry-brake-policy.json").read_text())
    checked = load(out / "conservative-transfer-60.jsonl.gz")
    for i in range(0, len(checked), 3):
        incumbent, candidate, original = [r["cpu"] for r in checked[i : i + 3]]
        first = incumbent["response_views"][0]
        left = first is not None and first[2] < -config["parameters"][0]
        expected = original if left or candidate["pulse_entry"] else incumbent
        for field in ("time_s", "stop", "pulse_tick", "latched_low"):
            assert candidate[field] == expected[field], (i, field)
    groups["conservative_right"] = scores(
        load(out / "roll-conservative-right.jsonl.gz"), 60
    )
    groups["simple_brake_right"] = scores(
        load(out / "roll-simple-brake-right.jsonl.gz"), 60
    )
    final_dev = load(out / "entry-brake-dev.jsonl.gz")
    assert {r["id"] for r in final_dev} == set(ref) and len(final_dev) == 720
    for r in final_dev:
        assert not r["entry_brake"] and not r["pulse_entry"]
        for field in ("time_s", "stop", "pulse_tick", "latched_low", "writes"):
            assert r[field] == ref[r["id"]][field], (r["id"], field)
    save(out / "entry-results.json", groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
