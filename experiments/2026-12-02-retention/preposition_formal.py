"""Verify and archive the frozen ordinary-wrist policy on the withheld fifth split."""

import hashlib
import json
from statistics import mean

from archive_wrist_study import OUT, ROOT, RUNS, index, pack, read_rows, require_keys
from preposition_study import write
from summarize_retention import comparison, summarize

from sim.eval_retention import cases

RUN = RUNS / "preposition-test5"
DEST = OUT / "preposition-test5"
POLICIES = OUT / "preposition-ordinary"
BASELINES = ["fixed", "rule", "pulse-rule"]
MODELS = {
    "primary": POLICIES / "policy1.json",
    "original": POLICIES / "original-posture.json",
    "replica2": POLICIES / "policy2.json",
    "replica3": POLICIES / "policy3.json",
    "v4": ROOT / "pulse-policy/s3-8.json",
}


def audit(name, split, per_cell, horizon, learned, baselines):
    path = RUN / (name + ".jsonl")
    meta_path = path.with_suffix(".manifest.json")
    meta = json.loads(meta_path.read_bytes())
    frozen = json.loads((DEST / "freeze.json").read_bytes())
    if (
        hashlib.sha256(meta_path.read_bytes()).hexdigest()
        != frozen["manifests"][meta_path.name]["sha256"]
    ):
        raise ValueError(f"{name}: manifest differs from the opening commitment")
    labels = (BASELINES if baselines else []) + learned
    expected = {
        "labels": labels,
        "controllers": {
            label: hashlib.sha256(MODELS[label].read_bytes()).hexdigest()
            for label in learned
        },
        "cases": list(cases(split, per_cell, horizon, True)),
    }
    if baselines:
        expected["baseline_preparation"] = [0, -1]
    if meta != expected:
        raise ValueError(f"{name}: changed releases, preparation or controller")
    manifest = index(meta["cases"], lambda r: r["id"])
    rows = index(read_rows(path), lambda r: (r["id"], r["policy"]))
    require_keys(rows, {(i, label) for i in manifest for label in labels})
    for (i, label), r in rows.items():
        if (
            any(r[k] != manifest[i][k] for k in ("moving", "family", "group"))
            or not 0 <= r["time_s"] <= horizon
            or (r["censored"] and r["time_s"] != horizon)
        ):
            raise ValueError(f"{name}: invalid outcome")
        if label in ("primary", "original", "replica2", "replica3") and (
            r["pulse_tick"] is not None or r["low_ticks"] or r["latched_low"]
        ):
            raise ValueError(f"{name}: ordinary-only controller exited its range")
    pack(meta_path, DEST / (meta_path.name + ".gz"))
    pack(path, DEST / (path.name + ".gz"))
    return rows, manifest, labels


def paired_stats(rows, manifest, labels, horizon):
    groups = {}
    for i, c in manifest.items():
        cell = groups.setdefault((c["group"], c["moving"]), {p: [] for p in labels})
        for p in labels:
            cell[p].append(rows[i, p])
    counts = {}
    for p in labels:
        sample = [rows[i, p] for i in manifest]
        counts[p] = {
            "n": len(sample),
            "held": sum(r["censored"] and not r["latched_low"] for r in sample),
            "physical_full": sum(r["censored"] for r in sample),
            "low_latches": sum(r["latched_low"] for r in sample),
            "mean_s": mean(r["time_s"] for r in sample),
            "cells": {
                g + ("/moving" if m else "/rest"): {
                    "held": sum(
                        r["censored"] and not r["latched_low"] for r in cell[p]
                    ),
                    "n": len(cell[p]),
                }
                for (g, m), cell in groups.items()
            },
        }
        if "primary" in labels and p != "primary":
            counts[p]["primary_minus_this_s"] = comparison(
                list(groups.values()), p, "primary", horizon
            )
    return counts


def report(result):
    gates = result["gates"]
    failed = [k for k, passed in gates.items() if not passed]
    lines = [
        "# 空扇抬尖、带球普通双腕反馈的独立仿真验收",
        "",
        "**未通过全部正式门槛。**" if failed else "**通过全部正式门槛。**",
        "",
        "相同的 2,000 个独立释放覆盖十种工况，每格 200 次。主策略与三种基线均从空扇抬尖后的姿态出发。原姿态对照使用同一主网络且同样禁止带球短脉冲。五者均运行到实际掉球或 300 秒。两个独立训练种子及第四版历史基线在同一批释放上运行到 60 秒。",
        "",
        "| 300 秒对照 | 合规留满次数 | 低位锁存次数 | 平均留存，秒 | 主策略相对该项的增益，秒（95% 配对区间） |",
        "|---|---:|---:|---:|---|",
    ]
    names = {
        "primary": "主策略，空扇抬尖",
        "original": "同一网络，原姿态",
        "fixed": "固定腕，空扇抬尖",
        "rule": "速度规则，空扇抬尖",
        "pulse-rule": "单脉冲规则，空扇抬尖",
    }
    for k, title in names.items():
        a = result["paired300"][k]
        d = a.get("primary_minus_this_s")
        diff = (
            "—"
            if d is None
            else f"{d['estimate']:+.2f}（{d['ci95'][0]:+.2f} 至 {d['ci95'][1]:+.2f}）"
        )
        lines.append(
            f"| {title} | {a['held']}/{a['n']} | {a['low_latches']} | {a['mean_s']:.2f} | {diff} |"
        )
    lines += [
        "",
        "## 各工况留满 60 秒的次数",
        "",
        "| 工况 | 固定腕 | 速度规则 | 主种子 | 种子 2 | 种子 3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    groups = {
        "nominal": "常规",
        "repeatability": "重复就位",
        "warp": "曲面变形",
        "slippery": "低摩擦",
        "combined": "联合困难",
    }
    for group, title in groups.items():
        for m, release in (("rest", "静放"), ("moving", "带速")):
            cell = result["metrics60"][f"{group}/{m}"]
            numbers = [
                str(cell[k]["survived"])
                for k in ("fixed", "rule", "primary", "replica2", "replica3")
            ]
            lines.append(f"| {title}，{release} | " + " | ".join(numbers) + " |")
    lines += [
        "",
        "三个训练种子的低位锁存均为零。其余门槛包括常规静放、困难工况逐种子留满率、带速释放相对基线的收益、最差一成留存和 300 秒均值。",
    ]
    if failed:
        lines += [
            "",
            "本次未达到的预注册判据为 " + "、".join(f"`{k}`" for k in failed) + "。",
        ]
    lines += [
        "",
        "### 联合困难带速的曲面分项",
        "",
        "每种曲面 50 次。左侧低的实测剖面在正式测试中首次纳入。",
        "",
        "| 曲面 | 固定腕 | 速度规则 | 主种子 | 种子 2 | 种子 3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for profile, title in (
        ("left-low", "左侧低（留出）"),
        ("right-low", "右侧低"),
        ("tip-low", "扇尖低"),
        ("synthetic", "合成"),
    ):
        cell = result["combined_moving_by_profile"][profile]
        numbers = [
            str(cell[k]["survived"])
            for k in ("fixed", "rule", "primary", "replica2", "replica3")
        ]
        lines.append(f"| {title} | " + " | ".join(numbers) + " |")
    lines += [
        "",
        "## 独立压力复核",
        "",
        "| 工况（各 240 次） | 策略 | 合规留满 60 秒 | 平均留存，秒 |",
        "|---|---|---:|---:|",
    ]
    for s, title in (("stress5", "滑区或中途轻推"), ("mobile5", "易起滚")):
        for k in ("primary", "fixed", "rule", "pulse-rule"):
            a = result[s][k]
            lines.append(
                f"| {title} | {names[k]} | {a['held']}/240 | {a['mean_s']:.2f} |"
            )
    lines += [
        "",
        "所有结果来自双精度 CPU MuJoCo。当前实录对空扇抬尖后长时间保持的实际角度仍缺直接测量。[冻结清单](freeze.json) · [各项门槛、配对区间和逐组统计](acceptance.json) · [300 秒逐次结果](formal300.jsonl.gz) · [独立种子和历史基线](formal60.jsonl.gz) · [滑区与轻推](stress5.jsonl.gz) · [易起滚](mobile5.jsonl.gz)",
    ]
    (DEST / "README.md").write_text("\n".join(lines) + "\n")


def main():
    stages = ["preposition", "preposition-ordinary", "preposition-network"]
    passed = [
        s
        for s in stages
        if json.loads((OUT / s / "selection.json").read_bytes())["development_gate"]
    ]
    if passed != ["preposition-ordinary"]:
        raise ValueError("selected stage differs from frozen development results")
    actor = json.loads(MODELS["primary"].read_bytes())
    neutral = json.loads(MODELS["original"].read_bytes())
    if (
        actor["empty_wrist_directions"] != [0, -1]
        or actor["allow_loaded_pulse"]
        or dict(actor, empty_wrist_directions=[0, 0]) != neutral
    ):
        raise ValueError("original posture must control exactly one factor")
    DEST.mkdir(parents=True, exist_ok=True)
    long = audit("formal300", "test5", 200, 300, ["primary", "original"], True)
    short = audit("formal60", "test5", 200, 60, ["replica2", "replica3", "v4"], False)
    result = summarize(
        [RUN / "formal300.jsonl", RUN / "formal60.jsonl"],
        "primary",
        ["replica2", "replica3"],
        200,
    )
    result["gates"]["no_low_latches"] = all(
        not row["latched_low"]
        for cohort in (long, short)
        for (_, p), row in cohort[0].items()
        if p in ("primary", "replica2", "replica3")
    )
    result["passed"] = all(result["gates"].values())
    result["paired300"] = paired_stats(*long, 300)
    result["additional60"] = paired_stats(*short, 60)
    used = {c["seed"] for c in long[1].values()}
    for name in ("stress5", "mobile5"):
        rows, manifest, labels = audit(name, name, 24, 60, ["primary"], True)
        seeds = {c["seed"] for c in manifest.values()}
        if len(seeds) != len(manifest) or used & seeds:
            raise ValueError("overlapping independent release seeds")
        used.update(seeds)
        result[name] = paired_stats(rows, manifest, labels, 60)
        if name == "stress5":
            states = {}
            for (i, p), r in rows.items():
                pushed = manifest[i]["options"].get("nudge")
                state = r["nudge_state"] or (
                    "fell_before_push" if pushed else "slow_motor"
                )
                counter = states.setdefault(p, {}).setdefault(
                    state, {"n": 0, "held": 0}
                )
                counter["n"] += 1
                counter["held"] += int(r["censored"] and not r["latched_low"])
            result["stress_push_states"] = states
    write(DEST / "acceptance.json", result)
    report(result)
    print(
        "formal gates:",
        result["passed"],
        [k for k, v in result["gates"].items() if not v],
    )


if __name__ == "__main__":
    main()
