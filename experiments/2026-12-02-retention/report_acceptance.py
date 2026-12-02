"""Render the frozen first-round acceptance report from paired metrics and observed releases."""

import argparse
import json
from pathlib import Path


def report(directory):
    data = json.loads((directory / "acceptance.json").read_text())
    stress = json.loads((directory / "stress.json").read_text())
    short, long = data["metrics60"], data["metrics300"]
    primary = data["primary"]
    groups = {
        "nominal": "常规",
        "repeatability": "重复定位误差",
        "warp": "扇面不平",
        "slippery": "低摩擦",
        "combined": "联合困难",
    }
    out = [
        "# SO101 留球策略第一轮 MuJoCo 验收",
        "",
        (
            "冻结候选为 PPO 种子 1 第 450 次更新。"
            "在 2,000 个独立释放上与固定持位、速度制动规则逐一配对，三者均观察至 300 秒或实际滚落。"
            "另外两个独立训练种子在同样释放上观察至 60 秒。40 mm 触线只锁存腕目标，之后仍计时至实际离面。"
        ),
        "",
    ]
    failed = [k for k, v in data["gates"].items() if not v]
    overall = {
        p: sum(cell[p]["rmst"] for cell in long.values()) / len(long)
        for p in ("fixed", "rule", primary)
    }
    out += [
        "**首轮未通过正式验收。**" if failed else "**首轮通过统计门槛。**",
        "",
        (
            f"十格等权、每次最多观察 300 秒时，冻结 PPO 平均留球 {overall[primary]:.2f} 秒，"
            f"固定持位为 {overall['fixed']:.2f} 秒，速度制动规则为 {overall['rule']:.2f} 秒。"
        ),
        "",
        "| 工况 | 释放 | 固定持位满 60 s | 速度规则满 60 s | PPO 满 60 s（95% 区间） | PPO 最差一成均值 | PPO 300 s 封顶均值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, title in groups.items():
        for moving, verb in (("rest", "静放"), ("moving", "带初速")):
            k = f"{name}/{moving}"
            cell = short[k]
            a = cell[primary]
            low, hi = a["rate_ci"]
            out.append(
                f"| {title} | {verb} | {cell['fixed']['survived']}/200 | {cell['rule']['survived']}/200 | "
                f"{a['survived']}/200（{low:.0%}–{hi:.0%}） | {a['worst_decile_s']:.2f} s | {long[k][primary]['rmst']:.1f} s |"
            )
    out += [
        "",
        "## 相同释放上的收益",
        "",
        "| 汇总量 | 对照 | PPO 减去对照 | 95% 配对区间 |",
        "| --- | --- | ---: | ---: |",
    ]
    for key, measure in (
        ("differences60", "五个带初速组等权，60 s 封顶均值"),
        ("differences300", "全部十格等权，300 s 封顶均值"),
    ):
        for ref, label in (("fixed", "固定持位"), ("rule", "速度规则")):
            d = data[key][ref]
            lo, hi = d["ci95"]
            out.append(
                f"| {measure} | {label} | {d['estimate']:+.2f} s | [{lo:+.2f}, {hi:+.2f}] s |"
            )
    out += [
        "",
        "## 在不同训练种子上复现",
        "",
        "| 释放 | 主种子 | 种子 2 | 种子 3 | 每格通过线 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("slippery", "combined"):
        for mode, verb in (("rest", "静放"), ("moving", "带初速")):
            cell = short[f"{name}/{mode}"]
            vals = " | ".join(
                f"{cell[p]['survived']}/200" for p in (primary, "ppo-s2", "ppo-s3")
            )
            out.append(f"| {groups[name]}、{verb} | {vals} | 160/200 |")
    covered = data["five_controller_coverage"]["combined/moving"]["any_retained_60"]
    out += [
        "",
        "联合困难且带初速的 200 次释放中，四种曲面各有 50 次。下表按预设曲面分组，列出留满 60 秒的次数。",
        "",
        "| 曲面 | 固定持位 | 速度规则 | PPO |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, title in (
        ("left-low", "实测剖面，左侧低（留出）"),
        ("tip-low", "实测剖面，扇尖低"),
        ("right-low", "实测剖面，右侧低"),
        ("synthetic", "仅合成弯曲"),
    ):
        profile = data["combined_moving_by_profile"][name]
        counts = " | ".join(
            f"{profile[p]['survived']}/{profile[p]['n']}"
            for p in ("fixed", "rule", primary)
        )
        out.append(f"| {title} | {counts} |")
    out += [
        "",
        (
            f"在联合困难带初速的 200 次释放中，有 {covered} 次至少一条已测策略能留满 60 秒。"
            "这个数把三份 PPO、固定持位和速度规则放在一起，事后逐例选优，用来判断只切换现有策略还有多少改善空间。"
        ),
        "",
        "## 压力测试与适用范围",
        "",
        (
            "另有 240 个配对场景使用局部滑区，其中一半预定在第 20 秒轻推，另一半使用较慢腕部响应。"
            "下表的推后平均时长以实际在推前停稳的子集计算。各策略能活到第 20 秒的样本不同，因此该列用于描述条件结果。"
        ),
        "",
        "| 策略 | 轻推前已掉球 | 推前停稳 | 推后又留满 40 s | 推后平均时长，上限 40 s | 慢腕组满 60 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, label in (("fixed", "固定持位"), ("rule", "速度规则"), (primary, "PPO")):
        s = stress[p]
        q = s["stationary"]
        out.append(
            f"| {label} | {s['fell_before_push']['n']}/120 | {q['n']}/120 | {q['retained_60']}/{q['n']} | "
            f"{q['mean_seconds_after_push_capped_at_40']:.2f} s | {s['slow_motor']['retained_60']}/120 |"
        )
    out += [
        "",
        (
            "原九组接触参数能复演公开静放，但回放两段真实制动的编码器轨迹时，实球移动约 43 mm，"
            "模拟球移动不到 0.3 mm。另有四组易起滚参数能再现大行程后向左起动，但无法解释另两段中心静放。"
            "这些数据限定了仿真结论向实物外推的范围。[三段实测腕部轨迹及后续训练](../feedback-protocol.md)"
        ),
        "",
        (
            "[逐项阈值、配对差值和二项区间](acceptance.json) · [留存曲线](survival.png) · "
            "[扇面轨迹图](ball-paths.png) · [典型成功与失败轨迹索引](trajectories.json) · [逐回合记录](formal300.jsonl.gz) · [冻结清单](formal300.manifest.json.gz)"
        ),
    ]
    (directory / "README.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
