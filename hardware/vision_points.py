"""Record labelled stationary ball placements using the real wrist vision pipeline."""
import argparse
import curses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hardware.camera import open_camera
from hardware.trim_tray import WRISTS, adjust
from perception.detector import detect
from perception.estimator import EstRunner, load_est

ROOT = Path(__file__).resolve().parents[1]
WRIST = "/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0"
# Viewed from the handle toward the tip: +u right, +w away from the handle.
POINTS = [
    ("center", "扇面几何中心", (0, 0)),
    ("left2", "中心向左 2 cm", (-2, 0)), ("left4", "中心向左 4 cm", (-4, 0)),
    ("right2", "中心向右 2 cm", (2, 0)), ("right4", "中心向右 4 cm", (4, 0)),
    ("far2", "中心向扇尖 2 cm", (0, 2)), ("far4", "中心向扇尖 4 cm", (0, 4)),
    ("near2", "中心向扇柄 2 cm", (0, -2)), ("near4", "中心向扇柄 4 cm", (0, -4)),
    ("empty", "取走球，手离开画面，拍空托盘", None),
]

VALIDATION_POINTS = [
    ("center_repeat", "重新摆放扇面几何中心", (0, 0)),
    ("left_far", "向左 2 cm、向扇尖 2 cm", (-2, 2)),
    ("right_far", "向右 2 cm、向扇尖 2 cm", (2, 2)),
    ("left_near", "向左 2 cm、向扇柄 2 cm", (-2, -2)),
    ("right_near", "向右 2 cm、向扇柄 2 cm", (2, -2)),
]

LEFT_LINE = [
    ("out_0", "1/5 去程 A：从扇面中心正向左量 2 cm（w=0）", (-2, 0)),
    ("out_1", "2/5 去程 B：中心左 2 cm，向柄 1 cm", (-2, -1)),
    ("turn_2", "3/5 折返 C：中心左 2 cm，向柄 2 cm", (-2, -2)),
    ("back_1", "4/5 回程 B：回到中心左 2 cm、向柄 1 cm 的标记", (-2, -1)),
    ("back_0", "5/5 回程 A：回到起始标记（中心左 2 cm，w=0）", (-2, 0)),
]


def fit_affine(reference):
    observations, targets = [], []
    for key, _, target in POINTS:
        if target is None:
            continue
        sample = reference / key / "sample.json"
        summary = json.loads(sample.read_text())["summary"]
        median = np.asarray(summary.get("median_cm"), dtype=float)
        if summary["target_cm"] != list(target) or median.shape != (2,) or not np.isfinite(median).all():
            raise ValueError(f"{sample} 缺少有效的标点或估计坐标。")
        observations.append([*median, 1.0])
        targets.append(target)
    matrix, _, rank, _ = np.linalg.lstsq(observations, targets, rcond=None)
    if rank < 3:
        raise ValueError("参考点无法确定二维仿射变换。")
    return matrix


def report_validation(out, reference, matrix, points=VALIDATION_POINTS):
    report = {"reference": str(reference.resolve()), "transform": "[u_cm, w_cm, 1] @ matrix",
              "matrix": matrix.tolist(), "points": {}}
    errors = []
    for key, label, target in points:
        sample = json.loads((out / key / "sample.json").read_text())
        if sample["summary"]["target_cm"] != list(target):
            raise ValueError(f"{key} 保存的点位与本轮标签不符。")
        rows = sample["samples"]
        seen = [r["uw_cm"] for r in rows if r["seen"]]
        point = {"target_cm": target, "detected": len(seen), "frames": len(rows)}
        report["points"][key] = point
        if not seen:
            print(f"{label}：0/{len(rows)} 帧检出，缺少位置估计。")
            continue
        raw = np.asarray(seen)
        corrected = raw @ matrix[:2] + matrix[2]
        raw_med, corrected_med = (np.median(x, axis=0) for x in (raw, corrected))
        delta = np.array([raw_med, corrected_med]) - target
        errors.append(delta)
        point.update(raw_median_cm=raw_med.tolist(), corrected_median_cm=corrected_med.tolist(),
                     corrected_bias_cm=delta[1].tolist())
        print(f"{label}：{len(seen)}/{len(rows)} 帧检出，校正前 {raw_med.round(2)} → 校正后 {corrected_med.round(2)} cm")
    report["evaluated_points"] = len(errors)
    if errors:
        raw_mae, corrected_mae = np.mean(np.abs(errors), axis=0)
        report.update(raw_axis_mae_cm=raw_mae.tolist(), corrected_axis_mae_cm=corrected_mae.tolist(),
                      max_corrected_distance_cm=float(np.linalg.norm(np.array(errors)[:, 1], axis=1).max()))
        print(f"有效点 {len(errors)}/5，分轴平均绝对误差 {raw_mae.round(2)} → {corrected_mae.round(2)} cm")
    path = out / "validation.json"
    if points == LEFT_LINE:
        path = out / "left-line.json"
        segments = []
        for (first, _, a), (last, _, b) in zip(points, points[1:]):
            start, end = report["points"][first], report["points"][last]
            step = {"from": first, "to": last, "target_delta_w_cm": b[1] - a[1]}
            for field in ("raw_median_cm", "corrected_median_cm"):
                if field in start and field in end:
                    delta = np.subtract(end[field], start[field])
                    step[field.replace("median", "delta")] = delta.tolist()
            segments.append(step)
            if "corrected_delta_cm" in step:
                print(f"{first} → {last}：预期 Δw {b[1]-a[1]:+d} cm，实测 {step['corrected_delta_cm'][1]:+.2f} cm")
        report["segments"] = segments
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)
    print(f"五点验证报告 {path}")


def servo_pose(bus):
    # Five arm joints use LeRobot degrees. The sixth is measured relative to
    # the calibrated closed position, positive toward opening (servo shaft).
    pose = {"t_start": time.monotonic()}
    for register, field in (("Present_Position", "actual_deg"), ("Goal_Position", "goal_deg")):
        raw = bus.sync_read(register, normalize=False, num_retry=2)
        angles = {}
        for joint, ticks in raw.items():
            cal = bus.calibration[joint]
            resolution = bus.model_resolution_table[bus.motors[joint].model]
            delta = ticks - (cal.range_min + cal.range_max) / 2
            if joint == "gripper":
                reversed_drive = bus.apply_drive_mode and cal.drive_mode
                delta = cal.range_max - ticks if reversed_drive else ticks - cal.range_min
            angles[joint] = delta * 360 / (resolution - 1)
        pose[field] = angles
    pose["t_end"] = time.monotonic()
    return pose


def capture(cam, est, bus):
    cap = open_camera(cam)
    frames, rows = [], []
    est.reset()
    try:
        for i in range(45):
            ok, frame = cap.read()
            stamp = time.monotonic()
            if not ok:
                raise RuntimeError("腕部相机读帧失败，请检查连接后重采此点。")
            if i < 15:  # Allow exposure to settle after opening the device.
                continue
            pose = servo_pose(bus)
            rgb = cv2.cvtColor(cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            det = detect(rgb)
            radius = float(det[2])
            det[2] /= 1.1  # Same radius correction as hardware.run_real.
            pos = est.update(det)[:2] * 8
            seen = bool(det[3])
            rows.append(dict(t=stamp, servos=pose, seen=seen, x=float(det[0]), y=float(det[1]), radius_raw=radius,
                             in_start_window=seen and abs(float(det[0]) - 0.2) < 0.25,
                             uw_cm=pos.tolist() if seen else None))
            frames.append(frame)
    finally:
        cap.release()
    return frames, rows


def summarize(rows, target):
    valid = [r["uw_cm"] for r in rows if r["seen"]]
    result = dict(target_cm=target, detected=len(valid), frames=len(rows),
                  in_start_window=sum(r["in_start_window"] for r in rows))
    result["median_actual_deg"] = {
        joint: float(np.median([row["servos"]["actual_deg"][joint] for row in rows]))
        for joint in rows[0]["servos"]["actual_deg"]
    }
    result["last_goal_deg"] = rows[-1]["servos"]["goal_deg"]
    if target is not None and valid:
        median = np.median(valid, axis=0)
        result.update(median_cm=median.tolist(), median_bias_cm=(median - target).tolist(),
                      axis_mae_cm=np.abs(np.array(valid) - target).mean(axis=0).tolist())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cam", default=WRIST)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--id", default="my_follower")
    ap.add_argument("--session", type=Path, help="Existing or new output directory; completed points are skipped")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--left-line", action="store_true", help="固定左 2 cm，沿柄尖方向往返采集五次，使用本机 dry 校正")
    mode.add_argument("--validate-from", type=Path, metavar="NINE_POINT_DIR",
                    help="从九点参考目录拟合校正，再独立采集中心和四个斜向点")
    args = ap.parse_args()
    points = POINTS
    if args.left_line:
        points = LEFT_LINE
        reference = ROOT / "hardware/my_follower_vision.json"
        matrix = np.asarray(json.loads(reference.read_text())["matrix"])
        out = args.session or ROOT / "outputs/vision-points" / ("left-line-" + time.strftime("%Y%m%d-%H%M%S"))
    elif args.validate_from:
        reference = args.validate_from.resolve()
        out = args.session or reference.with_name(reference.name + "-five")
        if out.resolve() == reference:
            ap.error("请为五点验证使用独立的输出目录。")
        try:
            matrix = fit_affine(reference)
        except (OSError, ValueError, KeyError) as exc:
            ap.error(f"读取九点参考数据失败：{exc}")
        points = VALIDATION_POINTS
    else:
        out = args.session or ROOT / "outputs/vision-points" / time.strftime("%Y%m%d-%H%M%S")
    if any(p.parent.name not in {key for key, _, _ in points} for p in out.glob("*/sample.json")):
        ap.error("输出目录内已有其他类型的采样点，请另选目录。")
    out.mkdir(exist_ok=True, parents=True)
    print(f"采样目录 {out}", flush=True)
    if any(not (out / key / "sample.json").exists() for key, _, _ in points):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            ap.error("请在交互终端使用方向键和 Enter。")
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SOFollower

        est = EstRunner(load_est(ROOT / "weights/estimator.pt"))
        robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True,
                                                  disable_torque_on_disconnect=False))
        bus = robot.bus
        bus.connect()
        try:
            if not collect_points(args, out, est, bus, points):
                return
        finally:
            bus.disconnect(disable_torque=False)
    if args.validate_from or args.left_line:
        report_validation(out, reference, matrix, points)
    else:
        print_summary(out)


def collect_points(args, out, est, bus, points=POINTS):
    origin = bus.sync_read("Goal_Position", WRISTS, num_retry=2)
    for key, label, target in points:
        folder = out / key
        report = folder / "sample.json"
        if report.exists():
            continue
        while True:
            ready = curses.wrapper(adjust, bus, sample_label=label + "（从扇柄朝扇尖看）", origin=origin)
            if ready is None:
                return False
            frames, rows = capture(args.cam, est, bus)
            stats = summarize(rows, target)
            print(f"完成 {len(rows)} 帧，检出 {stats['detected']} 帧，进入启动窗口 {stats['in_start_window']} 帧。")
            if "median_cm" in stats:
                print("估计中位数 (u, w) = (%.2f, %.2f) cm" % tuple(stats["median_cm"]))
            print("采样期间舵机实测中位数（°）", {j: round(a, 2) for j, a in stats["median_actual_deg"].items()})
            command = input("确认这段画面符合当前点位，按 Enter 保存；输入 r 重采，q 暂停：").strip().lower()
            if command == "q":
                return False
            if command:
                continue
            # Save only confirmed labels. An interrupted write is retried on resume.
            folder.mkdir(exist_ok=True)
            for i, frame in enumerate(frames):
                if not cv2.imwrite(str(folder / f"{i:02}.png"), frame):
                    raise OSError(f"无法写入 {folder}")
            tmp = report.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(camera=args.cam, arm_id=args.id, port=args.port,
                                           summary=stats, samples=rows), indent=2))
            tmp.replace(report)
            break
    return True


def print_summary(out):
    print("\n点位       检出/总帧   启动窗口   u偏差(cm)   w偏差(cm)")
    for key, label, _ in POINTS:
        s = json.loads((out / key / "sample.json").read_text())["summary"]
        bias = s.get("median_bias_cm")
        print(f"{label:16} {s['detected']:2}/{s['frames']}       {s['in_start_window']:2}       "
              + ("  —" if bias is None else "%+6.2f      %+6.2f" % tuple(bias)))
    print(f"逐帧图像、检测和误差已保存到 {out}")


if __name__ == "__main__":
    main()
