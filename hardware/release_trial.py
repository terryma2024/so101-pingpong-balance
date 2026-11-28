"""Record a side/wrist camera push trial with operator-controlled wrist leveling."""
import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import numpy as np

from hardware.camera import open_camera
from hardware.pose_guide import JOINTS
from hardware.run_real import LOCAL_VISION, ROOT, centroid_position, held_reference
from hardware.trim_tray import PITCH, ROLL, WRISTS, WristTrim
from perception.detector import detect
from perception.estimator import EstRunner, load_est

ARROWS = {"Up": (PITCH, -1), "Down": (PITCH, 1), "Left": (ROLL, 1), "Right": (ROLL, -1)}
CAMERAS = {
    "wrist": "/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0",
    "side": "/dev/v4l/by-id/usb-icSpring_icspring_camera_202404160005-video-index0",
}


@dataclass
class Trial:
    changed: float = 0.
    center: np.ndarray | None = None
    marked: float | None = None
    stationary: bool = False

    def trimmed(self, when):
        self.changed = when
        self.center = None

    def confirm(self, when, center):
        self.center = center
        self.changed = when

    def mark(self, when):
        if (self.center is None and not self.stationary) or self.marked is not None:
            return False
        self.marked = when
        return True


def center_samples(rows, now, changed, homography):
    """Use distinct camera frames from a stationary second after the last adjustment."""
    rows = [r for r in rows if r[0] >= max(changed, now - 1.3)]
    times = np.array([r[0] for r in rows])
    if len(rows) < 5 or times[-1] - times[0] < 1 or now - times[-1] > .25 or np.max(np.diff(times)) > .35:
        raise ValueError("请等球停稳，保持双相机画面通畅，再按 C。")
    det = np.stack([r[2] for r in rows])
    cm = np.array([centroid_position(d, homography) for d in det])
    if not np.isfinite(cm).all() or np.any(np.ptp(cm, axis=0) > .3):
        raise ValueError("最近一秒球心丢失或波动超过 3 mm，请重新放稳再按 C。")
    return times, det, cm


class Stream:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        self.rows = deque()
        self.latest = None
        self.lock = threading.Lock()
        self.error = None

    def acquire(self, stop):
        cap = None
        try:
            cap = open_camera(self.device)
            while not stop.is_set():
                ok, image = cap.read()
                if not ok:
                    raise OSError("相机读帧失败")
                stamp = time.monotonic()
                det = None
                if self.name == "wrist":
                    small = cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA)
                    det = detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                    det[2] /= 1.1
                ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
                if not ok:
                    raise OSError("相机帧编码失败")
                with self.lock:
                    self.rows.append((stamp, jpg, det))
                    while self.rows[0][0] < stamp - 60:
                        self.rows.popleft()
                    self.latest = (stamp, image, det)
        except (Exception, SystemExit) as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def snapshot(self, since):
        with self.lock:
            return [r for r in self.rows if r[0] >= since]


def save_capture(out, streams, trial, reference, *, marker_source="enter"):
    data = {}
    placement_only = marker_source == "unmarked"
    if placement_only != (trial.marked is None):
        raise ValueError("录像标记与试验状态不符。")
    snapshots = {name: stream.snapshot(trial.changed - 1.3) for name, stream in streams.items()}
    if placement_only and any(len(rows) < 2 for rows in snapshots.values()):
        return
    for name, rows in snapshots.items():
        ts = np.array([r[0] for r in rows])
        if len(ts) < 2 or (not placement_only and (ts[0] > trial.marked or ts[-1] < trial.marked + 2)):
            raise RuntimeError(f"{name} 录像缺少松手标记前后的画面。")
        data[name + "_host_s"] = ts
        if name == "wrist":
            data["det"] = np.stack([r[2] for r in rows])
        fps = (len(ts) - 1) / (ts[-1] - ts[0])
        _, frame, _ = streams[name].latest
        writer = cv2.VideoWriter(str(out / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (frame.shape[1], frame.shape[0]))
        if not writer.isOpened():
            raise OSError(f"{name} 无法保存录像")
        try:
            for _, jpg, _ in rows:
                writer.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
        finally:
            writer.release()
    if marker_source == "enter":
        data["manual_done_host_s"] = trial.marked
    if not placement_only:
        data["marker_host_s"] = trial.marked
    mode = "placement" if placement_only else ("stationary" if trial.stationary else "push")
    np.savez(out / "capture.npz", reference=str(reference.resolve()), marker_source=marker_source,
             trial_mode=mode, **data)
    print("已保存双相机录像。", out, flush=True)


def run(bus, streams, out, cal, estimator, stationary=False):
    trim = WristTrim(bus)
    trial = Trial(changed=time.monotonic(), stationary=stationary)
    after_mark_s = 5 if stationary else 2
    h = np.array(cal["centroid_homography"])
    offset = float(cal["centroid_w_offset_cm"])
    matrix = np.array(cal["matrix"])
    reference = None
    win = tk.Tk()
    win.title("SO101 中心静止松手（只读）" if stationary else "SO101 轻推录像与扇面微调")
    status = tk.StringVar(value="正在连接双相机")
    reading = tk.StringVar()
    tk.Label(win, textvariable=status, font=("Sans", 14), wraplength=650).pack()
    picture = tk.Label(win)
    picture.pack()
    tk.Label(win, textvariable=reading).pack()
    if stationary:
        ready_text = "空托量高后移开尺。把球扶在中心，轻轻抬手松开，随即按 Enter。"
        tk.Label(win, text="保持同一姿态　松手后录 5 秒　Esc 取消").pack()
    else:
        ready_text = "可用方向键微调。球在中心停稳后按 C。"
        tk.Label(win, text="↑ 抬扇尖　↓ 降扇尖　← 降左缘　→ 降右缘　每次 1°").pack()
        tk.Label(win, text="球在中心停稳后按 C　轻推并松手后按 Enter 保存　Esc 退出").pack()
    stop = threading.Event()
    threads = [threading.Thread(target=s.acquire, args=(stop,), daemon=True) for s in streams.values()]
    fault = None
    next_health = 0.
    measured = {}
    keys_down = set()
    released = {}
    completed = False

    def record(action):
        nonlocal measured
        measured = bus.sync_read("Present_Position", JOINTS, num_retry=2)
        goals = bus.sync_read("Goal_Position", JOINTS, num_retry=2)
        with (out / "events.jsonl").open("a") as f:
            print(json.dumps(dict(host_s=time.monotonic(), action=action, measured_deg=measured,
                                  goal_deg=goals)), file=f)

    def fresh():
        now = time.monotonic()
        return all(s.latest is not None and now - s.latest[0] < .8 and s.error is None for s in streams.values())

    def on_press(event):
        nonlocal reference, fault
        key = event.keysym.lower()
        if key in released:
            win.after_cancel(released.pop(key))
        if key in keys_down or fault or trial.marked is not None or not fresh():
            return
        keys_down.add(key)
        try:
            if stationary and key not in ("return", "kp_enter"):
                return
            if event.keysym in ARROWS:
                if trim.step(*ARROWS[event.keysym]):
                    trial.trimmed(time.monotonic())
                    reference = None
                    record(event.keysym)
                    status.set("已微调。把球放回中心，停稳后按 C。")
                else:
                    status.set("已到腕部微调行程限制。")
            elif key == "c":
                home, bias, _ = held_reference(bus)
                now = time.monotonic()
                rows = streams["wrist"].snapshot(now - 1.3)
                ts, det, xy = center_samples(rows, now, trial.changed, h)
                centered = xy + [0., offset]
                estimator.reset()
                raw_cm = np.array([estimator.update(d)[:2] * 8 for d in det])
                corrected = raw_cm @ matrix[:2] + matrix[2]
                t = ts - ts[0]
                path = out / f"center-{time.monotonic_ns()}.npz"
                np.savez(path, t=t, det=det, corrected_uw_cm=corrected, vision_matrix=matrix,
                         centered_centroid_uw_cm=centered, centroid_homography=h,
                         centroid_w_offset_cm=offset, marker_times_s=t[-1:], frame_host_s=ts,
                         home_deg=home, hold_goal_deg=home + bias, joint_names=JOINTS)
                record("center")
                reference = path
                trial.confirm(now, np.median(centered[t > t[-1] - 1], axis=0))
                status.set("中心已记录。向扇尖轻推约 1 cm，松手后按 Enter。")
            elif key in ("return", "kp_enter"):
                when = time.monotonic()
                if stationary:
                    home, bias, _ = held_reference(bus)
                    reference = out / "release-pose.npz"
                    np.savez(reference, home_deg=home, hold_goal_deg=home + bias, joint_names=JOINTS,
                             centroid_homography=h, centroid_w_offset_cm=offset)
                    record("stationary-release-marker")
                if trial.mark(when):
                    status.set(f"已标记，继续录像 {after_mark_s} 秒。")
                else:
                    status.set("先把球放在中心，停稳后按 C。")
        except ValueError as exc:
            status.set(str(exc))
        except (Exception, SystemExit) as exc:
            fault = str(exc)
            status.set(fault)

    def on_release(event):
        # X11 auto-repeat emits release/press pairs without a real key lift.
        key = event.keysym.lower()
        def clear():
            released.pop(key, None)
            keys_down.discard(key)
        released[key] = win.after_idle(clear)

    def show():
        nonlocal next_health, measured, fault, completed
        now = time.monotonic()
        if not fault and now >= next_health:
            try:
                trim.check_hold()
                measured = bus.sync_read("Present_Position", WRISTS, num_retry=2)
            except (Exception, SystemExit) as exc:
                fault = str(exc)
                print(fault, flush=True)
            next_health = now + 1
        camera_errors = [f"{s.name} {s.error}" for s in streams.values() if s.error]
        if fault or camera_errors:
            status.set(fault or "，".join(camera_errors))
        if fresh():
            frames = [cv2.resize(streams[n].latest[1], (320, 240)) for n in ("side", "wrist")]
            ppm = cv2.imencode(".ppm", np.hstack(frames))[1]
            picture.image = tk.PhotoImage(data=ppm.tobytes(), format="PPM")
            picture.configure(image=picture.image)
            ready = out / "ready"
            if not ready.exists() and not fault:
                if stationary:
                    record("stationary-ready")
                ready.touch()
                status.set(ready_text)
            pos = centroid_position(streams["wrist"].latest[2], h) + [0., offset]
            axes = "　".join(f"{j} 目标 {trim.goals[j]:.2f}° 实测 {measured.get(j, float('nan')):.2f}°" for j in WRISTS)
            if trial.center is not None and np.isfinite(pos).all():
                u, w = (pos - trial.center) * 10
                axes += f"　向右 {u:+.1f} mm　向扇尖 {w:+.1f} mm"
            reading.set(axes)
            if trial.marked is not None and all(s.latest[0] >= trial.marked + after_mark_s for s in streams.values()):
                completed = True
                win.quit()
                return
        else:
            reading.set("等待双相机实时画面")
        win.after(100, show)

    win.bind("<KeyPress>", on_press)
    win.bind("<KeyRelease>", on_release)
    def cancel(event=None):
        if trial.marked is None or not fresh():
            win.quit()
    win.bind("<Escape>", cancel)
    win.protocol("WM_DELETE_WINDOW", cancel)
    try:
        for thread in threads:
            thread.start()
        win.after(50, show)
        win.mainloop()
    finally:
        stop.set()
        for thread in threads:
            thread.join(3)
        win.destroy()
    if completed:
        save_capture(out, streams, trial, reference)


def main():
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True, type=Path)
    p.add_argument("--stationary", action="store_true", help="record release from rest at the held pose, with motor writes disabled")
    p.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00")
    p.add_argument("--id", default="my_follower")
    p.add_argument("--side", default=CAMERAS["side"])
    p.add_argument("--wrist", default=CAMERAS["wrist"])
    args = p.parse_args()
    prefix = "release-stationary" if args.stationary else "release-trim"
    out = args.session / datetime.now().strftime(prefix + "-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    cal = json.loads(LOCAL_VISION.read_text())
    estimator = None if args.stationary else EstRunner(load_est(str(ROOT / "weights/estimator.pt")))
    streams = {name: Stream(name, getattr(args, name)) for name in CAMERAS}
    bus = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True,
                                            disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        run(bus, streams, out, cal, estimator, stationary=args.stationary)
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
