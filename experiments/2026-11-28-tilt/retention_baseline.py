"""Time ball retention under fixed hold or wrist braking, with timestamped two-camera evidence."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import numpy as np

from continuous_hil import held_wrist_start
from retention_live import AXES, LiveBrake
from side_ball import side_ball
from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS, Stream
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from sim.fan_tray import BALL_STOP_RADIUS_MM
from wrist_silhouette import SessionBallObserver

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def measured_ball(name, jpg, det, observer, center):
    frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    return observer.observe(frame, det)[0] - center if name == "wrist" else side_ball(frame)


class CameraLog:
    """Save each buffered JPEG once, with a timestamp and measurement for every frame."""

    def __init__(self, stream, out, marker, observer, center, precomputed=None):
        self.stream, self.out, self.marker = stream, out, marker
        self.observer, self.center = observer, center
        self.precomputed = {} if precomputed is None else precomputed
        self.last = marker - 10.
        self.segment = None
        self.stack = ExitStack()
        self.last_seen = None
        self.samples = []
        self.first_missing = None
        self.first_guard = None
        self.max_gap = 0.
        self.xy = None

    def drain(self):
        for stamp, jpg, det in self.stream.snapshot(self.last):
            if stamp <= self.last:
                continue
            elapsed = stamp - self.marker
            segment = max(0, int(elapsed // 30))
            if self.segment != segment:
                self.stack.close()
                prefix = self.out / f"{self.stream.name}-{segment:04d}"
                self.video = self.stack.enter_context(prefix.with_suffix(".mjpg").open("xb"))
                self.table = self.stack.enter_context(prefix.with_suffix(".csv").open("x"))
                self.table.write("host_s,x,y\n")
                self.segment = segment
            self.video.write(jpg.tobytes())
            xy = self.precomputed.pop(stamp, None)
            if xy is None:
                xy = measured_ball(self.stream.name, jpg, det, self.observer, self.center)
            if (self.stream.name == "wrist" and elapsed >= 0 and self.first_guard is None
                    and np.linalg.norm(xy) >= BALL_STOP_RADIUS_MM):
                self.first_guard = elapsed
            self.table.write(f"{stamp:.8f},{xy[0]:.5f},{xy[1]:.5f}\n")
            if elapsed >= 0:
                if np.isfinite(xy).all():
                    self.last_seen = elapsed
                    if self.stream.name == "wrist":
                        self.samples = [s for s in self.samples if s[0] >= stamp-.24]
                        self.samples.append((stamp, xy))
                elif self.first_missing is None:
                    self.first_missing = elapsed
            if self.last >= self.marker:
                self.max_gap = max(self.max_gap, stamp - self.last)
            self.last, self.xy = stamp, xy
        if self.segment is not None:
            self.video.flush()
            self.table.flush()


def run(bus, out, mode="fixed"):
    active = mode == "brake"
    label = "速度反馈制动" if active else "固定持位"
    if active:
        q, bias, limits, _, hold_counts = held_wrist_start(bus)
        for axis, lo, hi in zip(AXES, [2076, 2314], [2106, 2354], strict=True):
            cal = bus.calibration[axis]
            if not cal.range_min <= lo < hi <= cal.range_max:
                raise ValueError(f"{axis} 目标超过校准范围")
    else:
        q, bias, limits = held_reference(bus)
    targets = bus.sync_read("Goal_Position", normalize=False, num_retry=2)
    observer = SessionBallObserver(read("silhouette-calibration.json"), read("silhouette-session.json"))
    center = np.asarray(read("nov30-finish-real.json")["center_mm"])
    streams = {name: Stream(name, dev) for name, dev in CAMERAS.items()}
    precomputed = {name: {} for name in streams}
    stop = threading.Event()
    threads = [threading.Thread(target=s.acquire, args=(stop,), daemon=True) for s in streams.values()]
    win = tk.Tk()
    win.title(f"SO101 扇面留存计时 · {label}")
    status = tk.StringVar(value="正在连接相机")
    tk.Label(win, textvariable=status, font=("Sans", 15)).pack()
    picture = tk.Label(win)
    picture.pack()
    instruction = "松手、手移开后按 Enter 启用腕部制动。Esc 停止。" if active else "松手、手移开后按 Enter 开始计时。Esc 结束观察。"
    tk.Label(win, text=instruction).pack()
    logs = {}
    marker = None
    brake = None
    motor_log = None
    reason = "观察结束"
    last_health = last_save = last_preview = 0.
    opened = time.monotonic()

    def mark(event):
        nonlocal marker, brake, motor_log, reason
        now = time.monotonic()
        if marker is None and all(s.latest and now - s.latest[0] < .35 for s in streams.values()):
            if active:
                try:
                    live_q, live_bias, _, live_start, live_hold = held_wrist_start(bus)
                    if not np.array_equal(live_hold, hold_counts):
                        raise RuntimeError("放球后持位目标变化")
                    motor_log = (out / "wrists.csv").open("x", buffering=1)
                    brake = LiveBrake(live_start, live_hold, motor_log)
                except (Exception, SystemExit) as exc:
                    reason = str(exc)
                    win.quit()
                    return
            else:
                live_q, live_bias = q, bias
            marker = now
            for name, stream in streams.items():
                logs[name] = CameraLog(stream, out, marker, observer, center, precomputed[name])
            np.savez(out / "release.npz", marker_host_s=marker, q_deg=live_q, goal_deg=live_q+live_bias, mode=mode,
                     stop_radius_mm=BALL_STOP_RADIUS_MM, center_mm=center)

    def save(finished=False):
        now = time.monotonic()
        result = dict(marker_host_s=marker, observation_s=None if marker is None else now-marker,
                      mode="velocity_brake" if active else "fixed_hold",
                      control_stop=brake.stopped if brake else None,
                      control_stop_host_s=brake.first_stop_host_s if brake else None,
                      command_changes=brake.changes if brake else 0, state="finished" if finished else ("timing" if logs else "waiting"),
                      outcome=reason if finished else None, stop_radius_mm=BALL_STOP_RADIUS_MM,
                      first_wrist_guard_s=logs["wrist"].first_guard if logs else None,
                      last_detection_s={name: log.last_seen for name, log in logs.items()},
                      max_frame_gap_s={name: log.max_gap for name, log in logs.items()})
        tmp = out / "status.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        tmp.replace(out / "status.json")

    def update():
        nonlocal reason, last_health, last_save, last_preview
        try:
            now = time.monotonic()
            if (out/"finish").exists():
                win.quit()
                return
            if now - last_health >= 1:
                check_arm(bus, limits)
                expected = targets.copy()
                if brake:
                    expected.update(zip(AXES, brake.expected, strict=True))
                if bus.sync_read("Goal_Position", normalize=False, num_retry=2) != expected:
                    raise RuntimeError("持位指令发生变化")
                if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
                    raise RuntimeError("持位中断")
                last_health = now
            for stream in streams.values():
                if stream.error or (now-opened > 3 and (not stream.latest or now-stream.latest[0] > .5)):
                    raise RuntimeError(f"{stream.name} 相机中断")
            if now-last_preview >= .10 and all(s.latest for s in streams.values()):
                last_preview = now
                frames = [cv2.resize(streams[k].latest[1], (320, 240)) for k in ("side", "wrist")]
                picture.photo = tk.PhotoImage(data=cv2.imencode(".ppm", np.hstack(frames))[1].tobytes(), format="PPM")
                picture.configure(image=picture.photo)
                if not (out/"ready").exists():
                    (out/"ready").touch()
                if marker is None:
                    status.set("请在中心附近轻放橙球，松手后按 Enter。")
            if active and marker is None:
                # Prepare the ten-second video prefix while waiting so decoding it cannot delay braking.
                for name, stream in streams.items():
                    cache = {t: v for t, v in precomputed[name].items() if t >= now-10.}
                    for stamp, jpg, det in stream.snapshot(max(cache, default=now-10.)):
                        if stamp not in cache:
                            cache[stamp] = measured_ball(name, jpg, det, observer, center)
                    precomputed[name] = cache
            for log in logs.values():
                log.drain()
            if marker is not None:
                elapsed = time.monotonic()-marker
                if brake:
                    brake.step(bus, limits, marker, logs["wrist"], logs["side"], time.monotonic())
                current = brake.stopped+" · 持位录像" if brake and brake.stopped else label
                status.set(f"{current} · 已观察 {elapsed:.1f} 秒")
                if all(elapsed - (log.last_seen or 0.) > 4 for log in logs.values()):
                    reason = "双视角持续未检出，需从录像判定离面"
                    win.quit()
                    return
            if now-last_save >= 2:
                save()
                last_save = now
            wait_ms = max(1, int(np.ceil(1000*(now+1/30-time.monotonic())))) if brake else 100
            win.after(wait_ms, update)
        except (Exception, SystemExit) as exc:
            reason = str(exc)
            win.quit()

    win.bind("<Return>", mark)
    win.bind("<KP_Enter>", mark)
    win.bind("<Escape>", lambda _: win.quit())
    win.protocol("WM_DELETE_WINDOW", win.quit)
    try:
        for thread in threads:
            thread.start()
        win.after(100, update)
        win.mainloop()
    finally:
        stop.set()
        for thread in threads:
            thread.join(2)
        try:
            for log in logs.values():
                log.drain()
        finally:
            for log in logs.values():
                log.stack.close()
            if motor_log is not None:
                motor_log.close()
            save(finished=True)
            win.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("fixed", "brake"), default="fixed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cfg = json.loads((ROOT.parents[1]/"hardware/my_follower_park.json").read_text())
    bus = SOFollower(SOFollowerRobotConfig(id=cfg["robot_id"], port=cfg["port_by_id"],
                     use_degrees=True, disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        run(bus, args.output, args.mode)
    finally:
        bus.disconnect(disable_torque=False)
