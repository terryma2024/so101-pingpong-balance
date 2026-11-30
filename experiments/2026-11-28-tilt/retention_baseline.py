"""Read-only retention timing at the current held pose, with timestamped two-camera evidence."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import numpy as np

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


class CameraLog:
    """Save each buffered JPEG once, with a timestamp and measurement for every frame."""

    def __init__(self, stream, out, marker, observer, center):
        self.stream, self.out, self.marker = stream, out, marker
        self.observer, self.center = observer, center
        self.last = marker - 10.
        self.segment = None
        self.stack = ExitStack()
        self.last_seen = None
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
            frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            if self.stream.name == "wrist":
                xy = self.observer.observe(frame, det)[0] - self.center
                if elapsed >= 0 and self.first_guard is None and np.linalg.norm(xy) >= BALL_STOP_RADIUS_MM:
                    self.first_guard = elapsed
            else:
                xy = side_ball(frame)
            self.table.write(f"{stamp:.8f},{xy[0]:.5f},{xy[1]:.5f}\n")
            if elapsed >= 0 and np.isfinite(xy).all():
                self.last_seen = elapsed
            if self.last >= self.marker:
                self.max_gap = max(self.max_gap, stamp - self.last)
            self.last, self.xy = stamp, xy
        if self.segment is not None:
            self.video.flush()
            self.table.flush()


def run(bus, out):
    q, bias, limits = held_reference(bus)
    targets = bus.sync_read("Goal_Position", normalize=False, num_retry=2)
    observer = SessionBallObserver(read("silhouette-calibration.json"), read("silhouette-session.json"))
    center = np.asarray(read("nov30-finish-real.json")["center_mm"])
    streams = {name: Stream(name, dev) for name, dev in CAMERAS.items()}
    stop = threading.Event()
    threads = [threading.Thread(target=s.acquire, args=(stop,), daemon=True) for s in streams.values()]
    win = tk.Tk()
    win.title("SO101 扇面留存计时 · 固定持位")
    status = tk.StringVar(value="正在连接相机")
    tk.Label(win, textvariable=status, font=("Sans", 15)).pack()
    picture = tk.Label(win)
    picture.pack()
    tk.Label(win, text="松手、手移开后按 Enter 开始计时。Esc 结束观察。").pack()
    logs = {}
    marker = None
    reason = "观察结束"
    last_health = last_save = 0.
    opened = time.monotonic()

    def mark(event):
        nonlocal marker
        now = time.monotonic()
        if marker is None and all(s.latest and now - s.latest[0] < .35 for s in streams.values()):
            marker = now
            for name, stream in streams.items():
                logs[name] = CameraLog(stream, out, marker, observer, center)
            np.savez(out / "release.npz", marker_host_s=marker, q_deg=q, goal_deg=q+bias,
                     stop_radius_mm=BALL_STOP_RADIUS_MM, center_mm=center)

    def save(finished=False):
        now = time.monotonic()
        result = dict(marker_host_s=marker, observation_s=None if marker is None else now-marker,
                      mode="fixed_hold", state="finished" if finished else ("timing" if logs else "waiting"),
                      outcome=reason if finished else None, stop_radius_mm=BALL_STOP_RADIUS_MM,
                      first_wrist_guard_s=logs["wrist"].first_guard if logs else None,
                      last_detection_s={name: log.last_seen for name, log in logs.items()},
                      max_frame_gap_s={name: log.max_gap for name, log in logs.items()})
        tmp = out / "status.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        tmp.replace(out / "status.json")

    def update():
        nonlocal reason, last_health, last_save
        try:
            now = time.monotonic()
            if now - last_health >= 1:
                check_arm(bus, limits)
                if bus.sync_read("Goal_Position", normalize=False, num_retry=2) != targets:
                    raise RuntimeError("持位指令发生变化")
                if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
                    raise RuntimeError("持位中断")
                last_health = now
            for stream in streams.values():
                if stream.error or (now-opened > 3 and (not stream.latest or now-stream.latest[0] > .5)):
                    raise RuntimeError(f"{stream.name} 相机中断")
            if all(s.latest for s in streams.values()):
                frames = [cv2.resize(streams[k].latest[1], (320, 240)) for k in ("side", "wrist")]
                picture.photo = tk.PhotoImage(data=cv2.imencode(".ppm", np.hstack(frames))[1].tobytes(), format="PPM")
                picture.configure(image=picture.photo)
                if not (out/"ready").exists():
                    (out/"ready").touch()
                if marker is None:
                    status.set("请在中心附近轻放橙球，松手后按 Enter。")
            for log in logs.values():
                log.drain()
            if marker is not None:
                elapsed = time.monotonic()-marker
                status.set(f"固定持位 · 已观察 {elapsed:.1f} 秒")
                if all(elapsed - (log.last_seen or 0.) > 4 for log in logs.values()):
                    reason = "双视角持续未检出，需从录像判定离面"
                    win.quit()
                    return
            if (out/"finish").exists():
                win.quit()
                return
            if now-last_save >= 2:
                save()
                last_save = now
            win.after(100, update)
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
            save(finished=True)
            win.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cfg = json.loads((ROOT.parents[1]/"hardware/my_follower_park.json").read_text())
    bus = SOFollower(SOFollowerRobotConfig(id=cfg["robot_id"], port=cfg["port_by_id"],
                     use_degrees=True, disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        run(bus, args.output)
    finally:
        bus.disconnect(disable_torque=False)
