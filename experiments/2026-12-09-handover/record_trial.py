"""Record the independent side view while the operator runs a single five-axis trial."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from hardware.camera import open_camera
from hardware.release_trial import CAMERAS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("controller", type=Path)
    p.add_argument("zero", type=Path)
    p.add_argument("--seconds", type=float, default=90.)
    p.add_argument("--wait-for-operator", action="store_true")
    p.add_argument("--servo-play", type=Path)
    p.add_argument("--servo-register-limit", type=float)
    p.add_argument("--sphere-camera", type=Path)
    p.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=False)
    cap = open_camera(CAMERAS["side"])
    side = a.folder / "side.mjpg"
    done = threading.Event()
    timestamps = []
    errors = []
    def record():
        try:
            with side.open("wb") as f:
                while not done.is_set():
                    ok, frame = cap.read()
                    stamp = time.monotonic()
                    if not ok:
                        raise OSError("侧相机丢帧")
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
                    if not ok:
                        raise OSError("侧相机编码失败")
                    f.write(jpg)
                    timestamps.append(stamp)
        except Exception as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=record)
    thread.start()
    cmd = [sys.executable, "-u", "-m", "hardware.run_real", "--from-current", "--id", "my_follower",
           "--controller", str(a.controller), "--physical-zero", str(a.zero), "--centroid-ppo",
           "--port", a.port, "--cam", CAMERAS["wrist"], "--max-dev", "3",
           "--lost", "4" if a.sphere_camera else "1", "--observe-after", "3", "--record", str(a.seconds+3),
           "--seconds", str(a.seconds), "--mark-push"]
    if a.sphere_camera:
        cmd.extend(["--sphere-camera", str(a.sphere_camera)])
    if a.servo_play:
        cmd.extend(["--servo-play",str(a.servo_play)])
    if a.servo_register_limit is not None:
        cmd.extend(["--servo-register-limit", str(a.servo_register_limit)])
    try:
        until = time.monotonic()+4
        while len(timestamps) < 3 and time.monotonic()<until and not errors:
            time.sleep(.02)
        if len(timestamps)<3:
            raise RuntimeError("侧相机没有连续返回三帧")
        (a.folder/"command.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=2))
        if a.wait_for_operator:
            input("侧相机已开始录像。球在实物中心停稳、手已移开时，请按 Enter 启动五轴接管。")
        result = subprocess.run(cmd)
    finally:
        done.set()
        thread.join(3)
        cap.release()
        np.save(a.folder/"side_host_s.npy", timestamps)
    if errors:
        print("侧视录像:", errors, flush=True)
    if len(timestamps)>1:
        # Pace the viewing copy at the measured capture rate. Per-frame times
        # saved alongside it remain authoritative for physical measurements.
        fps=(len(timestamps)-1)/(timestamps[-1]-timestamps[0])
        subprocess.run(["ffmpeg","-loglevel","error","-r",str(fps),"-f","image2pipe","-c:v","mjpeg",
                        "-i",str(side),"-c:v","libx264","-crf","20","-preset","veryfast","-pix_fmt",
                        "yuv420p",str(a.folder/"side.mp4")],check=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
