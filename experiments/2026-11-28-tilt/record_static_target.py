"""Read-only recording of a targeted stationary release on the local fan."""
import argparse
from collections import deque
import json
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import numpy as np

from hardware.init_tray import JOINTS, check_arm
from hardware.release_trial import CAMERAS, Stream, Trial, save_capture
from hardware.run_real import centroid_position, held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig


class Placement:
    def __init__(self, target_mm):
        self.target = np.asarray(target_mm)
        self.points = deque()
        self.previous_stamp = None
        self.last_ready = None
        self.ready = False
        self.origin = None
        self.outside_stamp = None

    def observe(self, stamp, xy):
        if stamp == self.previous_stamp:
            return
        if self.previous_stamp is not None and stamp - self.previous_stamp > .22:
            self.points.clear()
            self.outside_stamp = None
            self.origin = None
        self.previous_stamp = stamp
        if np.isfinite(xy).all() and np.linalg.norm(xy - self.target) <= 2:
            self.points.append((stamp, xy.copy()))
        else:
            self.points.clear()
        while self.points and stamp - self.points[0][0] > .80:
            self.points.popleft()
        self.ready = (len(self.points) >= 6 and stamp - self.points[0][0] >= .50
                      and np.linalg.norm(np.ptp([p for _, p in self.points], axis=0)) <= 2)
        if self.ready:
            self.last_ready = stamp
            self.origin = np.median([p for _, p in self.points], axis=0)
        # Two consecutive fresh detections distinguish departure from centroid jitter.
        # This timestamps visible displacement; the side video timestamps hand separation.
        if (self.origin is not None and stamp-self.last_ready <= 3
                and np.isfinite(xy).all() and np.linalg.norm(xy-self.origin) > 3):
            if self.outside_stamp is not None:
                return self.outside_stamp
            self.outside_stamp = stamp
        else:
            self.outside_stamp = None


def run(reference, prediction, out):
    with np.load(reference) as z:
        h = z['centroid_homography']
        offset = z['centroid_w_offset_cm']
        center = np.median(z['centered_centroid_uw_cm'][z['t'] > z['t'][-1]-1], axis=0)
    request = json.loads(prediction.read_text())
    placement = Placement(request['release_xy_mm'])
    cfg = json.loads(Path('hardware/my_follower_park.json').read_text())
    bus = SOFollower(SOFollowerRobotConfig(id=cfg['robot_id'], port=cfg['port_by_id'],
                     use_degrees=True, disable_torque_on_disconnect=False)).bus
    streams = {name: Stream(name, dev) for name, dev in CAMERAS.items()}
    stop = threading.Event()
    threads = [threading.Thread(target=s.acquire, args=(stop,), daemon=True) for s in streams.values()]
    trial = Trial(changed=time.monotonic(), stationary=True)
    encoders, viewed = [], []
    window = tk.Tk()
    window.title(f"SO101 {request['actual_q_deg'][4]:.2f}° · 定点松手（只读）")
    instruction = tk.Label(window, text='扶住球，将白点移进绿圈。看到「可以松手」后抬手。球滚动会自动标记；球停住可按 Enter。',
                           font=('Sans', 16))
    instruction.pack()
    picture = tk.Label(window)
    picture.pack()
    status = tk.Label(window, text='等待双相机', font=('Sans', 18))
    status.pack()
    clocks = [0., 0.]
    ready_at_enter = []
    marker_source = 'enter'
    errors = []

    def mark(_):
        now = time.monotonic()
        if all(s.latest is not None and now-s.latest[0]<.4 for s in streams.values()):
            if trial.mark(now):
                ready_at_enter.append(placement.last_ready)

    def tick():
        nonlocal marker_source
        now = time.monotonic()
        try:
            if now >= clocks[0]:
                q = bus.sync_read('Present_Position', JOINTS, num_retry=2)
                encoders.append([now, *[q[j] for j in JOINTS]])
                clocks[0] = now+.08
            if now >= clocks[1]:
                check_arm(bus, limits)
                clocks[1] = now+1
            if any(s.error for s in streams.values()):
                raise RuntimeError(str([s.error for s in streams.values() if s.error]))
            if not all(s.latest is not None and now-s.latest[0]<.4 for s in streams.values()):
                placement.points.clear()
                placement.ready = False
                status.configure(text='等待双相机', fg='black')
            else:
                stamp, image, detection = streams['wrist'].latest
                xy = 10*(centroid_position(detection,h)+[0,offset]-center)
                fresh = placement.previous_stamp != stamp
                departure = placement.observe(stamp, xy)
                if departure is not None and trial.mark(departure):
                    marker_source = 'wrist_displacement'
                if fresh:
                    viewed.append([stamp,*xy,int(placement.ready)])
                height, width = image.shape[:2]
                target_uv = np.linalg.solve(h, np.r_[center+placement.target/10-[0,offset],1])
                target = np.rint((target_uv[:2]/target_uv[2]+1)*[width/2,height/2]+2).astype(int)
                frame = image.copy()
                cv2.circle(frame, tuple(target), 8, (0,255,0), 2)
                message = '等待球'
                if np.isfinite(xy).all():
                    point = np.rint((detection[:2]+1)*[width/2,height/2]+2).astype(int)
                    cv2.circle(frame, tuple(point), 3, (255,255,255), -1)
                    dist = placement.target-xy
                    if placement.ready:
                        message = '可以松手'
                    elif np.linalg.norm(dist)<=2:
                        message = '保持位置半秒'
                    else:
                        message = (f'向{"右" if dist[0]>=0 else "左"} {abs(dist[0]):.1f} mm，'
                                   f'向{"尖" if dist[1]>=0 else "柄"} {abs(dist[1]):.1f} mm')
                if trial.marked is not None:
                    message = '已标记，继续录像 8 秒'
                status.configure(text=message, fg='#08763b' if placement.ready else 'black')
                # Enlarge the actual target region, including the finger and detected centre.
                u,v = target
                crop = frame[max(0,v-90):v+90,max(0,u-160):u+160]
                zoom = cv2.resize(crop,(640,360))
                picture.photo=tk.PhotoImage(data=cv2.imencode('.ppm',zoom)[1].tobytes(),format='PPM')
                picture.configure(image=picture.photo)
                if trial.marked is not None and min(s.latest[0] for s in streams.values())>=trial.marked+8:
                    window.quit()
                    return
        except Exception as exc:
            errors.append(str(exc))
            window.quit()
            return
        window.after(30,tick)

    window.bind('<Return>',mark)
    window.bind('<KP_Enter>',mark)
    window.bind('<Escape>',lambda _: window.quit())
    out.mkdir(exist_ok=False)
    bus.connect()
    try:
        _, _, limits = held_reference(bus)
        for thread in threads:
            thread.start()
        window.after(40,tick)
        window.mainloop()
    finally:
        stop.set()
        for thread in threads:
            if thread.is_alive():
                thread.join(2)
        bus.disconnect(False)
        window.destroy()
        a = np.array(encoders).reshape(-1,1+len(JOINTS))
        np.savez_compressed(out/'encoders.npz',host_s=a[:,0],q_deg=a[:,1:],joint_names=JOINTS)
        np.savez_compressed(out/'placement.npz',samples=np.array(viewed).reshape(-1,4),
                            last_ready_at_enter=np.nan if not ready_at_enter or ready_at_enter[0] is None else ready_at_enter[0])
    if trial.marked is None:
        save_capture(out,streams,trial,reference,marker_source='unmarked')
    if errors:
        raise RuntimeError(errors[0])
    if trial.marked is not None and all(s.latest[0]>=trial.marked+8 for s in streams.values()):
        trial.changed=max(trial.changed,trial.marked-45)
        save_capture(out,streams,trial,reference,marker_source=marker_source)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('reference','prediction','out'):
        ap.add_argument('--'+key,required=True,type=Path)
    args=ap.parse_args()
    run(args.reference,args.prediction,args.out)
