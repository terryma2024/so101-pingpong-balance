"""Measure a small wrist or elbow step and its return, starting from a held SO-101 tray."""
import argparse
import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.camera import open_camera
from hardware.init_tray import check_arm
from hardware.measure_latency import cross

clock = time.perf_counter


def start_camera(stack, cam):
    cap = open_camera(cam)
    stack.callback(cap.release)
    samples = []
    stop = threading.Event()

    def grab():
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            samples.append((clock(), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))

    thread = threading.Thread(target=grab, daemon=True)
    thread.start()
    stack.callback(thread.join, 2)
    stack.callback(stop.set)
    return samples


def image_response(samples, command, returned, folder, name):
    times = np.array([t for t, _ in samples])
    before = np.flatnonzero(times < command)
    after = np.flatnonzero((times > command + .7) & (times < returned))
    if not len(before) or not len(after):
        return None
    # Camera auto-exposure at startup is outside the stationary baseline.
    stay = (times >= command - .6) & (times < returned)
    baseline = samples[before[-1]][1]
    endpoint = samples[after[len(after)//2]][1]
    for label, frame in [('before', baseline), ('step', endpoint), ('return', samples[-1][1])]:
        if not cv2.imwrite(str(folder / f'{name}-{label}.png'), frame):
            raise OSError('image write failed')
    # Global image difference, as in measure_latency; retain the curve for inspection.
    small = np.array([cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA) for _, frame in samples])
    ref = np.median(small[before[-5:]], axis=0)
    signal = np.abs(small-ref).mean(axis=(1, 2))
    np.savez(folder / f'{name}.npz', t=times-command, difference=signal)
    return dict(fps=float(1/np.median(np.diff(times))),
                response_ms=[v*1000 if v is not None else None for v in cross(times[stay], signal[stay], command)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('joint', choices=['wrist_flex', 'wrist_roll', 'elbow_flex'])
    ap.add_argument('--delta', required=True, type=float, help='signed goal step in degrees, up to 2')
    ap.add_argument('--port', default='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00')
    ap.add_argument('--id', default='my_follower')
    ap.add_argument('--cam', default='/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0')
    ap.add_argument('--side', default='/dev/v4l/by-id/usb-icSpring_icspring_camera_202404160005-video-index0')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if not 0 < abs(a.delta) <= 2:
        ap.error('step must be nonzero and at most 2 degrees')
    folder = a.out
    folder.mkdir(parents=True, exist_ok=False)
    robot = SOFollower(SOFollowerRobotConfig(port=a.port, id=a.id, use_degrees=True, disable_torque_on_disconnect=False))
    bus = robot.bus
    j = a.joint
    joint_trace = []

    def sample(seconds):
        end = clock() + seconds
        while clock() < end:
            v = bus.read('Present_Position', j, num_retry=2)
            joint_trace.append((clock(), v))
            time.sleep(.003)

    with ExitStack() as stack:
        bus.connect()
        stack.callback(bus.disconnect, False)
        if not bus.is_calibrated or any(bus.sync_read('Operating_Mode', num_retry=2).values()):
            raise RuntimeError('check arm calibration and position mode')
        limits = bus.sync_read('Max_Temperature_Limit', num_retry=2)
        check_arm(bus, limits)
        if not all(bus.sync_read('Torque_Enable', num_retry=2).values()):
            raise RuntimeError('arm must already be holding')
        cameras = {n: start_camera(stack, path) for n, path in [('wrist', a.cam), ('side', a.side)]}
        time.sleep(1.5)
        sample(.6)
        for name, frames in cameras.items():
            if len(frames) < 6 or clock()-frames[-1][0] > .35:
                raise RuntimeError(f'no fresh {name} camera stream')
        cal = bus.calibration[j]
        ticks_per_turn = bus.model_resolution_table[bus.motors[j].model]-1
        original = bus.read('Goal_Position', j, normalize=False, num_retry=2)
        target = original + round(a.delta*ticks_per_turn/360)
        initial = float(np.median([v for _, v in joint_trace]))
        goal_deg = bus.read('Goal_Position', j)
        step_deg = goal_deg + (target-original)*360/ticks_per_turn
        if not cal.range_min <= target <= cal.range_max or max(abs(goal_deg-initial), abs(step_deg-initial)) > 8:
            raise RuntimeError(f'{j} target or tracking outside operating range')
        check_arm(bus, limits)
        command = clock()
        try:
            bus.write('Goal_Position', j, target, normalize=False, num_retry=2)
            sample(1.2)
        finally:
            returned = clock()
            bus.write('Goal_Position', j, original, normalize=False, num_retry=2)
        sample(1.2)
        final_goal = bus.read('Goal_Position', j, normalize=False, num_retry=2)
        check_arm(bus, limits)
        if final_goal != original:
            raise RuntimeError('original goal readback mismatch')
        # Freeze camera records before closing their threads.
        snapshots = {name: list(frames) for name, frames in cameras.items()}
    t, angles = np.array(joint_trace).T
    before_return = t < returned
    plateau = float(np.median(angles[(t > returned-.25) & before_return]))
    final = float(np.median(angles[t > t[-1]-.25]))
    response = cross(t[before_return], angles[before_return], command)
    result = dict(joint=j, delta_deg=a.delta, original_goal_raw=original, step_goal_raw=target,
                  final_goal_raw=final_goal, initial_deg=initial, step_deg=plateau, final_deg=final,
                  return_command_s=returned-command,
                  joint_response_ms=[v*1000 if v is not None else None for v in response])
    np.savez(folder/'joint.npz', t=t-command, actual_deg=angles)
    for name, frames in snapshots.items():
        result[name] = image_response(frames, command, returned, folder, name)
    (folder/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if abs(final-initial) > 1:
        raise SystemExit('return position differs from baseline by more than 1 degree; inspect before another trial')


if __name__ == '__main__':
    main()
