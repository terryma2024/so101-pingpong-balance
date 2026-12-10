"""Measure register-to-encoder hysteresis on the five already-loaded SO-101 axes."""
import argparse
from pathlib import Path
import time

import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.init_tray import check_arm
from hardware.run_real import JOINTS, held_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("center", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00")
    a = p.parse_args()
    with np.load(a.center) as z:
        if list(z["joint_names"]) != list(JOINTS):
            raise ValueError("关节顺序不同")
        ref = z["hold_goal_deg"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    bus = SOFollower(SOFollowerRobotConfig(id="my_follower",port=a.port,use_degrees=True,disable_torque_on_disconnect=False)).bus
    bus.connect()
    rows = []
    try:
        q, bias, limits = held_reference(bus)
        last = q + bias
        if max(abs(last-ref))>3.2:
            raise ValueError("起始持位超出本轮模型的行程")
        start = time.monotonic()
        def move(target, axis, phase):
            nonlocal last
            # Preserve every axis's load-bearing goal. Change by <= 0.18 deg
            # per tick, including when returning from the preceding rollout.
            count = max(1, int(np.ceil(max(abs(target-last))/.18)))
            goals = np.linspace(last, target, count+1)[1:]
            for goal in list(goals)+[target]*11:
                tick = time.monotonic()
                if len(rows)%10 == 0:
                    check_arm(bus, limits)
                    if not all(bus.sync_read("Torque_Enable",num_retry=2).values()):
                        raise RuntimeError("舵机已卸力")
                q = bus.sync_read("Present_Position", JOINTS, num_retry=2)
                pos = np.array([q[joint] for joint in JOINTS])
                if np.any(abs(goal-pos)>8.) or np.any(abs(goal-ref)>3.2):
                    raise RuntimeError(f"跟踪超限: {goal-pos}")
                bus.sync_write("Goal_Position",dict(zip(JOINTS,goal,strict=True)))
                rows.append((tick-start,axis,phase,pos,goal.copy()))
                last = goal
                time.sleep(max(0.,1/30-(time.monotonic()-tick)))
        move(ref,-1,0)
        for i,joint in enumerate(JOINTS):
            for phase,offset in enumerate((2.8,0.,-2.8,0.,1.6,-1.6,0.)):
                target=ref.copy(); target[i]+=offset
                move(target,i,phase)
            print(joint,"往返完成",flush=True)
        print("已恢复全部五轴的配平持位指令",flush=True)
    finally:
        bus.disconnect(False)
        if rows:
            t,axis,phase,q,goal=zip(*rows,strict=True)
            np.savez(a.out,t=t,axis=axis,phase=phase,q=q,goal=goal,hold=ref,joint_names=JOINTS)
            print(a.out,flush=True)


if __name__ == "__main__":
    main()
