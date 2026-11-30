"""One-axis quasi-static falsification test with a measured wrist deadband and camera timing."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM
from sim import fan_tray
from sim.env import BalanceEnv
from sim.validate_ball import fixed_tray, tray_at_pose

folder = Path(__file__).resolve().parent
cal = json.loads((folder/'roll-bench-and-transfer.json').read_text())['empty_tray_calibration']
count = cal["degrees_per_tick"]
bounds = cal["bounds"]
trace = folder/'real_192216.npz'
with np.load(trace) as z:
    times, frames = z['t'], z['frame_s']
    baseline = z['home_deg']
    axis = z['joint_names'].tolist().index('wrist_roll')
    hold = z['hold_goal_deg'][axis]
    marked_hold = z['marked_hold_deg'][axis]
    zero = z['physical_zero_cm']/100
with np.load(folder/'real_192201_dry.npz') as z:
    fresh = np.r_[True, np.diff(z['frame_s'])>0]
    noise = z['physical_zero_uw_cm'][fresh,0]/100
    noise -= np.median(noise)
env = BalanceEnv(tray='fan', wrist_model='my_follower', measured_mount=True, session_center=trace)
basis, pos, quat = tray_at_pose(env, baseline)
model = fixed_tray(env,pos,quat)
env.close()
start_count = int(np.rint(baseline[axis]/count+2047.5))
hold_count = int(np.rint(hold/count+2047.5))
marked_count = int(np.rint(marked_hold/count+2047.5))

def episode(method, offset_mm, grade, friction_deg, initial_v, camera_lag=.05, motor_lag=0., speed_limit=0., initial_gap=None):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model,d)
    center = d.site('tray_fan_center').xpos.copy()
    start = zero + [offset_mm/1000,0]
    d.qpos[:3] = center + basis[:,:2]@start + basis[:,2]*(model.geom('ball_geom').size[0]+fan_tray.THICKNESS/2)
    d.qvel[:3] = basis[:,0]*initial_v/1000
    d.qvel[3:] = np.cross(basis[:,2],d.qvel[:3])/model.geom('ball_geom').size[0]
    prev_obs = None
    prev_frame = None
    v = 0.
    q = start_count
    initial_goal = hold_count if initial_gap is None else start_count + initial_gap
    command = float(initial_goal)
    pending = [(0.,initial_goal)]
    target_q = q
    target = command
    samples = []
    joint = []
    fresh_ix = 0
    t_history, u_history = [0.], [offset_mm/1000]
    for i, now in enumerate(times):
        while d.time+model.opt.timestep <= now:
            while pending and pending[0][0]<=d.time:
                _, goal = pending.pop(0)
                delta = goal-q
                if delta:
                    b = bounds[str(1 if delta>0 else -1)]
                    if abs(delta)>=b['first_motion']:
                        target_q = goal-int(np.sign(delta))*b['sliding_residual']
            if speed_limit:
                max_change = speed_limit*model.opt.timestep/count
                q += np.clip(target_q-q,-max_change,max_change)
            else:
                q = target_q
            # Simple rolling-resistance sensitivity, using equivalent opposing grade
            # capped to avoid reversing a stationary ball on a level surface.
            slope = np.deg2rad(grade+(q-start_count)*count)
            speed = float(d.qvel[:3]@basis[:,0])
            if abs(speed)<0.0004:
                oppose = -np.sign(slope)*min(abs(slope), np.deg2rad(friction_deg))
            else:
                oppose = np.sign(speed)*np.deg2rad(friction_deg)
            model.opt.gravity[:] = -9.81*(basis[:,2]*np.cos(slope)+basis[:,0]*np.sin(slope+oppose))
            mujoco.mj_step(model,d)
            t_history.append(d.time)
            u_history.append((d.qpos[:3]-center)@basis[:,0]-zero[0])
        if frames[i]!=prev_frame:
            # Host receipts lag exposure. Project in tray coordinates, add stationary real-camera scatter.
            obs = np.interp(frames[i]-camera_lag,t_history,u_history)+noise[fresh_ix%len(noise)]
            if prev_obs is not None:
                v = .55*v+.45*(obs-prev_obs)/(now-prev_t)
            prev_frame, prev_obs, prev_t = frames[i],obs,now
            fresh_ix+=1
        samples.append(u_history[-1]*1000)
        joint.append((q-start_count)*count)
        if abs(obs) * 1000 >= BALL_STOP_RADIUS_MM:
            break
        if i<5 or method=='passive':
            continue
        position, velocity = obs, v
        if method=='early_braking':
            # Half the measured 0.367 s from the first reverse command to 0.2 degree
            # of physical reversal, assuming rolling hollow-shell acceleration.
            horizon = .18
            acceleration = -(.6*9.81)*np.deg2rad((round(q)-start_count)*count)
            position = obs + horizon*v + .5*horizon**2*acceleration
            velocity = v + horizon*acceleration
        wanted = np.clip(np.rad2deg(.7*position+.5*velocity),-1.8,1.8)/count
        if method=='direct':
            target = marked_count+wanted
        else:
            error = start_count+wanted-round(q)
            if abs(error)>1.5:
                direction = 1 if error>0 else -1
                b = bounds[str(direction)]
                target = round(q) + direction*max(b['first_motion'],abs(error)+b['sliding_residual'])
        target = np.clip(target,max(initial_goal,marked_count)-20,min(initial_goal,marked_count)+20)
        command += np.clip(target-command,-.18/count,.18/count)
        goal = int(command)
        pending.append((now+motor_lag,goal))
    return dict(method=method,offset_mm=offset_mm,grade_deg=grade,resistance_deg=friction_deg,initial_v_mm_s=initial_v,camera_lag_s=camera_lag,motor_lag_s=motor_lag,speed_limit_deg_s=speed_limit,initial_goal_minus_encoder_counts=initial_goal-start_count,
                span_s=now,final_mm=float(np.median(samples[-8:])),peak_mm=max(abs(np.array(samples))),
                last_two_seconds_max_mm=float(max(abs(np.asarray(samples)[times[:len(samples)]>now-2]))),
                roll_span_deg=np.ptp(joint),goal_limit_deg=min(1.8,20*count))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensitivity', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cases=[(offset,grade,friction,velocity) for offset in (-12,12) for grade in (-.15,0,.15)
           for friction in (0.,.25) for velocity in (0.,5.)]
    if args.sensitivity:
        cases = [(offset,grade,.15,velocity,delay,.027,rate,gap)
                 for offset,grade,velocity in [(-10,.12,4.),(14,-.12,-4.)]
                 for delay in (0.,.09) for rate in (12.,30.) for gap in (-7,5)]
    rows = [episode(m,*case) for case in cases for m in ('passive','direct','encoder_compensated','early_braking')]
    out=dict(assumptions="One lateral axis only. Quasi-static rotation, no tray acceleration or flex. Ideal tip axis. "
             "Observed physical camera receipt cadence with assumed exposure lag, real dry-camera residuals, unvalidated effective rolling resistance. "
             "Encoder-referenced motor model with scenario-specific onset lag and slew rate. Screening only.", rows=rows)
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    for method in ('passive', 'direct', 'encoder_compensated', 'early_braking'):
        selected = [row for row in rows if row['method'] == method]
        passed = sum(row['span_s'] >= 10.3 and row['last_two_seconds_max_mm'] < 6 for row in selected)
        print(method, passed, '/', len(selected), 'within 6 mm for the last two seconds')
