"""Matched MuJoCo trials using the robot's startup, estimator and stop logic."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json

import mujoco
import numpy as np
import torch

from hardware.run_real import BalanceLoop, LOCAL_VISION
from perception.estimator import EstRunner, load_est
from sim.env import BalanceEnv
from sim.policies import load_controller
from sim.validate_follower import detector_image, frame_schedule

root = Path(__file__).resolve().parent
pose, = Path('outputs/ball-response').glob('left-low-*/repeat-02/release-stationary-*/release-pose.npz')
torch.set_num_threads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--controller', type=Path, default=Path('weights/controller.pt'))
parser.add_argument('--out', type=Path, default=root/'bounded-sim.json')
args = parser.parse_args()
policy = load_controller(args.controller)
estimator = load_est('weights/estimator.pt')
matrix = np.array(json.loads(LOCAL_VISION.read_text())['matrix'])
limits = SimpleNamespace(max_dev=2., max_ball=2., lost=1)
env = BalanceEnv(tray='fan', session_center=pose, measured_mount=True, session_elbow_bias=True,
                 wrist_model='my_follower', image_hw=(480,640), light_model=False, act_hist=policy.act_hist)
with np.load(pose.parent/'capture.npz') as z:
    stamps = z['wrist_host_s']
indices = frame_schedule(stamps, 0, env.max_steps)
receipts = stamps[indices]-stamps[0]

def evaluate(slope, start_mm, enabled):
    env.reset(seed=74001)
    c,n,u,w = env.blade_frame()
    su,sw = np.sin(np.radians(slope))
    env.m.opt.gravity[:] = -env.gravity_strength*(su*u+sw*w+np.sqrt(1-su*su-sw*sw)*n)
    b = env.ball_qadr
    env.d.qpos[b:b+3] = c+n*(env.half_thickness+env.ball_radius)+(u*start_mm[0]+w*start_mm[1])/1000
    env.d.qvel[env.ball_vadr:env.ball_vadr+6] = 0
    mujoco.mj_forward(env.m,env.d)
    loop = BalanceLoop(policy,EstRunner(estimator),matrix,np.zeros(5),limits)
    exposure = mujoco.MjData(env.m)
    previous = env.home_q.copy()
    velocity = np.zeros(5)
    sends = 0
    sent_first_second = 0
    reason = None
    first = None
    for i in range(env.max_steps):
        action = np.zeros(5)
        if enabled:
            if i == 0 or indices[i] != indices[i-1]:
                if i:
                    substeps = int(np.floor((receipts[i]-(i-1)/30)/env.m.opt.timestep))
                    assert 0 <= substeps <= env.n_substeps
                    exposure.ctrl[:] = env.d.ctrl
                    if substeps:
                        mujoco.mj_step(env.m,exposure,nstep=substeps)
                    mujoco.mj_forward(env.m,exposure)
                color = env._render(exposure if i else env.d)
                det = detector_image(color)
                det[2] /= 1.1
            q = env.d.qpos[env.q_adr].copy()
            velocity = .7*velocity + .3*(q-previous)*30
            previous = q
            step = loop.step(det,(q-env.home_q)/.2,velocity*.1)
            if step.stop_reason:
                reason = step.stop_reason
                break
            if step.send:
                if first is None:
                    first = i/30
                action = step.action
                sends += 1
                sent_first_second += int(i<30)
            if i+1 < env.max_steps and indices[i+1] != indices[i]:
                mujoco.mj_copyData(exposure,env.m,env.d)
        _,_,end,timeout,info = env.step(action)
        if end or timeout:
            break
    radial_mm = 1000*np.hypot(*env.ball_in_blade()[:2])
    return dict(slope_right_tip_deg=slope,start_mm=start_mm,control=enabled,first_send_s=first,
                first_second_sends=sent_first_second,sends=sends,seconds=env.t/30,
                hold_reason=reason,final_radius_mm=radial_mm,success=bool(not reason and info['is_success']))

rows=[]
try:
    for slope in [[0,0],[0,-.36],[.36,0],[.716,-1.790]]:
        for start in [[0,0],[6,0],[-6,0],[0,6],[0,-6]]:
            for enabled in [False,True]:
                rows.append(evaluate(slope,start,enabled))
        sub=[r for r in rows if r['slope_right_tip_deg']==slope]
        print(slope, [(mode,sum(r['success'] for r in sub if r['control']==mode)) for mode in (False,True)],flush=True)
finally:
    env.close()
args.out.write_text(json.dumps(dict(pose=str(pose), controller=str(args.controller), observation='480 Hz substep render at latest recorded receipt; host receipt proxies exposure. No extra transport delay. Real 30 Hz BalanceLoop, fixed affine matrix, original weights. First HOLD terminates the active episode. Passive condition receives zero increments. Matched fixed placements start at rest without spin on a rigid plane. Ten seconds total from placement (includes arming).',
    limits=vars(limits),rows=rows),indent=2,allow_nan=False)+'\n')
