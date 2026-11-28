"""Screen two-axis feedback on incremental deviations from three measured rolling trajectories.

Identical commands in the two actuator simulations cancel. The observed path supplies
the original disturbances; changed position, contact, spin and clamp coupling are not
observable in this counterfactual. Stop comparisons at the observed real stop.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from rolling_bias_transfer import track, GAIN
from servo_brake_transfer import step, BALL_TRIALS

ROOT=Path(__file__).resolve().parent
DT=1/30
COUNT=360/4095
GRID=np.array(list(itertools.product([.15,.3,.5,.75],[0,.10,.22],[.35,.7,1.4],
                                      [4,8,16],[0,.5,1.])))
SCENARIOS=((1.,1,.0),(.7,2,.6),(1.25,1,1.2))


def replay(name, scenario):
    motors=json.loads((ROOT/'servo-brake-transfer.json').read_text())
    pars=np.array([motors[k]['parameter'] for k in ('roll','pitch')]).T
    gain,lag,drag=scenario
    with np.load(ROOT/f'{name}.npz') as z:
        start=z['action_start_host_s'];frame,xy=track(z,'wrist_detection',start)
        mt=z['host_s']-start;stop=mt[z['phase']=='observe'][0]
        baseline=np.median(xy[(frame<0)&(frame>-2)],axis=0)
        mask=(frame>-.4)&(frame<=stop);frame,xy=frame[mask],xy[mask]
        # A pitch axis absent from a roll-only trial is modelled as the same loaded
        # flex launch as the paired trial, with no original flex commands.
        orig=np.c_[z['goal'],z['pitch_goal'] if 'pitch_goal' in z else np.full(len(mt),2363)]
        launch=np.array([z['present'][0],z['pitch_present'][0] if 'pitch_present' in z else 2377])
    ts=np.arange(0,frame[-1]+1e-9,DT)
    preview,advance,strength,limit,preload=GRID.T[:,:,None]
    count=len(GRID)
    correction=np.zeros((count,2));dv=correction.copy();v=correction.copy();acc=correction.copy()
    base=np.array([2082,2363]);drives=np.array([1,-1]);cmd=np.broadcast_to(base,(count,2)).copy()
    enc=np.broadcast_to(launch,(count,2)).copy();plateau=enc.copy()
    base_enc=base_plateau=launch.copy();hist=[correction.copy()]
    old=np.tile(baseline,(count,1));last=frame[0];started=False
    maxrad=np.full(count,np.linalg.norm(baseline));tail_r=[];tail_vel=[];orig_tail=[];orig_v=[]
    for i,t in enumerate(ts):
        j=np.searchsorted(frame,t,side='right')-1
        k=np.clip(int(frame[j]/DT)-lag,0,i)
        seen=xy[j]+hist[k]
        if frame[j]>last:
            length=frame[j]-last
            new_v=.40*v+.60*(seen-old)/length
            acc=.60*acc+.40*np.clip((new_v-v)/length,-190,190)
            old=seen.copy();last=frame[j];v=new_v
        started |= (baseline[0]-xy[j,0] >= 1.2)
        idx=np.clip(np.searchsorted(mt,t+DT,side='right')-1,0,len(mt)-1)
        original_goal=orig[idx]
        if started:
            lead=seen+preview*v+.5*advance*acc
            desired=launch+drives*np.clip(strength*lead,-limit,limit)
            err=desired-enc
            # Invert the measured directional lost motion, with a hold goal inside
            # the motor's deadband once the encoder reaches the requested angle.
            higher=np.maximum(desired+pars[2],enc+pars[0])
            lower=np.minimum(desired-pars[3],enc-pars[1])
            resting=enc+preload*(pars[0]-pars[1])/2
            target=np.where(err>1,higher,np.where(err< -1,lower,resting))
            cmd+=np.clip(np.rint(np.clip(target,base-20,base+20)).astype(int)-cmd,-2,2)
        else:
            cmd[:]=original_goal
        # For equal input commands the differential plant produces zero displacement.
        base_enc,base_plateau=step(base_enc,base_plateau,original_goal,DT,pars)
        enc,plateau=step(enc,plateau,cmd,DT,pars)
        a=-gain*GAIN*drives*(enc-base_enc)*COUNT - drag*dv
        path=np.array([np.interp(t,frame,x) for x in xy.T])+correction
        maxrad=np.maximum(maxrad,np.linalg.norm(path,axis=1))
        if ts[-1]-t<.25:
            tail_r.append(np.linalg.norm(path,axis=1))
            src_v=np.array([np.interp(t,frame,x) for x in xy.T])-np.array([np.interp(t-.10,frame,x) for x in xy.T])
            tail_vel.append(np.linalg.norm(src_v/.10+dv,axis=1))
            orig_tail.append(np.linalg.norm(path[0]-correction[0]))
            orig_v.append(np.linalg.norm(src_v/.10))
        correction+=DT*dv+.5*DT**2*a
        dv+=DT*a
        hist.append(correction.copy())
    return dict(horizon=float(ts[-1]),peak=maxrad,terminal_peak=np.max(tail_r,axis=0),
                terminal_speed=np.mean(tail_vel,axis=0),observed_terminal_peak=max(orig_tail),
                observed_terminal_speed=np.mean(orig_v))


def evaluate():
    trials=[[replay(name,sc) for sc in SCENARIOS] for name in BALL_TRIALS]
    # Combined radius and residual speed over the final quarter-second of training replays.
    scores=[r['terminal_peak']+.18*r['terminal_speed']+2*np.maximum(0,r['peak']-20)
            for trial in trials[:2] for r in trial]
    i=int(np.argmin(np.max(scores,axis=0)))
    result=dict(fit=list(BALL_TRIALS[:2]),holdout=BALL_TRIALS[-1],
                parameters=dict(zip(('preview_s','accel_weight_s2','counts_per_mm','max_desired_counts','preload_fraction'),GRID[i].tolist())),
                sensitivity_scenarios=[dict(acceleration_scale=g,camera_lag=l,differential_linear_drag=d) for g,l,d in SCENARIOS],
                scores={})
    for name,sets in zip(BALL_TRIALS,trials):
        result['scores'][name]=[{k:float(v[i]) if isinstance(v,np.ndarray) else float(v)
                                 for k,v in r.items()} for r in sets]
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    opts=ap.parse_args();opts.out.write_text(json.dumps(evaluate(),indent=2,allow_nan=False)+'\n')
