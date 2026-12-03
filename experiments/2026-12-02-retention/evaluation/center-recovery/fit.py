"""Fit existing robust wrist-policy gains on stationary-triggered pushes in MJWarp."""
import gzip
import json
from pathlib import Path

import numpy as np

from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv, RobustPulseController, ROBUST_HIGH, ROBUST_LOW

out = Path(__file__).resolve().parent
archive = 'experiments/2026-12-02-retention/evaluation/mjwarp112/training.json.gz'
weights = json.load(gzip.open(archive))['mjwarp']['checkpoints']
base = np.array(next(r['gains'] for r in weights if r['generation'] == 12 and r['seed'] == 1))
rng = np.random.default_rng(20261203)
population = np.tile(base, (9, 1))
for candidate in population[1:]:
    for k in (6, 7, 8, 15, 16, 17, 18):
        candidate[k] = rng.uniform(ROBUST_LOW[k], ROBUST_HIGH[k])
    candidate[18] = rng.uniform(1., 4.)
env = PulseEnv(measured_domain=True, mirrored_profiles=True)


def evaluate(pop, cases, horizon, angles):
    records = []
    for seed, group, start, speed in cases:
        env.reset(seed=seed, options=dict(group=group, start_mm=start, velocity_mm_s=[0., 0.],
                  horizon=horizon, nudge=(1e4, 0., 0.)))
        batch = WarpRelease(env, len(pop) * len(angles))
        actors = [RobustPulseController(p) for p in pop for _ in angles]
        n = len(actors)
        xy = np.zeros((n, 30*horizon+62, 2))
        pulses = np.full(n, -1)
        last = np.zeros(n, dtype=int)
        travel = np.zeros((n,2))
        for tick in range(xy.shape[1]):
            if batch.done.all():
                break
            actions, starts = [], []
            for i,(world,policy) in enumerate(zip(batch.worlds,actors)):
                if batch.done[i]:
                    actions.append((0,0)); starts.append(False); continue
                xy[i,tick] = world.truth[-1]
                last[i] = tick
                if tick >= 30 and pulses[i]<0 and np.linalg.norm(np.diff(xy[i,tick-30:tick+1],axis=0),axis=1).sum()<2:
                    angle = angles[i%len(angles)]*np.pi/4
                    world.nudge = (world.tick/30, speed*np.cos(angle), speed*np.sin(angle))
                    pulses[i]=tick
                actions.append(policy.step(world.obs()) if not world.hold_reason else (0,0))
                starts.append(policy.started==world.tick)
            before = np.array([w.enc.copy() for w in batch.worlds])
            batch.step(actions,starts)
            travel += abs(np.array([w.enc for w in batch.worlds])-before)*(pulses>=0)[:,None]
        for i,w in enumerate(batch.worlds):
            radius=np.linalg.norm(xy[i,:last[i]+1],axis=1)
            post=radius[pulses[i]:] if pulses[i]>=0 else []
            exits=np.flatnonzero(np.asarray(post)>10)
            returned=bool(len(exits) and any(max(post[t:t+30])<=10 for t in range(exits[0]+1,len(post)-29)))
            records.append(dict(seed=seed,group=group,start=start,speed=speed,angle=angles[i%len(angles)],
               policy=i//len(angles),time=horizon if w.fall_s is None else min(horizon,w.fall_s),
               retention=bool(w.fall_s is None or w.fall_s>horizon),push=int(pulses[i]),outside=bool(len(exits)),
               returned=returned,center_seconds=float(np.sum(radius<=10)/30),
               post_center_seconds=float(np.sum(np.asarray(post)<=10)/30),encoder_travel=travel[i].tolist()))
        print('completed', seed, group, speed,flush=True)
    return records


def summary(rows):
    return [dict(policy=i, retained=sum(r['retention'] for r in sel),
            survival=float(np.mean([r['time'] for r in sel])),
            center=float(np.mean([r['center_seconds'] for r in sel])),
            pushed=sum(r['push']>=0 for r in sel), outside=sum(r['outside'] for r in sel),
            returned=sum(r['returned'] for r in sel))
            for i in sorted({r['policy'] for r in rows}) if (sel:=[r for r in rows if r['policy']==i])]

cases=[(17291,'nominal',[3,0],35),(30143,'nominal',[-8,5],62),(84201,'combined',[6,-8],35),(30143,'combined',[-8,5],62)]
rows=evaluate(population,cases,20,[0,2,4,6])
ranking=summary(rows)
(out/'training.json').write_text(json.dumps(dict(gains=population.tolist(),rows=rows,summary=ranking)))
best=max(ranking,key=lambda r:(r['retained'],r['returned'],r['center'],r['survival']))['policy']
(out/'candidate.json').write_text(json.dumps(dict(kind='robust-launch-pulse-v1',gains=population[best].tolist(),candidate=best)))
print('selected',best,ranking,flush=True)
held=[(60491,'nominal',[7,-4],62),(49513,'repeatability',[-4,8],35),(60491,'warp',[7,-4],35),(49513,'combined',[-4,8],62)]
test=evaluate([base,population[best]],held,30,list(range(8)))
(out/'validation.json').write_text(json.dumps(dict(rows=test,summary=summary(test))))
print('validation',summary(test),flush=True)
