import gzip,json
from pathlib import Path
import numpy as np
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv, RobustPulseController
rows=json.load(gzip.open('experiments/2026-12-02-retention/evaluation/mjwarp112/training.json.gz'))['mjwarp']['checkpoints']
g=next(r['gains'] for r in rows if r['generation']==12 and r['seed']==1)
env=PulseEnv(measured_domain=True,mirrored_profiles=True)
log=[]
from itertools import product
for group, (seed,start), speed in product(('nominal','combined'),[(17291,[3.,0.]),(30143,[-8.,5.]),(84201,[6.,-8.])],(35.,62.)):
 env.reset(seed=seed,options=dict(group=group,start_mm=start,velocity_mm_s=[0.,0.],horizon=20,nudge=(100.,0.,0.)))
 b=WarpRelease(env,16)
 actors=[RobustPulseController(g) for _ in b.worlds]
 goals=[[] for _ in actors];traces=[[] for _ in actors]; pushes=[None]*16
 for tick in range(670):
  if b.done.all(): break
  acts=[];pulses=[]
  for i,(w,a) in enumerate(zip(b.worlds,actors)):
   if not b.done[i]:
    goals[i].append(w.goal.copy());traces[i].append(w.truth[-1].tolist())
    arr=np.asarray(traces[i][-31:])
    if pushes[i] is None and tick>=30 and np.linalg.norm(np.diff(arr,axis=0),axis=1).sum()<2:
     angle=(i//2)*np.pi/4
     w.nudge=(w.tick/30,speed*np.cos(angle),speed*np.sin(angle));pushes[i]=w.tick
   act=a.step(w.obs()) if i%2==0 and not b.done[i] and not w.hold_reason else (0,0)
   acts.append(act);pulses.append(i%2==0 and a.started==tick)
  b.step(acts,pulses)
 for i,w in enumerate(b.worlds):
  xy=np.asarray(traces[i]);rad=np.linalg.norm(xy,axis=1);p=pushes[i]
  post=rad[p:] if p is not None else []
  leave=next((j for j,r in enumerate(post) if r>10),None)
  recovery=leave is not None and any(np.all(post[k:k+30]<=10) for k in range(leave+1,len(post)-29))
  log.append(dict(seed=seed,speed=speed,start=start,group=group,active=i%2==0,direction=i//2,push_tick=p,nudge_state=w.nudge_state,fall_s=w.fall_s,hold=w.hold_reason,terminal_radius_mm=float(rad[-1]),exit_and_return=bool(recovery),post_goal_changes=np.sum(np.any(np.diff(np.asarray(goals[i][p:]),axis=0)!=0,axis=1)).item() if p is not None and len(goals[i][p:])>1 else 0,xy_mm=xy.tolist()))
Path(__file__).with_name('expanded-probe.json').write_text(json.dumps(log))
for group in ('nominal','combined'):
 for active in (False,True):
  rr=[r for r in log if r['group']==group and r['active']==active]
  print(group,active,'pushed',sum(r['push_tick'] is not None for r in rr),'retained',sum(r['fall_s'] is None for r in rr),'exit-return',sum(r['exit_and_return'] for r in rr),'mean final radius',np.mean([r['terminal_radius_mm'] for r in rr]))
