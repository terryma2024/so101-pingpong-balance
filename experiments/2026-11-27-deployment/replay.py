"""Replay the deployed BalanceLoop at 30 Hz after the operator's Enter marker."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch
from hardware.run_real import BalanceLoop, LOCAL_VISION, load_physical_zero
from perception.estimator import EstRunner, load_est
from sim.policies import load_controller

OUT = Path(__file__).resolve().parent
BASE = Path('outputs/ball-response')
LIMITS = SimpleNamespace(lost=1, max_dev=2., max_ball=2.)
torch.set_num_threads(1)
matrix = np.array(json.loads(LOCAL_VISION.read_text())['matrix'])
old_zero, _ = load_physical_zero(Path('logs/real_164204_dry.npz'), matrix)
controller = load_controller('weights/controller.pt')
model = load_est('weights/estimator.pt')

def run(clip, side_frames, phase, offset):
    transform = matrix.copy()
    transform[2] -= offset
    loop = BalanceLoop(controller, EstRunner(model), transform, np.zeros(5), LIMITS)
    with np.load(clip/'capture.npz') as z:
        t = z['wrist_host_s'] - z['manual_done_host_s']
        release = z['side_host_s'][side_frames] - z['manual_done_host_s']
        det = z['det']
    gate, first, stop = None, None, None
    sends = 0
    frames = []
    for tick in (np.arange(30) + phase)/30:
        i = int(np.searchsorted(t, tick, side='right') - 1)
        assert 0 <= i < len(t)
        frames.append(i)
        prev = loop.armed
        step = loop.step(det[i], np.zeros(5), np.zeros(5))
        if prev and not loop.armed:
            gate = dict(s=tick, frame=i, distinct_in_5=len(set(frames[-5:])))
        if step.send:
            sends += 1
            if first is None:
                first = dict(s=tick, frame=i, q_offset_deg=np.degrees(loop.target).tolist(),
                             after_hand_release_s=(tick-release[::-1]).tolist())
        if step.stop_reason:
            stop = dict(s=tick, reason=step.stop_reason)
            break
    return dict(clip=str(clip.relative_to(BASE)), phase=phase, release_s=release.tolist(),
                gate=gate, first_command=first, sends=sends, stop=stop)

cases = [(BASE/r['clip'],r['side_release_frames']) for r in
         json.loads((BASE/'level-table-comparison/start-gate.json').read_text())['trials']]
left, = BASE.glob('left-low-*/velocity-check.json')
left_clips = sorted(left.parent.glob('repeat-*/release-stationary-*'))
cases.extend((c,r['side_release_frames']) for c,r in
             zip(left_clips,json.loads(left.read_text())['trials'],strict=True))
assert len({c for c,s in cases}) == 8
results = {}
for name,offset in [('affine',np.zeros(2)),('archived_center',old_zero)]:
    results[name] = [run(c,s,p,offset) for c,s in cases for p in [0.,.5]]
    data = results[name][::2]
    print(name,'sent',sum(r['sends']>0 for r in data),'stopped',sum(bool(r['stop']) for r in data))
    for r in data:
        print(r['gate'],r['sends'],r['stop'])
(OUT/'shadow.json').write_text(json.dumps(dict(cases=results, archived_center_cm=old_zero.tolist(),
    method='Cold start aligned to Enter; polls reuse the latest receipt, including the latest pre-Enter receipt. Joint offsets and velocities set to zero for these stationary trials. Only through first HOLD or 1s. Commands hypothetical; after first send the stored images do not include feedback. Two phase offsets and two calibration assumptions are paired comparisons, not independent trials.'),indent=2,allow_nan=False)+'\n')
