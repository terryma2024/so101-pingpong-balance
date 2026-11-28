"""Identify asymmetric goal-to-encoder response on empty-tray sweeps; validate on ball trials."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
BALL_TRIALS = ('right-active-braking', 'early-brake-real', 'paired-brake-real')


def step(encoder, plateau, goal, dt, pars):
    """Direction-dependent breakaway and residual load error, in raw encoder counts."""
    pos, neg, slack_pos, slack_neg, rate = pars
    gap = goal - plateau
    plateau = np.where(gap >= pos, goal - slack_pos,
                       np.where(gap <= -neg, goal + slack_neg, plateau))
    encoder = encoder + (1 - (1-rate)**(30*dt)) * (plateau - encoder)
    return encoder, plateau


def rollout(t, goals, measured, pars):
    encoder = plateau = np.full_like(pars[-1], measured[0], dtype=float)
    error = np.zeros_like(encoder)
    for i in range(1,len(t)):
        encoder, plateau = step(encoder, plateau, goals[i], t[i]-t[i-1], pars)
        error += (encoder-measured[i])**2
    return np.sqrt(error / (len(t)-1))


def identify(axis):
    if axis == 'pitch':
        source, fit, held = 'paired-brake-pitch-bench', ('bench','preload'), 'repeat'
        choices = ([2,3,4,5],[28,30,32,34],[0,1,2],[25,27,29,31],[.4,.65,.85])
    else:
        source, fit, held = 'early-brake-empty', ('short',), 'middle'
        choices = ([10,12,14,16],[10,12,14,16],[3,5,7,9],[5,7,9,11],[.4,.65,.85])
    grid = np.array(list(itertools.product(*choices))).T
    grid = grid[:,(grid[0]>grid[2]) & (grid[1]>grid[3])]
    with np.load(ROOT/f'{source}.npz') as z:
        def bench(key,pars):
            return rollout(z[f'{key}_t'], z[f'{key}_goal'], z[f'{key}_present'], pars)
        errors = np.array([bench(k,grid) for k in fit])
        j = np.argmin(np.mean(errors**2,axis=0))
        best = grid[:,j]
        out = dict(fit=list(fit), parameter=best.tolist(), fit_rmse_counts=errors[:,j].tolist(),
                   independent_bench=held, independent_bench_rmse_counts=float(bench(held,best)),
                   loaded_rmse_counts={})
    prefix = '' if axis=='roll' else 'pitch_'
    for name in BALL_TRIALS:
        with np.load(ROOT/f'{name}.npz') as z:
            if prefix+'present' not in z:continue
            t=z['host_s']-z['action_start_host_s']; active=(t>=0)&(z['phase']!='observe')
            out['loaded_rmse_counts'][name]=float(rollout(t[active],z[prefix+'goal'][active],
                                                        z[prefix+'present'][active],best))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    result=dict(parameter_order=['positive_breakaway','negative_breakaway','positive_residual','negative_residual','rate_per_tick'],
                roll=identify('roll'),pitch=identify('pitch'))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
