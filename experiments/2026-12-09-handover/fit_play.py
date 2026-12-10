"""Fit and cross-check the contact-loaded servo play model on an empty-fan sweep."""
import argparse
import json
from pathlib import Path

import numpy as np



def simulate(params, q0, commands):
    lower, width, follow, delay = params
    delayed = np.pad(commands, (int(round(delay)) + 1, 0), mode="edge")[:len(commands)]
    predicted = np.empty(len(commands))
    q = q0
    for i, g in enumerate(delayed):
        lo = g + lower
        q += follow * (max(lo, min(lo + width, q)) - q)
        predicted[i] = q
    return predicted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    z = np.load(a.sweep)
    result = {"source": str(a.sweep), "joint_names": list(z["joint_names"]), "axes": {}}
    for i,joint in enumerate(z["joint_names"]):
        q = z["q"][:,i]
        tracking = "readback" in z
        cmd = z["goals" if tracking else "goal"][:,i]
        # Reserve the large negative reversal and the return to zero in the
        # encoder-target sweep. The older register sweep has seven phases.
        split = 3 if tracking else 4
        train = (z["axis"]==i) & (z["phase"]<split)
        held = (z["axis"]==i) & (z["phase"]>=split)
        # Coarse-to-fine multi-start fit. The hidden plateau is propagated
        # across reversals, without resetting it at every command.
        rng = np.random.default_rng(85)
        lo = np.array([-5., .05, .1, 0.])
        hi = np.array([5., 8., 1., 3.])
        population = rng.uniform(lo, hi, size=(2048, 4))
        x, y = cmd[train], q[train]
        for stage in range(5):
            lower, width, follow, delay = population.T
            lags = np.rint(delay).astype(int) + 1
            est = np.full(len(lags), y[0])
            mse = np.zeros(len(lags))
            for tick, actual in enumerate(y):
                boundary = x[np.maximum(0,tick-lags)] + lower
                est += follow * (np.clip(est, boundary, boundary + width) - est)
                mse += (est-actual)**2 / len(y)
            best = np.argsort(mse)[:32]
            params = population[best[0]].copy()
            train_mse = mse[best[0]]
            children = np.repeat(population[best], 64, axis=0)
            children += rng.normal(size=children.shape)*(hi-lo)*(.10 * .46**stage)
            population = np.vstack([population[best],np.clip(children,lo,hi)])
        lower,width,follow,delay = params
        pred = simulate(params,q[held][0],cmd[held])
        err = pred-q[held]
        row = dict(lower_deg=lower,upper_deg=lower+width,follow=follow,delay_ticks=int(round(delay)),
                   train_rmse_deg=np.sqrt(train_mse),holdout_rmse_deg=np.sqrt(np.mean(err**2)),
                   holdout_max_error_deg=np.max(abs(err)),holdout_fixed_rmse_deg=np.sqrt(np.mean((q[held]-q[held][0])**2)))
        result["axes"][joint]=row
        print(joint, {k:round(v,2) for k,v in row.items()}, flush=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=="__main__":
    main()
