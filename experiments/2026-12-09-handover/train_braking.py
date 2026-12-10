"""Fine-tune the original five-action PPO on the measured handover servo response."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from sim.handover_roll import HandoverRoll, SinglePushTask
from sim.fan_tray import RETURN_RADIUS_MM
from sim.policies import load_controller
from sim.ppo import ActorCritic, compute_gae, ppo_update
from sim.train_controller import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--play", default="outputs/real-handover/play-calibration.json")
    p.add_argument("--stationary", default="logs/real_145643.npz")
    p.add_argument("--seed", type=int, default=7143)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--loaded-variation", action="store_true", help="include the later real preloads and stronger breakaway")
    p.add_argument("--register-limit", type=float, help="loaded tracking range in degrees around the holding register")
    p.add_argument("--tracking-plant", type=Path, help="simulate a held-out measured plant and its .18 degree register step")
    p.add_argument("--tracking-obs", action="store_true", help="condition PPO on persistent ball offset and loaded encoder/register differences")
    p.add_argument("--raw-increment", action="store_true", help="learn five direct increments with the pending five targets as input")
    p.add_argument("--long-credit", action="store_true", help="use 192-tick rollouts and train through long post-push holds")
    p.add_argument("--single-push", action="store_true", help="train on one settled push, a continuous >10 s return, and >60 s retention from settling")
    p.add_argument("--measured-roll", action="store_true", help="include the rolling field fitted from three hand-free recordings")
    p.add_argument("--plateau-log",type=Path,help="train also from the two verified hand-free rests in real_160015")
    p.add_argument("--rest-slope-reward",action="store_true",help="credit an inward requested tray slope during measured servo delay at a stranded ball")
    p.add_argument("--breakaway-reward", action="store_true", help="reward inward slope at a stuck off-center ball and penalize projected overshoot")
    p.add_argument("--horizon", type=float, default=75.)
    p.add_argument("--lr", type=float, default=.00022)
    p.add_argument("--std", type=float, default=.16)
    a = p.parse_args()
    if a.single_push and (a.plateau_log or a.eval):
        p.error("--single-push trains from the center; use the normal held-out evaluation separately")
    rests = []
    if a.plateau_log:
        if a.plateau_log.name != "real_160015.npz":
            p.error("the two labeled hand-free intervals belong to real_160015.npz")
        with np.load(a.plateau_log) as z:
            for start, end in [(13.,15.),(18.4,20.)]:
                rows = (z["t"]>=start) & (z["t"]<=end)
                rests.append((np.median(z["est"][rows,:2],axis=0)*80.,
                              np.median(z["q"][rows],axis=0)-z["home_deg"],
                              np.median(z["tgt"][rows],axis=0),
                              np.median(z["register_goal_deg"][rows],axis=0)-z["home_deg"],
                              z["hold_goal_deg"]-z["home_deg"]))
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    ac = load_controller(a.initial).to(dev)
    args = ac.train_args.copy()
    if a.tracking_obs and not args.get("tracking_obs"):
        if a.eval or not args.get("command_span_deg"):
            p.error("new observation channels must be trained from a bounded five-axis checkpoint")
        old = ac.state_dict()
        ac = ActorCritic(old["critic.0.weight"].shape[1]+7, balanced_commands=True).to(dev)
        for key in ("actor.0.weight", "critic.0.weight"):
            weight = old[key]
            extra = weight.new_zeros(weight.shape[0], 7)
            old[key] = (torch.cat((weight, extra), 1) if key.startswith("actor")
                        else torch.cat((weight[:,:-5], extra, weight[:,-5:]), 1))
        ac.load_state_dict(old)
        args["tracking_obs"] = True
    if a.raw_increment and not args.get("raw_increment"):
        if a.eval or not args.get("command_span_deg"):
            p.error("train the raw incremental actor from a bounded five-axis checkpoint")
        old = ac.state_dict()
        ratio = float(np.radians(args["command_span_deg"])/args["action_scale"])
        ac = ActorCritic(old["critic.0.weight"].shape[1], balanced_commands=True, increment_ratio=ratio).to(dev)
        weight = old["actor.0.weight"]
        old["actor.0.weight"] = torch.cat((weight, weight.new_zeros(weight.shape[0],5)), 1)
        ac.load_state_dict(old)
        args["raw_increment"] = True
    env = HandoverRoll.from_files(a.worlds, a.seed, a.play, a.stationary,
                                  span_deg=args['command_span_deg'], step_rad=args['action_scale'],
                                  loaded_variation=a.loaded_variation, register_limit=a.register_limit,
                                  tracking_plant=json.loads(a.tracking_plant.read_text()) if a.tracking_plant else None,
                                  tracking_obs=args.get("tracking_obs", False), breakaway_reward=a.breakaway_reward,
                                  measured_roll=a.measured_roll, rest_slope_reward=a.rest_slope_reward)
    settings = dict(seed=a.seed, play=a.play, stationary=a.stationary, worlds=a.worlds,
                    initial=str(a.initial), lr=a.lr, initial_std=a.std, loaded_variation=a.loaded_variation,
                    register_limit=a.register_limit, tracking_plant=str(a.tracking_plant) if a.tracking_plant else None,
                    breakaway_reward=a.breakaway_reward, breakaway_reward_version=2 if a.breakaway_reward else None,
                    long_credit=a.long_credit, measured_roll=a.measured_roll,
                    plateau_log=str(a.plateau_log) if a.plateau_log else None, rest_slope_reward=a.rest_slope_reward)
    if a.single_push:
        settings.update(single_push=True, return_radius_mm=RETURN_RADIUS_MM, center_dwell_required_s=10., retention_required_s=60., retention_origin="settled")
    if a.eval:
        stats = evaluate(env, ac, a.horizon, dev)
        result = dict(checkpoint=str(a.initial), horizon_s=a.horizon, **settings, **stats)
        a.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k:v for k,v in result.items() if k != 'trials'}), flush=True)
        return
    a.output.mkdir(parents=True, exist_ok=True)
    ac.train()
    ac.log_std.data.fill_(np.log(a.std))
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    T, N = (192 if a.long_credit else 48), env.count
    rng = np.random.default_rng(a.seed + 1)
    # Randomize the time within a rollout at which independent hand nudges occur.
    push_at = rng.integers(3, 52, N)
    lengths = rng.integers(150, 320, N)
    task = SinglePushTask(N) if a.single_push else None
    if task is not None:
        push_at[:] = rng.integers(30, 91, N)
        lengths[:] = 2250
        total_pushed = total_returns = total_success = 0
    for it in range(1, a.updates + 1):
        batch = {k: [] for k in ('obs','act','logp','val','rew','done','vnext')}
        for _ in range(T):
            push_rows = (task.observe_before_step(env.p, env.clock, push_at) if task is not None
                         else np.flatnonzero(env.clock == push_at))
            env.push(push_rows)
            o = torch.from_numpy(env.observation()).to(dev)
            act, logp, v = ac.act(o)
            reward, term = env.step(act.cpu().numpy())
            if task is not None:
                task.observe_after_step(env.p)
                # Maintain positive credit once the ball actually returned. A crossing
                # or a quiet pre-push pose earns no time toward this bonus.
                holding = task.center_samples > 0
                total_pushed += len(push_rows)
                total_returns += np.count_nonzero((task.center_samples == 1) & ~term)
                total_success += np.count_nonzero(task.success & ~term)
                reward += holding * (2. + np.minimum(task.center_samples / 300., 1.))
                reward += 20. * (task.success & ~term)
                failed_settle = ~task.pushed & (env.clock >= 180)
                reward -= 15. * failed_settle
                term |= failed_settle | task.success
            trunc = env.clock >= lengths
            ended = term | trunc
            with torch.no_grad():
                next_v = ac.value(torch.from_numpy(env.observation()).to(dev)).cpu().numpy()
            for k, x in zip(batch, (o.cpu().numpy(),act.cpu().numpy(),logp.cpu().numpy(),v.cpu().numpy(),
                                    reward * .15,ended,np.where(term, 0., next_v)), strict=True):
                batch[k].append(x)
            idx = np.flatnonzero(ended)
            if len(idx):
                env.reset(idx)
                if task is not None:
                    task.reset(idx)
                    push_at[idx] = rng.integers(30, 91, len(idx))
                    continue
                if a.loaded_variation:
                    # Include stationary errors of the size seen after a real push.
                    stranded = idx[rng.random(len(idx)) < .28]
                    angle = rng.uniform(-np.pi, np.pi, len(stranded))
                    length = rng.uniform(6., 45. if a.register_limit else 29., (len(stranded),1))
                    env.p[stranded] = length * np.column_stack((np.cos(angle),np.sin(angle)))
                    env.camhist[stranded] = env.p[stranded,None]
                    env.camera[stranded] = env.p[stranded]
                push_at[idx] = rng.integers(3, 52, len(idx))
                lengths[idx] = rng.integers(150, 320, len(idx))
                if a.breakaway_reward:
                    lengths[idx] = rng.integers(240, 600, len(idx))
                    if a.loaded_variation:
                        push_at[stranded] = -1
                if a.long_credit:
                    lengths[idx] = rng.integers(450, 2251, len(idx))
                if rests:
                    choices = rng.choice(3,len(idx),p=[.30,.30,.40])
                    for group, rest in enumerate(rests):
                        restored = env.restore_rest(idx[choices==group], *rest)
                        push_at[restored] = -1
        b = {k:np.asarray(x) for k,x in batch.items()}
        gamma, lam = (.998, .987) if a.long_credit else (.992, .96)
        b['adv'], b['ret'] = compute_gae(b['rew'], b['val'], b['vnext'], b['done'], gamma, lam)
        data = {k:torch.from_numpy(b[k].reshape(T*N, *b[k].shape[2:])).to(dev)
                for k in ('obs','act','logp','adv','ret')}
        opt.param_groups[0]['lr'] = a.lr * (1. - .8 * (it - 1) / a.updates)
        diag = ppo_update(ac,opt,data,epochs=6,minibatches=8,target_kl=.022)
        if it % 10 == 0 or it == 1:
            print(f"{it} steps={it*T*N} mean_reward={b['rew'].mean()/.15:.3f} kl={diag['kl']:.4f}", flush=True)
            if task is not None:
                print(f"cumulative settled pushes={total_pushed} center entries={total_returns} "
                      f"both duration targets={total_success}", flush=True)
        if it % 20 == 0 or it == a.updates:
            save(dict(model=ac.state_dict(), args=dict(args, handover_braking=settings), iter=it,
                      steps=it*T*N), a.output / f"candidate-{it:04d}.pt")


@torch.no_grad()
def evaluate(env, ac, seconds, dev, *, push_speed_range_mm_s=None):
    n = env.count
    alive = np.ones(n, bool)
    exited = np.zeros(n, bool)
    peak = np.zeros(n)
    longest, run = np.zeros(n, int), np.zeros(n, int)
    post_center = np.zeros(n, int)
    return_time = np.full(n, np.nan)
    warmup = deque(maxlen=31)
    settled = np.zeros(n,bool)
    first_settled_tick = np.full(n, -1)
    retained_ticks = np.zeros(n, int)
    low, high = (35., 135. if env.register_limit else 85.) if push_speed_range_mm_s is None else push_speed_range_mm_s
    if not np.isfinite([low, high]).all() or not 0 < low <= high:
        raise ValueError("expected a positive ordered range of push speeds in mm/s")
    speeds = np.linspace(low, high, n)
    angles = (np.arange(n) * 2.399963 + env.rng.uniform(-.02, .02, n)) % (2 * np.pi)
    for tick in range(round(30 * seconds)):
        if tick <= 60:
            warmup.append(env.p.copy())
        if 30 <= tick <= 60:
            path = np.asarray(warmup)
            settled = (alive & (np.linalg.norm(path,axis=2).max(0)<=10.)
                       & (np.linalg.norm(np.diff(path,axis=0),axis=2).sum(0)<2.)
                       & (np.linalg.norm(path[-1]-path[-7],axis=1)<.4))
            first_settled_tick = np.where(settled & (first_settled_tick < 0), tick, first_settled_tick)
        if tick == 60:
            env.push(env.rows, speeds, angles)
        act = ac.dist(torch.from_numpy(env.observation()).to(dev)).mean.cpu().numpy()
        _, term = env.step(act)
        r = np.linalg.norm(env.p,axis=1)
        alive &= ~term
        retained_ticks += alive & (first_settled_tick >= 0)
        if tick >= 60:
            exited |= (r > RETURN_RADIUS_MM) & alive
            peak = np.where(alive, np.maximum(r,peak), peak)
            center = alive & (r <= RETURN_RADIUS_MM)
            run = np.where(center & exited, run + 1, 0)
            longest = np.maximum(longest,run)
            post_center += center
            hit = (run >= 30) & ~np.isfinite(return_time)
            return_time[hit] = (tick - 60 - 29) / 30
        if term.any():
            env.reset(np.flatnonzero(term))
    longest_s = np.maximum(longest - 1, 0) / 30
    held = alive & (longest_s > 60.)
    passed = settled & exited & (longest_s > 10.) & (retained_ticks > 1800)
    trials = [dict(angle_deg=np.degrees(angles[i]), speed_mm_s=speeds[i],
                   survived=bool(alive[i]), settled_before_push=bool(settled[i]), exited=bool(exited[i]), peak_mm=peak[i],
                   first_return_s=None if np.isnan(return_time[i]) else return_time[i],
                   longest_center_s=longest_s[i], post_push_center_s=post_center[i]/30,
                   retained_from_settled_s=retained_ticks[i]/30, passed_center_and_retention=bool(passed[i])) for i in env.rows]
    return dict(survived=int(alive.sum()), exited=int(exited.sum()), returned=int(np.isfinite(return_time).sum()),
                strict_over_60s=int(held.sum()), passed_center_and_retention=int(passed.sum()),
                settled_before_push=int(settled.sum()), settled_strict_over_60s=int((settled & held).sum()),
                median_center_s=float(np.median(post_center)/30), trials=trials)


if __name__ == '__main__':
    main()
