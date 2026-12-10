"""Train the PPO controller (true ball state, no camera). Recipe for the released weights: README.

    uv run python -m sim.train_controller --name my_controller --act-hist 3 --grip-rot -90

One iteration: rollout (steps x all envs) -> GAE -> PPO update -> log -> checkpoint. Writes outputs/controller/<name>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from sim.ppo import ActorCritic, compute_gae, ppo_update
from sim.vec_env import VecBalanceEnv

OUT = Path(__file__).parent.parent / "outputs" / "controller"


def save(obj, path: Path):
    """Write to a temp file, then rename: a crash mid-write cannot corrupt the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="controller_dev")
    p.add_argument("--iters", type=int, default=None, help="total iterations (default 500; on --resume the saved value)")
    p.add_argument("--steps", type=int, default=128, help="steps per env per iteration")
    p.add_argument("--brake-prior", action="store_true", help="initialize the retention actor from archived speed-brake decisions")
    p.add_argument("--measured-domain", action="store_true", help="include measured seven-point fan profiles in retention training")
    p.add_argument("--motion-residual", action="store_true", help="PPO adjustments to the speed brake with uncertain breakaway")
    p.add_argument("--fan-recovery", action="store_true", help="five-axis PPO on the measured fan with a push after rest")
    p.add_argument("--fan-variations", choices=["none", "all"], default="none",
                   help="vary table tilt, same-target servo return and surface curvature together")
    p.add_argument("--recovery-step-rad", type=float, default=0.004, help="maximum per-axis increment for fan-recovery PPO")
    p.add_argument("--command-span-deg", type=float, default=0., help="train a five-axis equilibrium policy around the handover holding goals")
    p.add_argument("--recorded-camera", action="store_true", help="replay measured wrist-camera timing and position noise in fan-recovery")
    p.add_argument("--training-contact-speed", choices=["tray", "world"], default="tray", help="reference frame for rolling resistance during five-axis training")
    p.add_argument("--mjwarp-worlds", type=int, help="simulate this many five-axis recovery worlds in parallel on CUDA")
    p.add_argument("--initial-std", type=float, default=0.5, help="initial PPO action exploration standard deviation")
    p.add_argument("--init-controller", type=Path, help="initialize five-axis recovery PPO with original-format network weights")
    p.add_argument("--retention", action="store_true", help="two-wrist physical fan retention task")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=0.1, help="rewards are multiplied by this for learning (logs stay unscaled)")
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--no-domain-rand", action="store_true")
    p.add_argument("--max-latency", type=int, default=None, help="randomized control latency 0..N extra steps")
    p.add_argument("--act-hist", type=int, default=None, help="past actions in the obs")
    p.add_argument("--home-penalty", type=float, default=0.0, help="reward -= this * sum(((q - home)/20deg)^2): keeps the arm near home")
    p.add_argument("--servo-rand", action="store_true", help="randomize servo stiffness, damping and force limit per episode")
    p.add_argument("--ball-noise", type=float, default=None, help="estimator-like error on the ball obs, scale U(0.5, 1.5) x this per episode (1 = as measured)")
    p.add_argument("--grip-rot", type=float, default=0.0, help="paddle grip angle (real grip: -90 = blade seen edge-on by the wrist camera)")
    p.add_argument("--session-center", help="local fan session .npz: recorded home, holding goals, elbow equilibrium and fitted wrist")
    p.add_argument("--measured-mount", action="store_true", help="use the laser-constrained fan mount and fitted camera with --session-center")
    p.add_argument("--residual-tilt-deg", type=float, help="initial elevation limit on each tray axis; 20%% level starts. 0 = always level; omit for native model gravity")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-entity", default=None, help="wandb username or team (needed if the account has no default entity)")
    p.add_argument("--wandb-resume", action="store_true", help="on --resume, continue the existing wandb run instead of starting a new one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <name>/last.pt (same --name); keeps the saved hyperparameters")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(2)  # the CPU cores belong to the simulators
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = OUT / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = None
    if a.resume:
        if not (run_dir / "last.pt").exists():
            raise SystemExit(f"--resume: {run_dir / 'last.pt'} not found")
        ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        keep = {"iters", "save_every", "wandb", "wandb_entity", "wandb_resume", "resume", "workers", "envs_per_worker", "name"}  # may differ from the first launch
        for k, v in ckpt["args"].items():
            if k not in keep:
                setattr(a, k, v)
        a.iters = a.iters or ckpt["args"]["iters"]
        if ckpt["iter"] >= a.iters:
            raise SystemExit(f"already at iteration {ckpt['iter']} of {a.iters}; pass a larger --iters to train further")
    if a.act_hist is None:
        a.act_hist = 3 if a.fan_recovery else 1
    if a.max_latency is None:
        a.max_latency = 4 if a.fan_recovery else 2
    if a.ball_noise is None:
        a.ball_noise = 0.12 if a.fan_recovery else 0.
    if a.residual_tilt_deg is not None and not 0 <= a.residual_tilt_deg < 45:
        p.error("--residual-tilt-deg must be in [0, 45)")
    if a.session_center and (not Path(a.session_center).is_file() or a.grip_rot != 0):
        p.error("--session-center requires a readable local session file and --grip-rot 0")
    if a.measured_mount and not a.session_center:
        p.error("--measured-mount requires --session-center")
    if a.mjwarp_worlds is not None and (not a.fan_recovery or a.mjwarp_worlds < 1 or dev.type != "cuda"):
        p.error("--mjwarp-worlds requires --fan-recovery, CUDA and a positive world count")
    if a.recorded_camera and (not a.fan_recovery or a.ball_noise <= 0):
        p.error("--recorded-camera requires --fan-recovery and a positive --ball-noise")
    a.iters = a.iters or 500
    start_it = ckpt["iter"] if ckpt else 0
    if a.fan_variations != "none" and not a.fan_recovery:
        p.error("--fan-variations requires --fan-recovery")
    if a.command_span_deg and not (a.fan_recovery and np.isfinite(a.command_span_deg)
                                   and np.radians(a.command_span_deg) >= a.recovery_step_rad):
        p.error("--command-span-deg requires fan recovery and must cover one action increment")
    if a.fan_recovery:
        if a.retention or a.session_center or a.residual_tilt_deg is not None or a.grip_rot:
            p.error("--fan-recovery uses its own measured poses and the five-axis action space")
        if not 0 < a.recovery_step_rad <= 0.04:
            p.error("--recovery-step-rad must be positive and at most the original 0.04 radians")
        a.action_scale = a.recovery_step_rad
    if a.init_controller:
        if not a.fan_recovery:
            p.error("--init-controller requires --fan-recovery")
        a.init_controller = str(a.init_controller)
    (run_dir / "args.json").write_text(json.dumps(vars(a), indent=1))

    session_settings = dict(tray="fan", wrist_model="my_follower", session_center=a.session_center,
                            session_elbow_bias=True) if a.session_center else {}
    if a.fan_recovery:
        session_settings.update(fan_recovery=True, action_scale=a.action_scale, recorded_camera=a.recorded_camera,
                                contact_speed=a.training_contact_speed, variations=a.fan_variations, command_span_deg=a.command_span_deg)
    if a.brake_prior and not (a.retention and a.measured_domain):
        p.error("--brake-prior requires --retention --measured-domain")
    if a.motion_residual:
        if not (a.retention and a.measured_domain) or a.brake_prior:
            p.error("--motion-residual requires --retention --measured-domain without --brake-prior")
        session_settings["motion_residual"] = True
    if a.brake_prior or a.motion_residual:
        session_settings["mirrored_profiles"] = True
    if a.measured_domain:
        if not a.retention:
            p.error("--measured-domain requires --retention")
        session_settings["measured_domain"] = True
    if a.mjwarp_worlds:
        from sim.fan_recovery_warp import FanRecoveryWarp
        env = FanRecoveryWarp(a.mjwarp_worlds, seed=a.seed*1000 + start_it*50,
                              training=True, act_hist=a.act_hist, ball_noise=a.ball_noise,
                              max_latency=a.max_latency, action_scale=a.action_scale,
                              recorded_camera=a.recorded_camera, contact_speed=a.training_contact_speed,
                              variations=a.fan_variations, command_span_deg=a.command_span_deg)
    else:
        env = VecBalanceEnv(a.workers, a.envs_per_worker, retention=a.retention, seed=a.seed * 1000 + start_it * 50, domain_rand=not a.no_domain_rand,
                            max_latency=a.max_latency, act_hist=a.act_hist, grip_rot_deg=a.grip_rot,
                            home_penalty=a.home_penalty, servo_rand=a.servo_rand, ball_noise=a.ball_noise,
                            residual_tilt_deg=a.residual_tilt_deg, measured_mount=a.measured_mount, **session_settings)
    N, T = env.n_envs, a.steps
    print(f"PPO on {dev}, {N} worlds, {T*N} samples/update, physics={'MJWarp' if a.mjwarp_worlds else 'native MuJoCo'}", flush=True)
    if not np.isfinite(a.initial_std) or a.initial_std <= 0:
        p.error("--initial-std must be finite and positive")
    ac = ActorCritic(env.obs_dim, env.act_dim, init_std=a.initial_std,
                     balanced_commands=bool(a.command_span_deg)).to(dev)
    if a.init_controller and not ckpt:
        # Transfer the policy mean. The previous value function and exploration
        # variance describe a different reward and task.
        source = torch.load(a.init_controller, map_location=dev, weights_only=True)["model"]
        ac.actor.load_state_dict({k.removeprefix("actor."): v for k, v in source.items() if k.startswith("actor.")})
    if a.brake_prior and not ckpt:
        from sim.retention_prior import initialize
        print(f"Initial brake distillation loss {initialize(ac.actor,a.seed,dev):.4f}",flush=True)
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    if ckpt:
        ac.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        print(f"resumed {a.name} at iteration {start_it} ({ckpt['steps']/1e6:.2f}M steps), training to iteration {a.iters}")
    if a.wandb:
        try:  # a wandb problem (or wandb not installed) must not kill the run: fall back to log.csv
            import wandb
            cont =bool(ckpt and a.wandb_resume)
            wandb.init(project="so101-balance", entity=a.wandb_entity, name=a.name if not ckpt or cont else a.name + "-resumed",
                       id=a.name if (cont or not ckpt) else None, resume="must" if cont else None, config=vars(a), dir=str(run_dir))
        except Exception as e:
            print(f"WARNING: wandb disabled ({type(e).__name__}: {str(e)[:200]}). Continuing with log.csv only.", flush=True)
            a.wandb = False
    log_path = run_dir / "log.csv"
    writer = None
    if ckpt and log_path.exists():  # resume: append with the same columns
        header = log_path.read_text().splitlines()[0].split(",")
        csv_f = open(log_path, "a", newline="")
        writer = csv.DictWriter(csv_f, fieldnames=header, extrasaction="ignore")
    else:
        csv_f = open(log_path, "w", newline="")

    if a.retention:
        env.set_curriculum(start_it / a.iters)
    obs = env.reset()
    recent = deque(maxlen=200)  # stats of the last finished episodes
    total0 = ckpt["steps"] if ckpt else 0
    t0, total = time.time(), total0
    best = ckpt.get("best", -1.0) if ckpt else -1.0
    for it in range(start_it + 1, a.iters + 1):
        if a.retention:
            env.set_curriculum((it-1) / a.iters)
        for g in opt.param_groups:  # linear lr decay to 0
            g["lr"] = a.lr * (1 - (it - 1) / a.iters)

        # 1. rollout
        B = dict(obs=np.zeros((T, N, env.obs_dim), np.float32), act=np.zeros((T, N, env.act_dim), np.float32),
                 logp=np.zeros((T, N), np.float32), val=np.zeros((T, N), np.float32), rew=np.zeros((T, N), np.float32),
                 done=np.zeros((T, N), np.float32), vnext=np.zeros((T, N), np.float32))
        final_idx, final_obs = [], []
        for t in range(T):
            o = torch.as_tensor(obs, device=dev)
            act, logp, val = ac.act(o)
            act_np = act.cpu().numpy()
            nobs, rew, term, trunc, fobs, eps = env.step(act_np)
            B["obs"][t], B["act"][t], B["logp"][t], B["val"][t] = obs, act_np, logp.cpu().numpy(), val.cpu().numpy()
            B["rew"][t] = rew * a.reward_scale
            B["done"][t] = term | trunc
            for i in np.flatnonzero(trunc & ~term):  # time limit: bootstrap from the true last state
                final_idx.append((t, i)); final_obs.append(fobs[i])
            recent.extend(eps)
            obs = nobs
        total += T * N

        # 2. advantages
        with torch.no_grad():
            v_all = ac.value(torch.as_tensor(np.concatenate([B["obs"][1:], obs[None]]), device=dev)).cpu().numpy()
            B["vnext"][:] = np.where(B["done"] > 0, 0.0, v_all)  # ball fell -> 0; time-limit entries fixed below
            if final_obs:
                vf = ac.value(torch.as_tensor(np.stack(final_obs), device=dev)).cpu().numpy()
                for (t, i), v in zip(final_idx, vf):
                    B["vnext"][t, i] = v
        adv, ret = compute_gae(B["rew"], B["val"], B["vnext"], B["done"], a.gamma, a.lam)

        # 3. PPO update
        flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=dev)
        batch = dict(obs=flat(B["obs"]), act=flat(B["act"]), logp=flat(B["logp"]), adv=flat(adv), ret=flat(ret))
        s = ppo_update(ac, opt, batch, ent_coef=a.ent_coef)

        # 4. logging
        row = dict(iter=it, steps=total, fps=int((total - total0) / (time.time() - t0)), std=float(ac.log_std.exp().mean().detach()), **s)
        nan = float("nan")  # every column exists from the first row, even before an episode has finished
        row.update(ep_return=nan, ep_len=nan, success=nan, **{f"success_lat{L}": nan for L in range(a.max_latency + 1)})
        if recent:
            row.update(ep_return=float(np.mean([e["ret"] for e in recent])), ep_len=float(np.mean([e["length"] for e in recent])),
                       success=float(np.mean([e["success"] for e in recent])))
            for L in range(a.max_latency + 1):
                es = [e["success"] for e in recent if e["latency"] == L]
                row[f"success_lat{L}"] = float(np.mean(es)) if es else float("nan")
        if writer is None:
            writer = csv.DictWriter(csv_f, fieldnames=list(row)); writer.writeheader()
        writer.writerow(row); csv_f.flush()
        if a.wandb:
            wandb.log(row, step=total)
        if it % 10 == 0 or it == 1:
            eta = (time.time() - t0) / (it - start_it) * (a.iters - it) / 60
            print(f"[{'#' * int(20 * it / a.iters):<20}] {100 * it / a.iters:3.0f}% eta {eta:4.0f} min | it {it:4d}/{a.iters} steps {total/1e6:5.2f}M fps {row['fps']:5d} | ret {row.get('ep_return', float('nan')):7.1f} len {row.get('ep_len', float('nan')):5.0f} "
                  f"succ {row.get('success', float('nan')):.2f} ({' '.join(f'lat{L} {row.get(f'success_lat{L}', float('nan')):.2f}' for L in range(a.max_latency + 1))}) "
                  f"| kl {s['kl']:.4f} clip {s['clipfrac']:.2f} std {row['std']:.2f}", flush=True)

        # 5. checkpoints
        if it % a.save_every == 0 or it == a.iters:
            if recent and row["success"] >= best and len(recent) >= 100:
                best = row["success"]
                save(dict(model=ac.state_dict(), args=vars(a), iter=it, steps=total), run_dir / "best.pt")
            if a.retention or a.fan_recovery:
                save(dict(model=ac.state_dict(), args=vars(a), iter=it, steps=total),
                     run_dir / f"candidate-{it:04d}.pt")
            save(dict(model=ac.state_dict(), opt=opt.state_dict(), args=vars(a), iter=it, steps=total, best=best), run_dir / "last.pt")
    env.close()
    print(f"done: {total/1e6:.2f}M steps in {(time.time()-t0)/60:.1f} min, checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
