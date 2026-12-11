"""Train DDPG+BC for the ForceP2 approach/alignment segment.

The policy sees the same state as the physical deployment: by default the 6-D
explicit goal error (``ep``, ``eq``) that proved robust when servoing the
MuJoCo robot; ``--state-mode ego21`` switches to the paper's 21-D ego-centric
absolute state (the A1 ablation).  The action is always a 6-D relative
end-effector action (2 mm / 10 deg per step).  Expert demonstrations are
straight Cartesian/slerp approaches to the scripted surgeon grasp, i.e.
exactly the local behaviour the scripted demo uses during
``approach1``/``align1``.  The physical grasp/release remain scripted.
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch

torch.set_num_threads(4)

from ddpg_bc import DDPGBC, ReplayBuffer
from forcep_align_env import ForcepAlignEnv


def collect_demos(env: ForcepAlignEnv, n_demos: int, buf: ReplayBuffer,
                  seed: int = 0):
    rng = np.random.default_rng(seed)
    ok = 0
    for i in range(n_demos):
        env.reset(seed=int(rng.integers(0, 10**9)))
        path = env.expert_path(rng)
        if path is None:
            continue
        s = env.state()
        steps = []
        done = False
        info = {}
        for p, q in path:
            a = env.make_action(p, q)
            s2, r, done, info = env.step(a)
            steps.append((s, a, r, s2, float(done)))
            s = s2
            if done:
                break
        if info.get("success"):
            ok += 1
            for tr in steps:
                buf.add(*tr)
    return ok


def evaluate(env: ForcepAlignEnv, agent: DDPGBC, seeds):
    succ, perr, rerr, steps = [], [], [], []
    for sd in seeds:
        env.reset(seed=int(sd))
        s = env.state()
        info = {}
        while True:
            a = agent.act(s)
            s, r, done, info = env.step(a)
            if done:
                break
        succ.append(float(info["success"]))
        perr.append(info["pos_err"] * 1000.0)
        rerr.append(np.rad2deg(info["rot_err"]))
        steps.append(env.t)
    return {
        "success": float(np.mean(succ)),
        "pos_mm": float(np.mean(perr)),
        "rot_deg": float(np.mean(rerr)),
        "steps": float(np.mean(steps)),
        "worst_pos_mm": float(np.max(perr)),
        "worst_rot_deg": float(np.max(rerr)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=3000)
    ap.add_argument("--demo-steps", type=int, default=None)
    ap.add_argument("--bc-steps", type=int, default=30000)
    ap.add_argument("--bc-lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--demo-batch", type=int, default=64)
    ap.add_argument("--bc-coef", type=float, default=0.05)
    ap.add_argument("--q-coef", type=float, default=1.0)
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--action-penalty", type=float, default=1e-3)
    ap.add_argument("--q-clip", type=float, default=5.0)
    ap.add_argument("--noise", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-seeds", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/forcep_align")
    ap.add_argument("--bc-only", action="store_true")
    ap.add_argument("--state-mode", default="err6", choices=["err6", "ego21"],
                    help="policy state: 6-D goal error (default, physical "
                         "deployment) or the paper's 21-D ego-centric state "
                         "(ablation A1)")
    ap.add_argument("--reward-mode", default="dense", choices=["dense", "sparse"],
                    help="dense error shaping (default) or sparse (ablation A4)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = ForcepAlignEnv(seed=args.seed, state_mode=args.state_mode,
                         reward_mode=args.reward_mode)
    sd = env.state_dim
    demo_buf = ReplayBuffer(max(200_000, args.demos * 120), sd, 6)
    buf = ReplayBuffer(200_000, sd, 6)

    t0 = time.time()
    ok = collect_demos(env, args.demos, demo_buf, seed=args.seed)
    print(f"demos: {ok}/{args.demos} successful, {len(demo_buf)} transitions "
          f"({time.time() - t0:.1f}s)")

    agent = DDPGBC(sd, 6, device=args.device, action_penalty=args.action_penalty,
                   bc_coef=args.bc_coef, q_clip=args.q_clip,
                   q_coef=args.q_coef, actor_lr=args.actor_lr,
                   seed=args.seed)
    t0 = time.time()
    loss = agent.bc_pretrain(demo_buf, args.bc_steps, args.batch, rng,
                             lr=args.bc_lr)
    print(f"BC pretrain: loss={loss:.5f} ({time.time() - t0:.1f}s)")
    ev = evaluate(env, agent, range(1000, 1000 + args.eval_seeds))
    print("BC-only eval:", {k: round(v, 4) for k, v in ev.items()})
    agent.save(os.path.join(args.out, "bc.pt"))
    best = ev["success"] - 1e-4 * ev["pos_mm"] - 1e-4 * ev["rot_deg"]
    # Keep the BC policy as the initial best; DDPG must beat it to replace it.
    agent.save(os.path.join(args.out, "best.pt"))

    if args.bc_only:
        return

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "success", "pos_mm", "rot_deg", "steps",
                    "worst_pos_mm", "worst_rot_deg", "critic", "actor", "bc"])
        w.writerow([0, ev["success"], ev["pos_mm"], ev["rot_deg"], ev["steps"],
                    ev["worst_pos_mm"], ev["worst_rot_deg"], "", "", ""])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        n_ok = 0
        for _ in range(args.episodes):
            env.reset(seed=int(rng.integers(0, 10**9)))
            s = env.state()
            while True:
                a = agent.act(s, noise=args.noise, rng=rng)
                s2, r, done, info = env.step(a)
                buf.add(s, a, r, s2, float(done))
                s = s2
                if done:
                    n_ok += int(info["success"])
                    break
        cl = al = bl = 0.0
        for _ in range(args.updates):
            cl, al, bl = agent.update(buf, demo_buf, args.batch,
                                      args.demo_batch, rng)
            agent.soft_update()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = evaluate(env, agent, range(1000, 1000 + args.eval_seeds))
            score = ev["success"] - 1e-4 * ev["pos_mm"] - 1e-4 * ev["rot_deg"]
            if score > best:
                best = score
                agent.save(os.path.join(args.out, "best.pt"))
            print(f"epoch {epoch:3d}: train_succ={n_ok}/{args.episodes} "
                  f"eval_succ={ev['success']:.3f} pos={ev['pos_mm']:.3f}mm "
                  f"rot={ev['rot_deg']:.3f}deg steps={ev['steps']:.1f} "
                  f"({time.time() - t0:.1f}s)")
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch, ev["success"], ev["pos_mm"], ev["rot_deg"],
                    ev["steps"], ev["worst_pos_mm"], ev["worst_rot_deg"],
                    float(cl), float(al), float(bl)])
    agent.save(os.path.join(args.out, "last.pt"))
    print("done")


if __name__ == "__main__":
    main()
