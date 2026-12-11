"""Train / evaluate the DDPG+BC needle-regrasping reproduction.

Paper-scale example (long):
    python train.py --paper-scale --out runs/paper

Fast reproduction used in this workspace:
    python train.py --epochs 40 --iters 5 --episodes 3 --updates 100 \
                    --prefill-demos 600 --test-episodes 60 --out runs/fast

The script prints one line per epoch and writes ``log.csv`` + ``best.pt``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from ddpg_bc import DDPGBC, ReplayBuffer
from needle_env import (
    ACTION_DIM, ACTION_P_SCALE, ACTION_R_SCALE, MAX_STEPS, STATE_DIM,
    NeedleRegraspEnv, compose,
)


def make_action(env, next_p, next_q) -> np.ndarray:
    """Normalised action that takes the regrasping EE to (next_p, next_q)."""
    p_t, q_t = compose(env.p_eg_n, env.q_eg_n, next_p, next_q)
    dp = p_t - env.p_eg_er
    dq = Rot.from_quat(q_t) * Rot.from_quat(env.q_eg_er).inv()
    return np.clip(np.concatenate([
        dp / ACTION_P_SCALE, dq.as_rotvec() / ACTION_R_SCALE,
    ]), -1.0, 1.0).astype(np.float32)


def replay_demo(env: NeedleRegraspEnv, path, buf: ReplayBuffer,
                demo_buf: ReplayBuffer | None):
    """Replay a planned path in the (restored) start state; return True on success."""
    s = env.restore_start()
    steps = []
    ok = False
    for p, q in path[1:]:
        a = make_action(env, p, q)
        s2, r, done, info = env.step(a)
        steps.append((s, a, r, s2, done))
        s = s2
        if done:
            ok = bool(info["success"])
            break
    if not ok:
        return False
    for tr in steps:
        buf.add(*tr)
        if demo_buf is not None:
            demo_buf.add(*tr)
    return True


def collect_episode(env: NeedleRegraspEnv, agent: DDPGBC, rng,
                    er: float, noise: float):
    s = env.reset()
    traj = []
    info = {"success": False, "collision": False}
    while True:
        a = agent.act(s)
        if rng.random() < er:
            a = np.clip(a + rng.normal(0.0, noise, size=a.shape), -1.0, 1.0)
        s2, r, done, info = env.step(a)
        traj.append((s, a.astype(np.float32), r, s2, float(done)))
        s = s2
        if done:
            break
    return traj, info


def evaluate(env: NeedleRegraspEnv, agent: DDPGBC, seeds, rng_for_plan=None,
             return_rows=None):
    succ, steps, perr, rerr, path_len, infer_t = [], [], [], [], [], []
    coll = 0
    for sd in seeds:
        env.reset(seed=int(sd))
        s = env.state()
        plen = 0.0
        ep_coll = 0
        ep_infer = []
        while True:
            t0 = time.perf_counter()
            a = agent.act(s)
            ep_infer.append(time.perf_counter() - t0)
            infer_t.append(ep_infer[-1])
            s2, r, done, info = env.step(a)
            plen += float(np.linalg.norm(np.asarray(a[:3]) * ACTION_P_SCALE))
            s = s2
            if info["collision"]:
                coll += 1
                ep_coll += 1
            if done:
                break
        succ.append(float(info["success"]))
        steps.append(env.t)
        perr.append(env.pos_error() * 1000.0)
        rerr.append(np.rad2deg(env.rot_error()))
        path_len.append(plen * 1000.0)
        if return_rows is not None:
            return_rows.append({
                "seed": int(sd),
                "success": float(info["success"]),
                "steps": int(env.t),
                "pos_err_mm": float(perr[-1]),
                "rot_err_deg": float(rerr[-1]),
                "path_mm": float(path_len[-1]),
                "collisions": int(ep_coll),
                "infer_ms": 1000.0 * float(np.mean(ep_infer)),
            })
    return {
        "success": float(np.mean(succ)),
        "steps": float(np.mean(steps)),
        "pos_err_mm": float(np.mean(perr)),
        "rot_err_deg": float(np.mean(rerr)),
        "path_mm": float(np.mean(path_len)),
        "infer_ms": 1000.0 * float(np.mean(infer_t)),
        "collisions": coll,
    }


def random_baseline(env, seeds, rng):
    succ = []
    for sd in seeds:
        env.reset(seed=int(sd))
        while True:
            _, _, done, info = env.step(rng.uniform(-1, 1, ACTION_DIM))
            if done:
                break
        succ.append(float(info["success"]))
    return float(np.mean(succ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--demo-batch", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=300_000)
    ap.add_argument("--demo-buffer", type=int, default=100_000)
    ap.add_argument("--prefill-demos", type=int, default=600)
    ap.add_argument("--test-episodes", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--er0", type=float, default=0.3)
    ap.add_argument("--der", type=float, default=6e-4)
    ap.add_argument("--et0", type=float, default=0.1)
    ap.add_argument("--det", type=float, default=4.5e-3)
    ap.add_argument("--bc-coef", type=float, default=0.05)
    ap.add_argument("--action-penalty", type=float, default=0.0)
    ap.add_argument("--bc-pretrain-steps", type=int, default=2000)
    ap.add_argument("--bc-pretrain-lr", type=float, default=1e-3)
    ap.add_argument("--q-coef", type=float, default=1e-3)
    ap.add_argument("--q-clip", type=float, default=None,
                    help="clamp the target Q to [-q_clip, q_clip] (stabilizer)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/fast")
    ap.add_argument("--reuse-demos", action="store_true",
                    help="replay cached expert paths instead of planning again")
    ap.add_argument("--demo-cache", default="demo_paths.npz",
                    help="cache file for successful expert paths")
    ap.add_argument("--paper-scale", action="store_true",
                    help="500 epochs x 10 iters x 5 episodes x 200 updates")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the actor/critic MLPs (GPU speedup)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="capture the whole update in a CUDA graph (GPU; "
                         "~0.8 ms/update, needs capturable Adam)")
    args = ap.parse_args()

    if args.paper_scale:
        args.epochs, args.iters, args.episodes, args.updates = 500, 10, 5, 200
        args.prefill_demos = 9900
        args.test_episodes, args.eval_every = 300, 10
        # the paper's pure DDPG+BC setting
        args.bc_pretrain_steps = 0
        args.bc_coef = 1e-3
        args.action_penalty = 1e-3
        args.q_coef = 1.0

    torch.set_num_threads(min(16, os.cpu_count() or 4))
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = NeedleRegraspEnv(seed=args.seed)
    eval_env = NeedleRegraspEnv(seed=args.seed + 999)
    agent = DDPGBC(STATE_DIM, ACTION_DIM, device=args.device, seed=args.seed,
                   bc_coef=args.bc_coef, action_penalty=args.action_penalty,
                   q_coef=args.q_coef, q_clip=args.q_clip,
                   capturable=bool(args.cuda_graph and str(args.device).startswith("cuda")))
    if args.cuda_graph and not str(args.device).startswith("cuda"):
        raise SystemExit("--cuda-graph requires --device cuda")
    if args.compile and not args.cuda_graph:
        agent.enable_compile()

    buf = ReplayBuffer(args.buffer, STATE_DIM, ACTION_DIM)
    demo_buf = ReplayBuffer(args.demo_buffer, STATE_DIM, ACTION_DIM)

    test_seeds = np.arange(10_000, 10_000 + args.test_episodes)

    # ---------------- prefill expert demonstrations ---------------- #
    t0 = time.time()
    made = 0
    attempts = 0
    demo_rows = []
    # A bare filename defaults to the run directory; a path with a directory
    # component is relative to the current working directory.
    cache_path = args.demo_cache
    if os.path.dirname(cache_path) == "" and not os.path.isabs(cache_path):
        cache_path = os.path.join(args.out, cache_path)

    def _path_len(path):
        return sum(
            float(np.linalg.norm(np.asarray(path[j + 1][0]) - np.asarray(path[j][0])))
            for j in range(len(path) - 1)
        ) * 1000.0

    if args.reuse_demos and os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        seeds = [int(x) for x in data["seeds"]]
        paths = list(data["paths"])
        for i, (sd, path) in enumerate(zip(seeds, paths)):
            env.reset(seed=sd)
            ok = replay_demo(env, path, buf, demo_buf)
            made += int(ok)
            demo_rows.append([i, sd, 1, len(path) - 1, _path_len(path),
                              float("nan"), int(ok)])
        attempts = len(seeds)
        print(f"prefill (cache {cache_path}): {made}/{args.prefill_demos} demos "
              f"({len(buf)} transitions, {time.time()-t0:.1f}s)", flush=True)
    else:
        # With OMPL reverse BIT*, a few planner queries can fail; keep sampling
        # new starts until the requested number of replayable demos is reached.
        max_attempts = max(args.prefill_demos, args.prefill_demos * 2)
        last_report = -1
        path_seeds, path_list = [], []
        while made < args.prefill_demos and attempts < max_attempts:
            demo_seed = args.seed * 100_000 + attempts
            env.reset(seed=demo_seed)
            tp = time.perf_counter()
            path = env.expert_path(rng)
            plan_ms = (time.perf_counter() - tp) * 1000.0
            if path is None:
                demo_rows.append([attempts, demo_seed, 0, 0, float("nan"),
                                  plan_ms, 0])
                attempts += 1
                continue
            plen = _path_len(path)
            ok = replay_demo(env, path, buf, demo_buf)
            if ok:
                made += 1
                path_seeds.append(demo_seed)
                path_list.append(path)
            demo_rows.append([attempts, demo_seed, 1, len(path) - 1, plen,
                              plan_ms, int(ok)])
            attempts += 1
            if made % 250 == 0 and made != last_report:
                last_report = made
                print(f"  prefill {made}/{args.prefill_demos} demos "
                      f"({attempts} attempts, {time.time()-t0:.0f}s)", flush=True)
        if path_list:
            arr = np.empty(len(path_list), dtype=object)
            arr[:] = path_list
            np.savez_compressed(cache_path, seeds=np.array(path_seeds),
                                paths=arr)
            print(f"  saved {len(path_list)} paths to {cache_path}", flush=True)
        print(f"prefill: {made}/{args.prefill_demos} expert demos from "
              f"{attempts} attempts ({len(buf)} transitions, "
              f"{time.time()-t0:.1f}s)", flush=True)

    with open(os.path.join(args.out, "demos.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["demo", "seed", "planned", "steps", "path_mm",
                    "plan_ms", "replay_ok"])
        w.writerows(demo_rows)

    if args.bc_pretrain_steps > 0:
        t_bc = time.time()
        bc0 = agent.bc_pretrain(demo_buf, args.bc_pretrain_steps, args.batch,
                                rng, args.bc_pretrain_lr)
        m0 = evaluate(eval_env, agent, test_seeds)
        agent.save(os.path.join(args.out, "bc_warmstart.pt"))
        with open(os.path.join(args.out, "bc_metrics.json"), "w") as f:
            json.dump({
                "stage": "BC warm start",
                "demo_transitions": len(demo_buf),
                "bc_steps": args.bc_pretrain_steps,
                "bc_loss": float(bc0),
                "wall_s": time.time() - t_bc,
                **{k: float(v) for k, v in m0.items()},
            }, f, indent=2)
        print(f"BC warm-start ({args.bc_pretrain_steps} steps, "
              f"{time.time()-t_bc:.1f}s): loss {bc0:.5f} | "
              f"succ {m0['success']:.3f} pos_err {m0['pos_err_mm']:.2f}mm "
              f"rot_err {m0['rot_err_deg']:.1f}deg", flush=True)

    er, et = args.er0, args.et0
    if args.cuda_graph:
        agent.setup_cuda_graph(buf, demo_buf, args.batch, args.demo_batch, rng)
        print("CUDA graph: update captured", flush=True)
    csv_path = os.path.join(args.out, "log.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "success", "steps", "pos_err_mm", "rot_err_deg",
                    "path_mm", "infer_ms", "collisions", "critic_loss",
                    "actor_loss", "bc_loss", "buffer", "demos", "ER", "ET",
                    "wall_s"])

    best = -1.0
    best_metrics = None
    global_update = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        cl, al, bl, n = 0.0, 0.0, 0.0, 0
        for _ in range(args.iters):
            for _ in range(args.episodes):
                traj, info = collect_episode(env, agent, rng, er, args.noise)
                for tr in traj:
                    buf.add(*tr)

                # mixed exploration: replace a failed episode with a planned demo
                if not info["success"] and rng.random() < et:
                    env.restore_start()
                    path = env.expert_path(rng)
                    if path is not None:
                        replay_demo(env, path, buf, demo_buf)

                er = max(er - args.der, 0.0)
                et = min(et + args.det, 1.0)

            for _ in range(args.updates):
                if args.cuda_graph:
                    c, a, b = agent.update_graph()
                else:
                    c, a, b = agent.update(buf, demo_buf, args.batch,
                                           args.demo_batch, rng)
                cl += c
                al += a
                bl += b
                n += 1
                global_update += 1
                if global_update % 40 == 0:
                    agent.soft_update()

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            m = evaluate(eval_env, agent, test_seeds)
            if m["success"] > best:
                best = m["success"]
                best_metrics = dict(m)
                agent.save(os.path.join(args.out, "best.pt"))
            clv = float(cl.item()) / max(n, 1) if n else 0.0
            alv = float(al.item()) / max(n, 1) if n else 0.0
            blv = float(bl.item()) / max(n, 1) if n else 0.0
            print(f"epoch {epoch+1:3d} | succ {m['success']:.3f} "
                  f"steps {m['steps']:.1f} pos_err {m['pos_err_mm']:.2f}mm "
                  f"rot_err {m['rot_err_deg']:.1f}deg path {m['path_mm']:.1f}mm "
                  f"| cl {clv:.4f} al {alv:.4f} "
                  f"bc {blv:.5f} | buf {len(buf)} demos {len(demo_buf)} "
                  f"ER {er:.3f} ET {et:.2f} | {time.time()-t_start:.0f}s",
                  flush=True)
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch + 1, m["success"], m["steps"], m["pos_err_mm"],
                    m["rot_err_deg"], m["path_mm"], m["infer_ms"],
                    m["collisions"], clv, alv, blv, len(buf), len(demo_buf),
                    er, et, time.time() - t_start,
                ])
        else:
            clv = float(cl.item()) / max(n, 1) if n else 0.0
            alv = float(al.item()) / max(n, 1) if n else 0.0
            blv = float(bl.item()) / max(n, 1) if n else 0.0
            print(f"epoch {epoch+1:3d} | cl {clv:.4f} "
                  f"al {alv:.4f} bc {blv:.5f} "
                  f"| buf {len(buf)} demos {len(demo_buf)} "
                  f"ER {er:.3f} ET {et:.2f} | {time.time()-t_start:.0f}s",
                  flush=True)

    agent.save(os.path.join(args.out, "last.pt"))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({
            "args": vars(args),
            "best": best_metrics,
            "random_baseline": random_baseline(eval_env, test_seeds[:20], rng),
            "demo_success": made,
            "demo_total": args.prefill_demos,
            "demo_attempts": attempts,
            "transitions": len(buf),
        }, f, indent=2, default=float)
    print(f"best success {best:.3f}  {best_metrics}")
    print(f"random baseline: {random_baseline(eval_env, test_seeds[:20], rng):.3f}")
    print(f"artifacts in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
