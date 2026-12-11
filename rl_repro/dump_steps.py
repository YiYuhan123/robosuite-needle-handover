"""Dump a representative episode step-by-step (expert / BC / RL) to CSV.

Each row is one policy/planner step:
    step, ax..arz, pos_err_mm, rot_err_deg, reward, collision, success, done, ms

Usage:
    python dump_steps.py --expert --out runs/paper_repro/01_expert/expert_steps.csv
    python dump_steps.py --checkpoint runs/paper_repro/03_ddpg_bc/best.pt \
                         --out runs/paper_repro/03_ddpg_bc/rl_steps.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from ddpg_bc import DDPGBC
from needle_env import ACTION_DIM, STATE_DIM, NeedleRegraspEnv
from train import make_action

FIELDS = ["step", "ax", "ay", "az", "arx", "ary", "arz",
          "pos_err_mm", "rot_err_deg", "reward", "collision", "success",
          "done", "ms"]


def _run_expert(env, seed):
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    path = env.expert_path(rng)
    plan_ms = (time.perf_counter() - t0) * 1000.0
    if path is None:
        return None
    env.restore_start()
    rows = []
    info = {"success": False, "collision": False}
    for k, (p, q) in enumerate(path[1:], start=1):
        a = make_action(env, p, q)
        _, r, done, info = env.step(a)
        rows.append([k, *[float(x) for x in a], env.pos_error() * 1000.0,
                     float(np.rad2deg(env.rot_error())), float(r),
                     int(bool(info["collision"])), int(bool(info["success"])),
                     int(bool(done)), 0.0])
        if done:
            break
    summary = {
        "method": "expert RRT-Connect",
        "seed": seed,
        "success": bool(info["success"]),
        "steps": len(rows),
        "pos_err_mm": float(env.pos_error() * 1000.0),
        "rot_err_deg": float(np.rad2deg(env.rot_error())),
        "collisions": int(sum(r[10] for r in rows)),
        "plan_ms": float(plan_ms),
        "mean_infer_ms": None,
    }
    return rows, summary


def _run_policy(env, agent, seed):
    env.reset(seed=seed)
    s = env.state()
    rows = []
    info = {"success": False, "collision": False}
    infer = []
    for k in range(1, 1000):
        t0 = time.perf_counter()
        a = agent.act(s)
        infer.append((time.perf_counter() - t0) * 1000.0)
        s, r, done, info = env.step(a)
        rows.append([k, *[float(x) for x in a], env.pos_error() * 1000.0,
                     float(np.rad2deg(env.rot_error())), float(r),
                     int(bool(info["collision"])), int(bool(info["success"])),
                     int(bool(done)), infer[-1]])
        if done:
            break
    summary = {
        "method": "policy",
        "seed": seed,
        "success": bool(info["success"]),
        "steps": len(rows),
        "pos_err_mm": float(env.pos_error() * 1000.0),
        "rot_err_deg": float(np.rad2deg(env.rot_error())),
        "collisions": int(sum(r[10] for r in rows)),
        "plan_ms": None,
        "mean_infer_ms": float(np.mean(infer)),
    }
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--search", type=int, default=100)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    if not args.expert and not args.checkpoint:
        raise SystemExit("pass --expert or --checkpoint")

    agent = None
    if not args.expert:
        agent = DDPGBC(STATE_DIM, ACTION_DIM, device="cpu", seed=0)
        agent.load(args.checkpoint)

    env = NeedleRegraspEnv(seed=args.seed if args.seed is not None else 10000)
    seeds = [args.seed] if args.seed is not None else list(
        range(10000, 10000 + args.search))

    picked = None
    for sd in seeds:
        env = NeedleRegraspEnv(seed=int(sd))
        out = _run_expert(env, int(sd)) if args.expert else _run_policy(
            env, agent, int(sd))
        if out is None:
            continue
        rows, summary = out
        if picked is None:
            picked = (rows, summary)
        if summary["success"]:
            picked = (rows, summary)
            break

    if picked is None:
        raise SystemExit("no successful/feasible episode found")

    rows, summary = picked
    if args.label:
        summary["method"] = args.label
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    sp = args.summary or os.path.splitext(args.out)[0] + "_summary.json"
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out} ({len(rows)} steps)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
