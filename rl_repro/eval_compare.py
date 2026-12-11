"""Evaluate the RL (DDPG+BC) handover against no-RL baselines on identical seeds.

Outputs a Markdown comparison table and runs/compare.csv.

Methods
-------
* DDPG+BC        : runs/final/best.pt      (BC warm start + RL fine-tuning)
* BC-only 5k     : runs/bc5k/best.pt       (same architecture, no RL updates)
* BC-only 1k     : runs/bc_only/best.pt    (low-data ablation)
* Random         : uniform 6-DoF actions   (no learning)
* Expert planner : RRT-Connect path replay (no learning, privileged)
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

from ddpg_bc import DDPGBC, ReplayBuffer
from needle_env import ACTION_DIM, MAX_STEPS, STATE_DIM, NeedleRegraspEnv
from train import evaluate, make_action, replay_demo

SEEDS = list(range(10000, 10100))
HERE = os.path.dirname(os.path.abspath(__file__))


def load_agent(rel_path):
    agent = DDPGBC(STATE_DIM, ACTION_DIM, device="cpu", seed=0)
    agent.load(os.path.join(HERE, rel_path))
    return agent


def eval_random(env):
    rng = np.random.default_rng(0)
    succ, perr, rerr, steps, coll = [], [], [], [], 0
    for sd in SEEDS:
        env.reset(seed=int(sd))
        while True:
            _, _, done, info = env.step(rng.uniform(-1, 1, ACTION_DIM))
            coll += int(bool(info["collision"]))
            if done:
                break
        succ.append(float(info["success"]))
        perr.append(env.pos_error() * 1000.0)
        rerr.append(np.rad2deg(env.rot_error()))
        steps.append(env.t)
    return {
        "success": float(np.mean(succ)),
        "steps": float(np.mean(steps)),
        "pos_err_mm": float(np.mean(perr)),
        "rot_err_deg": float(np.mean(rerr)),
        "path_mm": float("nan"),
        "infer_ms": float("nan"),
        "collisions": coll,
    }


def eval_expert(env):
    rng = np.random.default_rng(123)
    buf = ReplayBuffer(200_000, STATE_DIM, ACTION_DIM)
    succ, plen, ptime, colls = [], [], [], 0
    for sd in SEEDS:
        env.reset(seed=int(sd))
        t0 = time.perf_counter()
        path = env.expert_path(rng)
        ptime.append((time.perf_counter() - t0) * 1000.0)
        if path is None:
            succ.append(0.0)
            plen.append(float("nan"))
            continue
        # Replay the planned path and count collisions / success.
        env.restore_start()
        ok = False
        collided = False
        s = env.state()
        for p, q in path[1:]:
            a = make_action(env, p, q)
            s2, r, done, info = env.step(a)
            collided |= bool(info["collision"])
            s = s2
            if done:
                ok = bool(info["success"])
                break
        colls += int(collided)
        succ.append(float(ok))
        L = sum(
            float(np.linalg.norm(np.asarray(path[i + 1][0]) - np.asarray(path[i][0])))
            for i in range(len(path) - 1)
        )
        plen.append(L * 1000.0)
    return {
        "success": float(np.mean(succ)),
        "steps": float("nan"),
        "pos_err_mm": float("nan"),
        "rot_err_deg": float("nan"),
        "path_mm": float(np.nanmean(plen)),
        "infer_ms": float(np.mean(ptime)),
        "collisions": colls,
    }


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", default="runs/final/best.pt")
    ap.add_argument("--bc", default="runs/bc5k/best.pt")
    ap.add_argument("--bc-low", default="runs/bc_only/best.pt")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out", default="runs/compare.csv")
    ap.add_argument("--per-episode-out", default=None)
    args = ap.parse_args()

    global SEEDS
    SEEDS = list(range(10000, 10000 + args.seeds))

    env = NeedleRegraspEnv(seed=SEEDS[0])
    rows = []
    per_episode = []

    methods = [
        ("DDPG+BC (RL + BC)", args.rl, "有 RL"),
        ("BC-only (warm start)", args.bc, "无 RL"),
    ]
    if os.path.exists(os.path.join(HERE, args.bc_low)):
        methods.append(("BC-only, low data", args.bc_low, "无 RL（少数据）"))

    for name, path, kind in methods:
        print(f"evaluating {name} ...", flush=True)
        ep_rows = []
        m = evaluate(env, load_agent(path), SEEDS, return_rows=ep_rows)
        for er in ep_rows:
            per_episode.append({"method": name, **er})
        rows.append((name, kind, m))
        print(f"  {m}", flush=True)

    print("evaluating random ...", flush=True)
    rows.append(("Random policy", "无 RL", eval_random(env)))

    print("evaluating expert planner ...", flush=True)
    expert_name = ("Expert OMPL BIT*" if os.environ.get("NEEDLE_PLANNER", "ompl") == "ompl"
                   else "Expert RRT-Connect")
    rows.append((expert_name, "无 RL（规划器）", eval_expert(env)))


    header = ("| 方法 | RL | 成功率 | 位置残差 | 姿态残差 | 路径长度 | "
              "碰撞回合 | 单步推理/规划 |")
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    print("\n" + header)
    print(sep)
    out_rows = []
    for name, kind, m in rows:
        pe = "—" if np.isnan(m["pos_err_mm"]) else f"{m['pos_err_mm']:.2f} mm"
        re = "—" if np.isnan(m["rot_err_deg"]) else f"{m['rot_err_deg']:.2f}°"
        pl = "—" if np.isnan(m["path_mm"]) else f"{m['path_mm']:.1f} mm"
        inf = "—" if np.isnan(m["infer_ms"]) else f"{m['infer_ms']:.3f} ms"
        line = (f"| {name} | {kind} | {m['success']*100:.1f}% | {pe} | {re} | "
                f"{pl} | {m['collisions']} | {inf} |")
        print(line)
        out_rows.append({
            "method": name, "rl": kind,
            "success_pct": m["success"] * 100.0,
            "pos_err_mm": m["pos_err_mm"], "rot_err_deg": m["rot_err_deg"],
            "path_mm": m["path_mm"], "collisions": m["collisions"],
            "time_ms": m["infer_ms"],
        })

    csv_path = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nsaved {csv_path}")

    if args.per_episode_out and per_episode:
        ep_path = (args.per_episode_out if os.path.isabs(args.per_episode_out)
                   else os.path.join(HERE, args.per_episode_out))
        os.makedirs(os.path.dirname(ep_path), exist_ok=True)
        with open(ep_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_episode[0].keys()))
            w.writeheader()
            w.writerows(per_episode)
        print(f"saved {ep_path}")


if __name__ == "__main__":
    main()
