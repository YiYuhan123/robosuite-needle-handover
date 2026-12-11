"""Re-evaluate a ForcepAlign checkpoint on a fixed seed set.

Uniform ablation protocol: every trained checkpoint (``best.pt``) is scored
here on the same eval seeds (default 1000-1099, the same set
``train_forcep_align.py`` uses internally), optionally appending one summary
row to a per-config CSV so ``run_ablations.sh`` can aggregate mean +/- std
across training seeds.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

torch.set_num_threads(4)

from ddpg_bc import DDPGBC
from forcep_align_env import ForcepAlignEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--state-mode", default="err6", choices=["err6", "ego21"],
                    help="state mode the checkpoint was trained with")
    ap.add_argument("--reward-mode", default="dense", choices=["dense", "sparse"],
                    help="reward mode (only affects training; eval is reward-free)")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--csv", default=None,
                    help="append one summary row to this CSV")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    first = next(iter(ckpt["actor"].values()))
    state_dim = int(first.shape[1])

    env = ForcepAlignEnv(seed=0, state_mode=args.state_mode,
                         reward_mode=args.reward_mode)
    agent = DDPGBC(state_dim, 6)
    agent.load(args.ckpt)

    succ, perr, rerr, steps = [], [], [], []
    for sd in range(args.seed0, args.seed0 + args.seeds):
        env.reset(seed=sd)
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

    row = {
        "run": os.path.basename(os.path.dirname(args.ckpt)),
        "success": float(np.mean(succ)),
        "pos_mm": float(np.mean(perr)),
        "rot_deg": float(np.mean(rerr)),
        "steps": float(np.mean(steps)),
        "worst_pos_mm": float(np.max(perr)),
        "worst_rot_deg": float(np.max(rerr)),
    }
    print("eval:", {k: round(v, 4) for k, v in row.items() if k != "run"})
    if args.csv:
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(row.keys())
            w.writerow(row.values())


if __name__ == "__main__":
    main()
