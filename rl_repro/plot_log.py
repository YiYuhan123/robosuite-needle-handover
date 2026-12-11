"""Plot training/evaluation curves from runs/*/log.csv."""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_log(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = read_log(args.log)
    out = args.out or os.path.join(os.path.dirname(args.log), "training_curve.png")
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ep, [r["success"] * 100 for r in rows], "o-", color="tab:green")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("success rate (%)")
    ax[0].set_ylim(-2, 102); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [r["pos_err_mm"] for r in rows], "o-", label="pos err (mm)")
    ax[1].plot(ep, [r["rot_err_deg"] for r in rows], "s-", label="rot err (deg)")
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[2].plot(ep, [r["critic_loss"] for r in rows], label="critic")
    ax[2].plot(ep, [r["bc_loss"] for r in rows], label="BC")
    ax[2].set_xlabel("epoch"); ax[2].set_yscale("log"); ax[2].legend(); ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
