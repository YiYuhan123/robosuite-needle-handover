"""Visualise one policy episode (3-D geometry + error curves)."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from ddpg_bc import DDPGBC
from needle_env import (
    ACTION_DIM, GOAL_P, GOAL_Q, GAP_HALF, MAX_STEPS, PAD_HALF_Y, PAD_THICK,
    PAD_Z0, PAD_Z1, PALM_X, PALM_Y, PALM_Z0, PALM_Z1, STATE_DIM,
    NeedleRegraspEnv, needle_arc_points,
)


def _box_edges(center, size):
    c = np.asarray(center); s = np.asarray(size) / 2.0
    corners = np.array([[cx, cy, cz] for cx in (-s[0], s[0])
                        for cy in (-s[1], s[1]) for cz in (-s[2], s[2])]) + c
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
             (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    return corners, edges


def draw_gripper(ax, p, q, color="tab:blue", alpha=1.0, label=None):
    r = Rot.from_quat(q)
    boxes = [
        ((GAP_HALF + PAD_THICK / 2, 0, (PAD_Z0 + PAD_Z1) / 2),
         (PAD_THICK, 2 * PAD_HALF_Y, PAD_Z1 - PAD_Z0)),
        ((-GAP_HALF - PAD_THICK / 2, 0, (PAD_Z0 + PAD_Z1) / 2),
         (PAD_THICK, 2 * PAD_HALF_Y, PAD_Z1 - PAD_Z0)),
        ((0, 0, (PALM_Z0 + PALM_Z1) / 2),
         (2 * PALM_X, 2 * PALM_Y, PALM_Z1 - PALM_Z0)),
    ]
    first = True
    for c, s in boxes:
        corners, edges = _box_edges(c, s)
        world = r.apply(corners) + p
        for i, j in edges:
            ax.plot(*zip(world[i], world[j]), color=color, lw=1.0,
                    alpha=alpha, label=label if first else None)
            first = False
    # approach axis
    ax.plot(*zip(p, r.apply([0, 0, 0.012]) + p), color=color, lw=1.8, alpha=alpha)


def run_episode(agent, seed):
    env = NeedleRegraspEnv(seed=seed)
    s = env.state()
    traj, perr, rerr = [], [], []
    while True:
        traj.append(env.p_n_er.copy())
        a = agent.act(s)
        s, r, done, info = env.step(a)
        perr.append(env.pos_error() * 1000)
        rerr.append(np.rad2deg(env.rot_error()))
        if done:
            break
    return env, np.array(traj), np.array(perr), np.array(rerr), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="episode seed; omitted -> first success in 0..99")
    args = ap.parse_args()
    agent = DDPGBC(STATE_DIM, ACTION_DIM)
    agent.load(args.checkpoint)

    seeds = range(100) if args.seed is None else [args.seed]
    best = None
    for sd in seeds:
        env, traj, perr, rerr, info = run_episode(agent, sd)
        if best is None or (info["success"], -perr[-1]) > (best[4]["success"], -best[2][-1]):
            best = (env, traj, perr, rerr, info, sd)
        if info["success"]:
            best = (env, traj, perr, rerr, info, sd)
            break
    env, traj, perr, rerr, info, sd = best

    out = args.out or os.path.join(os.path.dirname(args.checkpoint), "episode.png")
    fig = plt.figure(figsize=(13, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    pts = needle_arc_points(121)
    ax.plot(pts[:, 0] * 1000, pts[:, 1] * 1000, pts[:, 2] * 1000,
            color="magenta", lw=3, label="needle (R=5.4mm)")
    ax.plot(traj[:, 0] * 1000, traj[:, 1] * 1000, traj[:, 2] * 1000,
            ".-", color="tab:orange", ms=4, lw=1.2, label="regrasp EE path")
    ax.scatter(*traj[0] * 1000, color="tab:green", s=50, label="start")
    ax.scatter(*GOAL_P * 1000, color="tab:red", s=50, label="goal")
    draw_gripper(ax, GOAL_P, GOAL_Q, color="tab:red", alpha=0.45,
                 label="goal gripper")
    draw_gripper(ax, env.p_n_er, env.q_n_er, color="tab:blue", alpha=0.9,
                 label="final gripper")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title(f"seed {sd}: success={info['success']} "
                 f"pos={env.pos_error()*1000:.2f}mm "
                 f"rot={np.rad2deg(env.rot_error()):.1f}deg")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_box_aspect((1, 1, 1))

    ax2 = fig.add_subplot(1, 2, 2)
    t = np.arange(len(perr))
    ax2.plot(t, perr, label="position error [mm]")
    ax2.plot(t, rerr, label="rotation error [deg]")
    ax2.axhline(1.0, ls="--", color="gray", lw=1)
    ax2.axhline(5.0, ls=":", color="gray", lw=1)
    ax2.set_xlabel("step"); ax2.set_ylabel("error")
    ax2.set_title("residuals (dashed = 1 mm / 5 deg tolerance)")
    ax2.grid(alpha=.3); ax2.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"seed {sd}: success={info['success']} steps={env.t} -> {out}")


if __name__ == "__main__":
    main()
