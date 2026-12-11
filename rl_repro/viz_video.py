"""Render a trained RL (DDPG+BC) regrasping episode as an MP4.

The RL policy lives in the paper's 6-DoF kinematic model, so this is a
geometry-level animation: the needle is fixed in the grasp arm's frame and the
regrasping gripper moves from its initial pose to the surgeon's goal pose.
Motion between policy steps is interpolated (linear position + SLERP rotation)
so the video reads as continuous motion rather than discrete jumps.

Usage:
    python viz_video.py runs/final/best.pt --out runs/final/handover_rl.mp4
    python viz_video.py runs/final/best.pt --seed 10000
    python viz_video.py runs/final/best.pt --compare runs/bc5k/best.pt
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from ddpg_bc import DDPGBC
from needle_env import (
    ACTION_DIM, GOAL_P, GOAL_Q, STATE_DIM, NeedleRegraspEnv, needle_arc_points,
)
from train import make_action
from viz_episode import draw_gripper


def run_episode(agent, seed):
    env = NeedleRegraspEnv(seed=seed)
    s = env.state()
    poses, perr, rerr = [], [], []
    while True:
        poses.append((env.p_n_er.copy(), env.q_n_er.copy()))
        a = agent.act(s)
        s, r, done, info = env.step(a)
        perr.append(env.pos_error() * 1000.0)
        rerr.append(np.rad2deg(env.rot_error()))
        if done:
            break
    poses.append((env.p_n_er.copy(), env.q_n_er.copy()))
    return env, poses, np.array(perr), np.array(rerr), info


def run_expert_episode(seed):
    """Replay a planned RRT-Connect expert path and collect poses/residuals."""
    env = NeedleRegraspEnv(seed=seed)
    rng = np.random.default_rng(seed)
    path = env.expert_path(rng)
    if path is None:
        raise RuntimeError(f"no expert path for seed {seed}")
    env.restore_start()
    poses = [(env.p_n_er.copy(), env.q_n_er.copy())]
    perr, rerr = [], []
    info = {"success": False, "collision": False}
    for p, q in path[1:]:
        a = make_action(env, p, q)
        _, _, done, info = env.step(a)
        poses.append((env.p_n_er.copy(), env.q_n_er.copy()))
        perr.append(env.pos_error() * 1000.0)
        rerr.append(np.rad2deg(env.rot_error()))
        if done:
            break
    return env, poses, np.array(perr), np.array(rerr), info


def _slerp_pose(poses, seg, frac):
    """Interpolated (p, q) between poses[seg] and poses[seg+1]."""
    if seg >= len(poses) - 1:
        return poses[-1]
    p0, q0 = poses[seg]
    p1, q1 = poses[seg + 1]
    p = (1.0 - frac) * p0 + frac * p1
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    sl = Slerp([0.0, 1.0], Rot.concatenate([Rot.from_quat(q0), Rot.from_quat(q1)]))
    return p, sl(frac).as_quat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=None)
    ap.add_argument("--expert", action="store_true",
                    help="render the RRT-Connect expert plan instead of a policy")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="episode seed; omitted -> first success in 10000..10099")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--hold", type=int, default=10,
                    help="interpolated frames per policy step")
    ap.add_argument("--compare", default=None,
                    help="optional second checkpoint; if both succeed on the same "
                         "seed, render a side-by-side RL vs no-RL video")
    ap.add_argument("--label", default=None,
                    help="plot label for the loaded checkpoint "
                         "(default: RL (DDPG+BC))")
    args = ap.parse_args()

    seeds = range(10000, 10100) if args.seed is None else [args.seed]
    runs = None
    if args.expert:
        for sd in seeds:
            try:
                out = run_expert_episode(sd)
            except RuntimeError:
                continue
            cur = [("Expert (RRT-Connect)",) + out]
            if cur[0][5]["success"]:
                runs = (sd, cur)
                break
            if runs is None:
                runs = (sd, cur)
        if runs is None:
            raise SystemExit("no feasible expert path found")
    else:
        if args.checkpoint is None:
            raise SystemExit("pass a checkpoint (or --expert)")
        agents = [(args.label or "RL (DDPG+BC)", DDPGBC(STATE_DIM, ACTION_DIM))]
        agents[0][1].load(args.checkpoint)
        if args.compare:
            bc = DDPGBC(STATE_DIM, ACTION_DIM)
            bc.load(args.compare)
            agents.append(("no RL (BC-only)", bc))

        for sd in seeds:
            cur = []
            for name, agent in agents:
                env, poses, perr, rerr, info = run_episode(agent, sd)
                cur.append((name, env, poses, perr, rerr, info))
            if all(r[5]["success"] for r in cur):
                runs = (sd, cur)
                break
            if runs is None:
                runs = (sd, cur)
    sd, runs = runs
    if not all(r[5]["success"] for r in runs):
        raise SystemExit(f"no common successful seed found in {seeds}")

    pts = needle_arc_points(121) * 1000.0
    goal = np.asarray(GOAL_P) * 1000.0
    allpts = [pts, goal[None]]
    for _, _, poses, _, _, _ in runs:
        allpts.append(np.array([p for p, _ in poses]) * 1000.0)
    lim = max(8.0, float(np.max(np.abs(np.vstack(allpts)))) * 1.10 + 1.0)

    ncols = len(runs)
    fig = plt.figure(figsize=(6.2 * ncols, 6.4))
    axes3d = [fig.add_subplot(2, ncols, i + 1, projection="3d")
              for i in range(ncols)]
    axes_err = [fig.add_subplot(2, ncols, ncols + i + 1) for i in range(ncols)]

    n_frames = max(
        (len(r[2]) - 1) * args.hold + args.hold for r in runs
    )

    def update(frame):
        for i, (name, env, poses, perr, rerr, info) in enumerate(runs):
            nseg = len(poses) - 1
            seg = min(frame // args.hold, nseg - 1)
            frac = 0.0 if frame // args.hold >= nseg else (frame % args.hold) / args.hold
            p_cur, q_cur = _slerp_pose(poses, seg, frac)
            pe = float(np.interp(seg + frac, np.arange(len(perr)), perr))
            re = float(np.interp(seg + frac, np.arange(len(rerr)), rerr))
            k = min(seg + 1, len(poses) - 1)

            ax = axes3d[i]
            ax.clear()
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="magenta", lw=3.2,
                    label="needle (R=5.4 mm)")
            draw_gripper(ax, goal, GOAL_Q, color="tab:red", alpha=0.35,
                         label="goal (surgeon) gripper")
            draw_gripper(ax, p_cur * 1000.0, q_cur, color="tab:blue", alpha=0.95,
                         label="regrasp gripper (policy)")
            traj = np.array([p for p, _ in poses[:k]] + [p_cur]) * 1000.0
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], ".-",
                    color="tab:orange", ms=4, lw=1.2, label="EE path")
            ax.scatter(*np.array(poses[0][0]) * 1000.0, color="tab:green",
                       s=45, label="start")
            ax.scatter(*goal, color="tab:red", s=45, label="goal")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_zlim(-lim, lim)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=24, azim=-62)
            ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
            ax.set_title(f"{name}  seed {sd}  step {seg + frac:.1f}\n"
                         f"pos={pe:.2f} mm   rot={re:.2f} deg", fontsize=10)
            ax.legend(fontsize=6.5, loc="upper left")
            if seg + frac >= len(poses) - 1:
                ax.text2D(0.03, 0.92, "SUCCESS", transform=ax.transAxes,
                          color="green", fontsize=14, weight="bold")

            ax2 = axes_err[i]
            ax2.clear()
            tt = np.arange(len(perr))
            ax2.plot(tt, perr, color="tab:blue", label="position error [mm]")
            ax2.plot(tt, rerr, color="tab:orange", label="rotation error [deg]")
            ax2.axhline(1.0, ls="--", color="gray", lw=1)
            ax2.axhline(5.0, ls=":", color="gray", lw=1)
            ax2.plot([seg + frac], [pe], "o", color="tab:blue", ms=4)
            ax2.plot([seg + frac], [re], "o", color="tab:orange", ms=4)
            ax2.set_xlim(0, max(len(perr), 1) - 0.5)
            ax2.set_ylim(0, max(6.0, float(perr.max()) * 1.1,
                                float(rerr.max()) * 1.1))
            ax2.set_xlabel("step"); ax2.set_ylabel("error")
            ax2.set_title("residuals (dashed = 1 mm / 5 deg)", fontsize=10)
            ax2.grid(alpha=0.3); ax2.legend(fontsize=8)

        fig.tight_layout()
        return []

    out = args.out or os.path.join(
        os.path.dirname(args.checkpoint) if args.checkpoint else "runs",
        "handover_expert.mp4" if args.expert else "handover_rl.mp4")
    writer = FFMpegWriter(fps=args.fps, bitrate=2400)
    ani = FuncAnimation(fig, update, frames=n_frames,
                        interval=1000 // args.fps, blit=False)
    ani.save(out, writer=writer)
    for name, env, poses, perr, rerr, info in runs:
        print(f"{name}: seed {sd} success={info['success']} steps={env.t} "
              f"pos={perr[-1]:.2f} mm rot={rerr[-1]:.2f} deg")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
