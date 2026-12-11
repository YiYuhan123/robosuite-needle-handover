"""Replay the paper's 6-DoF RL regrasping policy in the robosuite two-arm scene.

The paper's policy outputs a 6-DoF relative EE motion for the receiving arm.
This script:

  1. runs the scripted giver through approach -> grasp -> lift -> present;
  2. moves the receiver to the scripted pre-grasp;
  3. computes the RL policy's relative trajectory (from rl_steps.csv) and
     retargets it so it starts a few mm before the robosuite grasp target and
     ends exactly on it;
  4. drives the receiver through that RL trajectory with OSC;
  5. closes the receiver, releases the giver, lifts -> success.

So the coarse approach is scripted and the fine regrasp motion is the RL
policy's trajectory, retargeted to the robosuite needle. The video is a real
robosuite physics render of the two arms.

Usage:
    cd out
    MUJOCO_GL=egl ../.venv/bin/python ../demo/rl_replay_two_arm.py --video
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEMOS = os.path.join(ROOT, "robosuite-master", "robosuite", "demos")
RL = os.path.join(ROOT, "rl_repro")
sys.path.insert(0, DEMOS)
sys.path.insert(0, RL)

import demo_curved_needle_handover as base  # noqa: E402
import demo_curved_needle_handover_real as real  # noqa: E402
from two_arm_curved_needle import TwoArmCurvedNeedleHandover  # noqa: E402
from needle_env import ACTION_P_SCALE, ACTION_R_SCALE  # noqa: E402

Z = np.zeros(base.ACTION_DIM)


def load_rl_actions(path):
    acts = []
    with open(path) as f:
        for row in csv.DictReader(f):
            acts.append(np.array([float(row[k]) for k in
                                  ("ax", "ay", "az", "arx", "ary", "arz")]))
    return np.asarray(acts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", default=os.path.join(
        RL, "runs", "paper_scale_final", "rl_steps.csv"))
    ap.add_argument("--video", action="store_true", default=True)
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--video-width", type=int, default=1280)
    ap.add_argument("--video-height", type=int, default=960)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tilt", type=float, default=real.RECV_TILT_DEG)
    ap.add_argument("--grasp-offset-mm", type=float, default=0.0,
                    help="shift the receiver grasp point along the needle toward the tip")
    ap.add_argument("--waypoint-tol-mm", type=float, default=1.2,
                    help="RL waypoint position tolerance (default 1.2 mm)")
    ap.add_argument("--waypoint-rot-tol-deg", type=float, default=3.0,
                    help="RL waypoint orientation tolerance (default 3 deg)")
    ap.add_argument("--waypoint-max-steps", type=int, default=60,
                    help="max steps per RL waypoint (default 60)")
    ap.add_argument("--waypoint-fixed-steps", type=int, default=0,
                    help="if >0, play each RL waypoint for exactly this many steps, "
                         "then settle at the final target")
    args = ap.parse_args()

    base.SMOOTH_NO_CROSS = False
    for k, v in real.REAL_TUNING.items():
        setattr(base, k, v)
    real.RECV_R = real.recv_frame(args.tilt)
    real.RECV_EEF_Z = real.RECV_R[:, 2].copy()

    env = TwoArmCurvedNeedleHandover(
        robots=["Panda", "Panda"],
        env_configuration="opposed",
        needle_radius=real.NEEDLE_RADIUS,
        needle_chord=real.NEEDLE_CHORD,
        curvature=real.CURVATURE,
        tip_taper_length=real.TIP_TAPER_LENGTH,
        tip_radius_factor=real.TIP_RADIUS_FACTOR,
        n_segments=24,
        post_span=real.POST_SPAN,
        post_half_x=real.POST_HALF_X,
        post_half_y=real.POST_HALF_Y,
        post_half_h=real.POST_HALF_H,
        pad_half_width_factor=real.PAD_HALF_WIDTH_FACTOR,
        contact_solref=real.CONTACT_SOLREF,
        gripper_force_max=real.GRIPPER_FORCE_MAX,
        slim_finger_visuals=True,
        has_renderer=False,
        has_offscreen_renderer=args.video,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=True,
        control_freq=20,
        horizon=3000,
        ignore_done=True,
        hard_reset=True,
        controller_configs=base.default_controller_configs(),
        render_camera="handoverview",
        seed=args.seed,
        collide_hands=True,
        opposed_base_y=0.50,
    )
    env.height_threshold = 0.050

    # Use the same tracking camera as the real-size demo.
    vargs = SimpleNamespace(
        video=args.video, video_width=args.video_width,
        video_height=args.video_height, camera="handoverview",
        config="opposed", seed=args.seed, video_prefix="rl_replay_two_arm",
        track_distance=0.40, track_azimuth=180.0, track_elevation=5.0,
    )
    video = real._TrackingVideoWriter(vargs, env) if args.video else None
    stats = real._make_contact_monitor(env)
    env.reset()

    vis0 = ["gripper0_right_finger_joint1_slim_visual",
            "gripper0_right_finger_joint2_slim_visual",
            "gripper0_right_finger1_pad_collision",
            "gripper0_right_finger2_pad_collision",
            "gripper0_right_hand_visual"]
    vis1 = ["gripper1_right_finger_joint1_slim_visual",
            "gripper1_right_finger_joint2_slim_visual",
            "gripper1_right_finger1_pad_collision",
            "gripper1_right_finger2_pad_collision",
            "gripper1_right_hand_visual"]
    global_min = [1e9, None]

    def check_vis(tag):
        m = env.sim.model._model
        d = env.sim.data._data
        out = (1e9, None)
        for a in vis0:
            for b in vis1:
                if ("hand" in a) != ("hand" in b):
                    continue
                ga = env.sim.model.geom_name2id(a)
                gb = env.sim.model.geom_name2id(b)
                dd = float(mujoco.mj_geomDistance(m, d, ga, gb, 0.20, np.zeros(6)))
                if dd < out[0]:
                    out = (dd, (a, b))
        if out[0] < global_min[0]:
            global_min[0], global_min[1] = out
        print(f"  visual {tag}: {out[0]*1000:.3f} mm  {out[1][0].split('_')[-2]}/"
              f"{out[1][1].split('_')[-2]}")
        return out[0]

    steps_done = [0]
    mark_last = [0, 0, 0, 0]

    def mark(label):
        dsteps = steps_done[0] - mark_last[0]
        dr0r1 = stats["r0r1_steps"] - mark_last[1]
        dhand = stats["g0g1_steps"] - mark_last[2]
        dbody = stats["needle_body_steps"] - mark_last[3]
        print(f"[{label}] steps={dsteps} total={steps_done[0]} "
              f"r0r1={dr0r1}/{stats['r0r1_steps']} "
              f"hand={dhand}/{stats['g0g1_steps']} "
              f"needle_nonpad={dbody}/{stats['needle_body_steps']} "
              f"max_pen_r0r1={stats['max_pen_r0r1']*1000:.3f}mm", flush=True)
        mark_last[0] = steps_done[0]
        mark_last[1] = stats["r0r1_steps"]
        mark_last[2] = stats["g0g1_steps"]
        mark_last[3] = stats["needle_body_steps"]

    def step(a0, a1):
        env.step(base.make_action(a0, a1))
        steps_done[0] += 1
        if video:
            video.add(env)

    def hold_other(arm, grip):
        return real.arm_action_pose(env, arm, None, grip)

    def run_arm0(target, grip, R_goal, done, max_steps=500):
        for _ in range(max_steps):
            step(real.arm_action_pose(env, 0, target, grip, R_goal=R_goal),
                 hold_other(1, base.GRASP_OPEN))
            if done():
                return True
        return False

    def run_arm1(target, R_goal, grip, done, max_steps=400):
        for _ in range(max_steps):
            step(real.arm_action_pose(env, 0, hold0, base.GRASP_CLOSE),
                 real.arm_action_pose(env, 1, target, grip, R_goal=R_goal))
            if done():
                return True
        return False

    for _ in range(60):
        step(Z[:7], Z[7:])
    mark("settle")

    # ---------------- giver: approach -> grasp -> lift -> present ----------------
    grasp0_world = real.giver_grasp_world(env)
    grasp0_eef = np.array([grasp0_world[0], grasp0_world[1],
                           grasp0_world[2] + base.PAD_Z_OFFSET])
    giver_R = real.giver_frame(env)
    rest_z = float(env._needle_pos[2])
    present_y = base.PRESENT_Y["opposed"]
    present_x = base.PRESENT_X["opposed"]

    hover = np.array([grasp0_eef[0], grasp0_eef[1],
                      grasp0_eef[2] + base.HOVER_ABOVE])
    run_arm0(hover, base.GRASP_OPEN, giver_R,
             lambda: base.arrived(env, 0, hover))
    mark("giver hover")
    run_arm0(grasp0_eef, base.GRASP_OPEN, giver_R,
             lambda: base.descend_done(env, 0, grasp0_eef))
    mark("giver descend")
    # live recenter before closing
    for _ in range(6):
        live = real.giver_grasp_world(env)
        live = np.array([live[0], live[1], live[2] + base.PAD_Z_OFFSET])
        if np.linalg.norm(live[:2] - grasp0_eef[:2]) <= 0.0003:
            break
        grasp0_eef[0], grasp0_eef[1] = live[0], live[1]
        run_arm0(grasp0_eef, base.GRASP_OPEN, giver_R,
                 lambda: base.descend_done(env, 0, grasp0_eef))
    # close while softly tracking
    for _ in range(base.SETTLE_STEPS):
        live = real.giver_grasp_world(env)
        live = np.array([live[0], live[1], live[2] + base.PAD_Z_OFFSET])
        grasp0_eef[:2] = 0.7 * grasp0_eef[:2] + 0.3 * live[:2]
        step(real.arm_action_pose(env, 0, grasp0_eef, base.GRASP_CLOSE,
                                  R_goal=giver_R),
             hold_other(1, base.GRASP_OPEN))
    mark("giver close")
    if not env._arm_is_holding(0):
        raise SystemExit("giver failed to grasp")
    lift0 = np.array([grasp0_eef[0], grasp0_eef[1],
                      rest_z + base.LIFT_ABOVE + base.PAD_Z_OFFSET])
    run_arm0(lift0, base.GRASP_CLOSE, real.GIVER_PRESENT_R,
             lambda: base.arrived(env, 0, lift0))
    mark("giver lift")
    present = np.array([
        grasp0_eef[0] if present_x is None else present_x,
        present_y, rest_z + base.PRESENT_Z_ABOVE + base.PAD_Z_OFFSET])
    run_arm0(present, base.GRASP_CLOSE, real.GIVER_PRESENT_R,
             lambda: base.arrived(env, 0, present))
    mark("giver present")
    if not env._arm_is_holding(0):
        raise SystemExit("giver lost the needle at present")

    hold0 = np.array(base.eef_of(env, 0))
    Rg = base.eef_R(env, 0)

    # ---------------- receiver: RL fine trajectory retargeted -----------------
    actions = load_rl_actions(args.actions)
    grasp1_site = np.array(base.suture_pinch_point(env, env.needle.chord))
    eef_grasp = grasp1_site + real.PAD_ALONG * real.RECV_EEF_Z
    # Optional safety offset along the wire, away from the giver (toward the tip).
    if args.grasp_offset_mm:
        axis = np.array(env.needle_tip_world()) - np.array(env.needle_tail_world())
        axis[2] = 0.0
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        eef_grasp = eef_grasp + (args.grasp_offset_mm / 1000.0) * axis
    R_target = real.RECV_R

    p_rel = Rg.T @ (eef_grasp - hold0)
    R_rel = Rg.T @ R_target
    q = Rot.from_matrix(R_rel)
    p = p_rel.copy()
    for a in actions[::-1]:
        p = p - a[:3] * ACTION_P_SCALE
        q = Rot.from_rotvec(a[3:] * ACTION_R_SCALE).inv() * q
    p_start, q_start = p.copy(), q
    targets = []
    for a in actions:
        p = p + a[:3] * ACTION_P_SCALE
        q = Rot.from_rotvec(a[3:] * ACTION_R_SCALE) * q
        targets.append((hold0 + Rg @ p, Rg @ q.as_matrix()))
    start_p = hold0 + Rg @ p_start
    start_R = Rg @ q_start.as_matrix()

    pregrasp = eef_grasp - 0.09 * real.RECV_EEF_Z
    run_arm1(pregrasp, R_target, base.GRASP_OPEN,
             lambda: base.arrived(env, 1, pregrasp, tol=0.006),
             max_steps=500)
    mark("receiver pregrasp")
    run_arm1(start_p, start_R, base.GRASP_OPEN,
             lambda: base.arrived(env, 1, start_p, tol=0.002)
             and real._rot_err(env, 1, start_R) < np.deg2rad(5.0),
             max_steps=400)
    mark("receiver RL start")

    check_vis("at RL start")
    for wi, (tp, tR) in enumerate(targets):
        w0 = steps_done[0]
        tol = args.waypoint_tol_mm / 1000.0
        rtol = np.deg2rad(args.waypoint_rot_tol_deg)
        if args.waypoint_fixed_steps > 0:
            ok = run_arm1(tp, tR, base.GRASP_OPEN, lambda: False,
                          max_steps=args.waypoint_fixed_steps)
        else:
            ok = run_arm1(tp, tR, base.GRASP_OPEN,
                          lambda: base.arrived(env, 1, tp, tol=tol)
                          and real._rot_err(env, 1, tR) < rtol,
                          max_steps=args.waypoint_max_steps)
        err = float(np.linalg.norm(np.array(tp) - base.eef_of(env, 1)))
        rerr = float(np.rad2deg(real._rot_err(env, 1, tR)))
        print(f"  rl wp {wi+1}/{len(targets)} steps={steps_done[0]-w0} ok={ok} "
              f"err={err*1000:.2f}mm rot={rerr:.2f}deg", flush=True)

    if args.waypoint_fixed_steps > 0 and targets:
        tp, tR = targets[-1]
        ok = run_arm1(tp, tR, base.GRASP_OPEN,
                      lambda: base.arrived(env, 1, tp, tol=0.0008)
                      and real._rot_err(env, 1, tR) < np.deg2rad(2.0),
                      max_steps=80)
        print(f"  final settle ok={ok} "
              f"err={np.linalg.norm(np.array(tp)-base.eef_of(env,1))*1000:.2f}mm "
              f"rot={np.rad2deg(real._rot_err(env,1,tR)):.2f}deg", flush=True)
        mark("receiver final settle")
    mark("receiver RL waypoints")

    # close receiver on the scripted target (the RL trajectory ends there)
    for _ in range(base.SETTLE_STEPS):
        step(real.arm_action_pose(env, 0, hold0, base.GRASP_CLOSE),
             real.arm_action_pose(env, 1, eef_grasp, base.GRASP_CLOSE,
                                  R_goal=R_target))
    check_vis("at receiver close")
    mark("receiver close")
    if not env._arm_is_holding(1):
        # small scripted safety correction, then retry
        for _ in range(60):
            step(real.arm_action_pose(env, 0, hold0, base.GRASP_CLOSE),
                 real.arm_action_pose(env, 1, eef_grasp, base.GRASP_CLOSE,
                                      R_goal=R_target))
        if not env._arm_is_holding(1):
            raise SystemExit("receiver failed to grasp")

    # release giver
    withdraw = np.array([hold0[0], hold0[1], hold0[2] + 0.16])
    for _ in range(base.WITHDRAW_STEPS):
        step(real.arm_action_pose(env, 0, withdraw, base.GRASP_OPEN),
             real.arm_action_pose(env, 1, eef_grasp, base.GRASP_CLOSE,
                                  R_goal=R_target))
    mark("giver withdraw")
    if not env._arm_is_holding(1):
        raise SystemExit("receiver lost the needle on release")

    lift = np.array([eef_grasp[0], eef_grasp[1], eef_grasp[2] + 0.10])
    for _ in range(60):
        step(real.arm_action_pose(env, 0, withdraw, base.GRASP_OPEN),
             real.arm_action_pose(env, 1, lift, base.GRASP_CLOSE,
                                  R_goal=R_target))

    mark("receiver lift")
    if video:
        video.close()
    ok = env._check_success()
    print(f"RL replay handover: success={ok} "
          f"reward={env.reward():.3f} steps={env.timestep}")
    print(f"  RL actions: {len(actions)} steps, total "
          f"{np.linalg.norm(actions[:, :3].sum(axis=0))*ACTION_P_SCALE*1000:.2f} mm "
          f"/ {np.rad2deg(np.linalg.norm(actions[:, 3:].sum(axis=0))*ACTION_R_SCALE):.2f} deg")
    print(f"  needle: {np.round(env._needle_pos, 4)}")
    print(f"  min VISIBLE gripper-gripper distance: {global_min[0]*1000:.3f} mm "
          f"({global_min[1][0] if global_min[1] else None} / {global_min[1][1] if global_min[1] else None})")
    print(f"  contacts: r0r1={stats['r0r1_steps']} steps, "
          f"hand-hand={stats['g0g1_steps']}, "
          f"needle-nonpad={stats['needle_body_steps']}, "
          f"needle-table pen={stats['max_pen_needle_tbl']*1000:.3f} mm")
    env.close()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
