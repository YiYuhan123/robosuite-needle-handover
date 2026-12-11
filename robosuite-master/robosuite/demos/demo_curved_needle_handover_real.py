"""Two-arm handover of a REAL-SIZE curved surgical needle (robosuite demo).

The other curved-needle demos scale the needle up so stock Panda pads can see
and pinch it: 14 cm / 21 cm chords and a 10-15 mm wire. This one uses dimensions
from an actual general-purpose suture needle:

    3/8 circle, 24 mm chord (tip to tail), 0.30 mm wire diameter
    sharpened over the last 3 mm, 30% tip radius

That is ~1000x smaller in volume than the "big" demo's needle, which changes
several things that are hard-coded in the larger variants:

* **Holder.** The posts must scale with the needle (they are passed explicitly
  below) and be tall enough that the 16 mm-tall gripper pads do not hit the
  table while closing on a 0.3 mm wire. A 20 mm holder does this.
* **Tolerances.** 10 mm arrival tolerances are a large fraction of the whole
  needle, so the entry point tightens ARRIVE_TOL / descend / align tolerances
  to ~1-2 mm and the missed-grasp retry to 0.5 mm.
* **Sag bias.** HANDOVER_Z_BIAS is an absolute metre lead for the receiving
  gripper. 12 mm (the big demo's value) would aim far below a 0.3 mm wire, so
  it is reduced to 0.5 mm.

Pose constraints (same three as the base demo, from the three papers):
  flat  -- arc plane horizontal (needle lying flat),
  aim   -- sharp tip offered to the receiving arm,
  grasp -- receiver pinches ~1/3 of the needle up from the thread (tail) end.

The demo reports these and the paper-level needle-in-EE residual, and counts
robot-robot / needle-robot contacts so "did anything interpenetrate?" is a
measured number rather than an impression.

Usage:
    python demo_curved_needle_handover_real.py --headless          # paper pose
    python demo_curved_needle_handover_real.py --headless --video
    python demo_curved_needle_handover_real.py --headless --smooth # tip-side variant
    python demo_curved_needle_handover_real.py --headless --require-suture
    python demo_curved_needle_handover_real.py --headless --debug  # pad/wire logs
"""

import argparse
import os
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import demo_curved_needle_handover as base
from two_arm_curved_needle import TwoArmCurvedNeedleHandover
from forcep_align_policy import ForcepAlignPolicy

# --------------------------------------------------------------------------- #
# Real-size needle                                                             #
# --------------------------------------------------------------------------- #
NEEDLE_RADIUS = 0.00015     # radius (0.30 mm diameter)
NEEDLE_CHORD = 0.024        # 24 mm tip to tail
TIP_TAPER_LENGTH = 0.003    # last 3 mm sharpen
TIP_RADIUS_FACTOR = 0.30
CURVATURE = 0.375           # 3/8 circle -- the common general-purpose needle

# Holder posts, scaled to the needle and tall enough for the pad to close on a
# 0.3 mm wire without dragging on the table (pads extend ~4.5 mm below the wire).
POST_SPAN = 0.20 * NEEDLE_CHORD      # +/- 4.8 mm along the chord
POST_HALF_X = 0.0015                 # along the chord
POST_HALF_Y = 0.0020                 # across the chord
POST_HALF_H = 0.0100                 # 20 mm tall

# Pad face width across the wire. The stock/environment value scales the pad's
# collision width with the wire radius (0.9 * radius = 0.27 mm half-width),
# which leaves only half a millimetre of lateral tolerance -- measured, the
# receiver's wire sat 0.5 mm outside the face and the jaws closed past it.
# A 3x factor gives a 1.8 mm-wide face, plenty for a 0.3 mm wire and still
# far narrower than the gap between the two grasp sites.
PAD_HALF_WIDTH_FACTOR = 3.0

# Real-scale contact tuning. At 0.6 mm the stock soft contact lets a 20 N finger
# push the wire >1 mm into a pad (measured: the jaws closed beside the wire and
# it was embedded 2.2 mm inside one pad). A stiffer solref plus a 5 N clamp --
# still 1000x the needle's weight, with friction 10 -- makes the jaws stop on
# the wire instead of crushing past it.
CONTACT_SOLREF = (0.002, 1.0)
GRIPPER_FORCE_MAX = 5.0

# Paper-pose giver: hold the thread/tail end, not the tip-side third. With the
# receiver 1/3 up from the tail this is the only arrangement in which the sharp
# tip points THROUGH the receiver (the `aim` constraint) without the receiver
# crossing the giver: tail at 0, giver at ~0.03 L, receiver at 0.40 L, tip at L.
# (Holding the tip-side third instead puts the giver between the receiver and
# the tip, so `aim` is wrong and the receiver has to reach around the giver.)
GIVER_TAIL_INSET = 0.03

# ForceP2 forceps: the jaws are narrow (~7 mm across), so the Panda-scale
# scripted residual of 2-4 mm in the closing direction can leave the 0.3 mm
# wire beside the closed jaws.  During the close stage, servo the giver target
# to the live wire with this gain (the demo already has ground-truth access;
# this only compensates the arm's steady-state position error).
FORCEPS_RECENTER_GAIN = 1.5

# The 0.60 m tool hangs ~0.27 kg with an offset COM; the receiver's OSC settles
# about 3.3 mm short along world x (the jaw-closing axis).  Pre-bias the
# receiver target by this amount so the pads land on the wire.
FORCEPS_RECV_BIAS = np.array([-0.0021, 0.0, 0.0])

# Tuning for a 24 mm needle. Module globals in the base demo are overridden per
# episode and restored afterwards.
REAL_TUNING = {
    "HANDOVER_Z_BIAS": {"parallel": 0.0005, "opposed": 0.0005},
    "ARRIVE_TOL": 0.0015,
    "DESCEND_Z_TOL": 0.0010,
    "APPROACH1_TOL": 0.0030,
    "ALIGN1_TOL": 0.0015,
    "ALIGN1_STALL_TOL": 0.0040,
    "GRASP_RETRY_DZ": 0.0005,
    "HOVER_ABOVE": 0.060,
    "LIFT_ABOVE": 0.100,
    "APPROACH_ABOVE": 0.060,
    "PRESENT_Z_ABOVE": 0.310,
    "SETTLE_STEPS": 40,
    "WITHDRAW_STEPS": 60,
    # Receiver aims a little beyond the strict 1/3 mark in paper mode: 0.40 L
    # from the tail is still inside the env's +-0.15 "roughly 1/3" tolerance
    # and leaves ~2 mm more clearance for the giver's tail-end grip.
    "SUTURE_INSET_FROM_TAIL": 0.40,
    "SUTURE_GRASP_FRACTION_FROM_TAIL": 0.40,
}

# --------------------------------------------------------------------------- #
# Tilted-side receiver                                                         #
# --------------------------------------------------------------------------- #
# With a 24 mm needle the two pinch sites are only ~14 mm apart (smooth mode),
# or ~8 mm (paper grasp). Two top-down Panda hands cannot occupy that volume:
# measured, both pads of arm0 sit inside arm1's hand shell for >1500 control
# steps and the receiver can never close.
#
# A fully horizontal approach (wrist 20 cm to the side) is kinematically
# unreachable for the Panda: the wrist pitch joint saturates 17 mm short of the
# needle. Sweeping the approach tilt and handover height found reachable
# combinations up to ~30 deg at z>=0.98 m and up to ~45 deg at z~1.13 m. The
# final choice is 45 deg at a 1.13 m handover point: it moves the receiver's
# wrist ~14 cm toward its own +y side, which removes all hand and forearm
# contact with the giver (measured 0 contact steps), while the jaws still close
# laterally (world x, across the needle chord). The giver stays top-down.
RECV_TILT_DEG = 45.0


def recv_frame(tilt_deg):
    """Receiver EE frame: local x = world x (jaw closing), z = approach axis.

    eef_z = (0, -sin a, -cos a): a=0 is straight down, a=90 is horizontal from
    the receiver's +y side. eef_x stays world x so the jaws close across the
    needle chord regardless of tilt.
    """
    a = np.deg2rad(tilt_deg)
    ex = np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, -np.sin(a), -np.cos(a)])
    ey = np.cross(ez, ex)
    return np.column_stack([ex, ey, ez])


RECV_R = recv_frame(RECV_TILT_DEG)
RECV_EEF_Z = RECV_R[:, 2].copy()

# Normal top-down giver pose for presentation (jaws along world x, approach -z).
# The yawed acquisition pose (giver_frame) is only used to pick the needle up;
# the wrist un-yaws during the lift so the hand does not sweep into the
# receiver's workspace while carrying the needle across.
GIVER_PRESENT_R = np.column_stack([
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, -1.0]),
])

# The eef site sits 3.6 mm on the finger side of the pad centre (see the base
# demo's PAD_Z_OFFSET), so to put the pads on the wire the eef must sit 3.6 mm
# back along +eef_z.
PAD_ALONG = -base.PAD_Z_OFFSET

ROT_GAIN = 2.0            # P gain on orientation error
MAX_ROT = 0.35            # action units; OSC scales by 0.5 rad -> <=0.175 rad/step
APPROACH1_POS_TOL = 0.006
APPROACH1_ROT_TOL = np.deg2rad(15.0)
ALIGN1_ROT_TOL = np.deg2rad(5.0)


def _rot_err(env, arm, R_goal):
    Rerr = R_goal @ base.eef_R(env, arm).T
    return float(np.linalg.norm(Rot.from_matrix(Rerr).as_rotvec()))


def _report_align_trace(trace, compute_s, dt=0.05):
    """Path-quality metrics for one receiver approach/align segment.

    ``trace`` is a list of (eef_position, target) recorded once per control
    step; ``compute_s`` is the total time spent producing the targets.
    """
    if len(trace) < 2:
        return
    P = np.array([t[0] for t in trace], dtype=float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    start, end = P[0], P[-1]
    chord = float(np.linalg.norm(end - start))
    path = float(seg.sum())
    # RMS deviation from the straight chord (path straightness).
    d = end - start
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    rel = P - start
    along = rel @ d
    dev = np.linalg.norm(rel - np.outer(along, d), axis=1)
    print(f"    align-trace: steps={len(P)} t={len(P)*dt:.2f}s "
          f"path={path*1000:.1f}mm chord={chord*1000:.1f}mm "
          f"ratio={path/max(chord,1e-9):.2f} "
          f"rms_dev={np.sqrt((dev**2).mean())*1000:.1f}mm "
          f"step_mean={seg.mean()*1000:.2f}mm step_max={seg.max()*1000:.2f}mm")
    print(f"    align-trace compute: {compute_s*1000:.1f}ms total, "
          f"{compute_s/max(len(P),1)*1e6:.1f}us/step")


def _dump_align_frame(env, grasp_site, eef_grasp):
    """Print the needle/receiver frames used by the RL align policy.

    Needle frame: origin at the arc centre, x = arc normal (body z),
    y = physical chord axis (body x), z = body y.  This makes the needle lie
    in the frame's y-z plane like the paper's needle frame, with the tangent
    running along y.
    """
    nid = env.sim.model.body_name2id(env.needle.root_body)
    p_b = np.array(env.sim.data.body_xpos[nid], dtype=float)
    R_b = np.array(env.sim.data.body_xmat[nid], dtype=float).reshape(3, 3)
    R_n = np.column_stack([R_b[:, 2], R_b[:, 0], R_b[:, 1]])
    c_b = np.array([0.0, -env.needle.arc_radius * np.cos(env.needle.theta_max), 0.0])
    p_n = p_b + R_b @ c_b
    T_n_w = np.eye(4)
    T_n_w[:3, :3] = R_n
    T_n_w[:3, 3] = p_n
    T_er_w = np.eye(4)
    T_er_w[:3, :3] = RECV_R
    T_er_w[:3, 3] = eef_grasp
    T_er_n = np.linalg.inv(T_er_w) @ T_n_w
    T_n_er = np.linalg.inv(T_er_n)
    print("[align-frame] needle body pos", np.round(p_b, 6),
          "R cols", np.round(R_b, 6).tolist())
    print("[align-frame] needle frame origin", np.round(p_n, 6),
          "R", np.round(R_n, 6).tolist())
    print("[align-frame] pinch", np.round(grasp_site, 6),
          "receiver target", np.round(eef_grasp, 6))
    print("[align-frame] T_n_w", np.round(T_n_w, 6).tolist())
    print("[align-frame] T_er_w", np.round(T_er_w, 6).tolist())
    print("[align-frame] T_er_n", np.round(T_er_n, 6).tolist())
    print("[align-frame] needle-in-receiver p", np.round(T_n_er[:3, 3], 6),
          "q", np.round(Rot.from_matrix(T_n_er[:3, :3]).as_quat(), 6).tolist())
    print("[align-frame] giver eef", np.round(base.eef_of(env, 0), 6),
          "recv eef", np.round(base.eef_of(env, 1), 6))


def giver_grasp_world(env):
    """World grasp point for arm0 (tail end in paper mode, tail third in smooth)."""
    if base.SMOOTH_NO_CROSS:
        return np.array(base.giver_pinch_point(env, env.needle.chord))
    return np.array(env.pinch_point_world(
        -env._tip_sign, inset=GIVER_TAIL_INSET * env.needle.chord))


def giver_frame(env):
    """Top-down giver orientation with the jaws square to the wire.

    The needle is curved, so at the tail-side grasp the wire tangent is 45-60
    degrees away from the chord. Closing along world x then meets the wire
    obliquely: the pad faces touch only at a corner and the 0.3 mm wire squeezes
    out of the seam (measured: both fingers reach their closed limit while the
    needle drops during lift). Here the jaw axis (local x) is set to the
    horizontal NORMAL of the wire at the grasp point, so the faces meet the wire
    squarely.
    """
    chord = env.needle.chord
    inset = base.SMOOTH_GIVER_TAIL_INSET if base.SMOOTH_NO_CROSS else GIVER_TAIL_INSET
    chord_off = chord / 2.0 - inset * chord          # local +x endpoint is the tail
    phi = np.arcsin(np.clip(chord_off / env.needle.arc_radius, -1.0, 1.0))
    t_local = np.array([np.cos(phi), -np.sin(phi), 0.0])
    t_world = env._needle_rot() @ t_local
    t_h = np.array([t_world[0], t_world[1], 0.0])
    t_h /= max(float(np.linalg.norm(t_h)), 1e-9)
    n = np.array([-t_h[1], t_h[0], 0.0])            # 90 deg from the wire, horizontal
    if np.dot(n, base.eef_R(env, 0)[:, 0]) < 0.0:   # keep the smaller wrist rotation
        n = -n
    zax = np.array([0.0, 0.0, -1.0])                # approach straight down
    yax = np.cross(zax, n)
    return np.column_stack([n, yax, zax])


def arm_action_pose(env, arm, target, grip, R_goal=None):
    """OSC_POSE action with an optional absolute orientation target."""
    if target is None:
        delta = np.zeros(3)
    else:
        dw = np.clip(base.POS_GAIN * (np.array(target) - base.eef_of(env, arm)),
                     -base.MAX_VEL, base.MAX_VEL)
        delta = base.base_R(env, arm).T @ dw
    if R_goal is None:
        rot = np.zeros(3)
    else:
        Rerr = np.asarray(R_goal) @ base.eef_R(env, arm).T
        rv = Rot.from_matrix(Rerr).as_rotvec()
        rot = base.base_R(env, arm).T @ np.clip(ROT_GAIN * rv, -MAX_ROT, MAX_ROT)
    return np.concatenate([delta, rot, [grip]])


class _WideVideoWriter(base._VideoWriter):
    """Fixed wide shot: both arms, the table and the handover volume.

    Unlike the tracking writer the free camera never moves, so the viewer can
    see the forceps mounted on each wrist and the full arm posture for the
    whole handover.  The needle becomes small (24 mm at ~2.8 m), but the
    magenta wire is still visible against the table.
    """

    def __init__(self, args, env):
        super().__init__(args)
        self.camera = None
        ctx = env.sim._render_context_offscreen
        ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ctx.cam.lookat[:] = np.array([
            0.0, 0.0, float(getattr(args, "wide_look_z", 1.30))
        ])
        ctx.cam.distance = float(getattr(args, "wide_distance", 2.80))
        ctx.cam.azimuth = float(getattr(args, "wide_azimuth", 180.0))
        ctx.cam.elevation = float(getattr(args, "wide_elevation", 6.0))


class _TrackingVideoWriter(base._VideoWriter):
    """Video writer whose camera follows the needle.

    A fixed camera cannot keep a 24 mm needle and the two grippers framed: the
    needle travels from the 20 mm holder to the 1.13 m handover point. Each
    frame the named camera is re-posed to look at the (smoothed) needle from a
    fixed world direction at a close distance, so the grippers stay large in
    frame through the approach, release and lift.
    """

    def __init__(self, args, env):
        super().__init__(args)
        # Render with the free camera: robosuite's fixed-camera render path
        # ignores runtime writes to model.cam_pos/cam_quat (verified: identical
        # frames), but the render context's free camera is re-read every frame.
        self.camera = None
        self.dist = float(getattr(args, "track_distance", 0.40))
        self.az = float(getattr(args, "track_azimuth", 180.0))
        self.el = float(getattr(args, "track_elevation", 5.0))
        self.look = np.array(env._needle_pos, dtype=float)
        self._update(env)

    def _update(self, env):
        # Low-pass the target so the camera does not jitter with the wire.
        self.look = 0.75 * self.look + 0.25 * np.array(env._needle_pos, dtype=float)
        ctx = env.sim._render_context_offscreen
        ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ctx.cam.lookat[:] = self.look
        ctx.cam.distance = self.dist
        ctx.cam.azimuth = self.az
        ctx.cam.elevation = self.el

    def add(self, env):
        self._update(env)
        super().add(env)


def run_episode_real(env, args, ep_idx, stats=None, on_handover=None):
    """Handover with a top-down giver and a tilted-side receiver."""
    env.reset()
    if args.video:
        if getattr(args, "wide_camera", False):
            video = _WideVideoWriter(args, env)
        elif getattr(args, "track_camera", True):
            video = _TrackingVideoWriter(args, env)
        else:
            video = base._VideoWriter(args)
    else:
        video = None
    contacts_by_stage = {}

    for _ in range(60):
        env.step(np.zeros(base.ACTION_DIM))
        if video:
            video.add(env)

    present_x = base.PRESENT_X[env.env_configuration]
    present_y = base.PRESENT_Y[env.env_configuration]
    print(f"[ep {ep_idx}] config={env.env_configuration} "
          f"needle at {np.round(env._needle_pos, 4)}  (side-approach receiver)")

    grasp0_world = giver_grasp_world(env)
    grasp0_eef = np.array([grasp0_world[0], grasp0_world[1],
                           grasp0_world[2] + base.PAD_Z_OFFSET])
    giver_R = giver_frame(env)
    rest_z = float(env._needle_pos[2])

    stage = 0
    stage_step = 0
    step = 0
    result = "timeout"
    retries0 = 0
    retries1 = 0
    arm0_grip, arm1_grip = base.GRASP_OPEN, base.GRASP_OPEN
    lift0_anchor = present_anchor = withdraw_anchor = lift1_anchor = None
    hold0 = None
    grasp1_site = eef_grasp = pregrasp = None
    handover_ready = handover_pose = None
    handover_strict = None
    recv_R = RECV_R
    recenter0 = 0
    rl_policy = getattr(args, "rl_policy_obj", None) \
        if getattr(args, "rl_align", False) else None
    rl_align_steps = 0
    align_trace = []
    align_compute_s = 0.0
    if rl_policy is not None and getattr(args, "debug", False):
        env._rl_debug = True

    def next_stage():
        nonlocal stage, stage_step
        stage += 1
        stage_step = 0

    while step < base.MAX_EPISODE_STEPS:
        target0 = target1 = None
        R1 = None
        R0 = giver_R if stage <= 2 else GIVER_PRESENT_R

        if stage == 0:      # approach0: hover above the near end
            target0 = np.array([grasp0_eef[0], grasp0_eef[1],
                                grasp0_eef[2] + base.HOVER_ABOVE])
        elif stage == 1:    # descend0
            target0 = grasp0_eef
        elif stage == 2:    # close0: pinch while softly tracking the live wire
            arm0_grip = base.GRASP_CLOSE
            live0 = giver_grasp_world(env)
            if args.forceps:
                # Feedback on the measured eef error, in world coordinates:
                # target = wire + gain * (wire - actual eef).  This cancels
                # the arm's steady-state offset rather than only blending the
                # target toward the wire.
                eef0 = np.array(base.eef_of(env, 0))
                grasp0_eef[:] = live0 + FORCEPS_RECENTER_GAIN * (live0 - eef0)
            else:
                grasp0_eef[:2] = 0.7 * grasp0_eef[:2] + 0.3 * live0[:2]
            target0 = grasp0_eef
        elif stage == 3:    # lift0
            if lift0_anchor is None:
                if args.forceps:
                    eef0 = np.array(base.eef_of(env, 0))
                    lift0_anchor = np.array([eef0[0], eef0[1],
                                             rest_z + base.LIFT_ABOVE])
                else:
                    lift0_anchor = np.array([grasp0_eef[0], grasp0_eef[1],
                                             rest_z + base.LIFT_ABOVE + base.PAD_Z_OFFSET])
            target0 = lift0_anchor
        elif stage == 4:    # present
            if present_anchor is None:
                px = grasp0_eef[0] if present_x is None else present_x
                present_anchor = np.array([px, present_y,
                                           rest_z + base.PRESENT_Z_ABOVE + base.PAD_Z_OFFSET])
            target0 = present_anchor
        elif stage == 5:    # approach1: settle, then rotate + pre-position
            if hold0 is None:
                hold0 = np.array(base.eef_of(env, 0))
            target0 = hold0
            if stage_step < base.SETTLE_STEPS:
                target1 = np.array(base.eef_of(env, 1))
            else:
                if grasp1_site is None:
                    grasp1_site = np.array(base.suture_pinch_point(env, env.needle.chord))
                    eef_grasp = grasp1_site + PAD_ALONG * RECV_EEF_Z
                    if args.forceps or args.forceps_receiver:
                        eef_grasp = eef_grasp + FORCEPS_RECV_BIAS
                    back = 0.10 if rl_policy is not None \
                        else float(getattr(args, "align_back", 0.09))
                    pregrasp = eef_grasp - back * RECV_EEF_Z
                    if rl_policy is not None:
                        # Freeze the scripted grasp in the needle frame; the
                        # RL policy servos the last 18 cm to this pose.
                        rl_policy.setup(eef_grasp, RECV_R, env)
                    if getattr(args, "dump_align_frame", False):
                        _dump_align_frame(env, grasp1_site, eef_grasp)
                target1 = pregrasp
                R1 = recv_R
        elif stage == 6:    # align1: RL approach/alignment or scripted advance
            target0 = hold0
            _t_compute = time.perf_counter()
            if rl_policy is not None:
                giver_pos = np.array(base.eef_of(env, 0))
                giver_R = base.eef_R(env, 0)
                recv_pos = np.array(base.eef_of(env, 1))
                recv_R_cur = base.eef_R(env, 1)
                target1, R1 = rl_policy.act(
                    env, giver_pos, giver_R, recv_pos, recv_R_cur)
                rl_align_steps += 1
            else:
                live = np.array(base.suture_pinch_point(env, env.needle.chord)) + \
                    PAD_ALONG * RECV_EEF_Z
                if args.forceps or args.forceps_receiver:
                    live = live + FORCEPS_RECV_BIAS
                if args.forceps or args.forceps_receiver:
                    eef1 = np.array(base.eef_of(env, 1))
                    eef_grasp = live + FORCEPS_RECENTER_GAIN * (live - eef1)
                else:
                    eef_grasp = 0.7 * eef_grasp + 0.3 * live
                target1 = eef_grasp
                R1 = recv_R
            align_compute_s += time.perf_counter() - _t_compute
        elif stage == 7:    # close1: keep tracking softly while the jaws close
            target0 = hold0
            live = np.array(base.suture_pinch_point(env, env.needle.chord)) + \
                PAD_ALONG * RECV_EEF_Z
            if args.forceps or args.forceps_receiver:
                live = live + FORCEPS_RECV_BIAS
            if args.forceps or args.forceps_receiver:
                eef1 = np.array(base.eef_of(env, 1))
                eef_grasp = live + FORCEPS_RECENTER_GAIN * (live - eef1)
            else:
                eef_grasp = 0.7 * eef_grasp + 0.3 * live
            target1 = eef_grasp
            R1 = recv_R
            arm1_grip = base.GRASP_CLOSE
        elif stage == 8:    # release0: withdraw away from the receiver corridor
            arm0_grip = base.GRASP_OPEN
            if hold0 is None:
                hold0 = np.array(base.eef_of(env, 0))
            if withdraw_anchor is None:
                # ForceP2 receiver: open the Panda pads in place for a moment
                # before withdrawing, otherwise the still-touching giver pad
                # drags the 0.3 mm wire out of the forceps on the way up.
                if getattr(args, "forceps_receiver", False) and stage_step < 20:
                    target0 = np.array(base.eef_of(env, 0))
                else:
                    # Straight up first: the giver's wrist is directly above its
                    # tail-end grip, so lifting vertically clears the receiver's
                    # tilted hand before any sideways motion.
                    withdraw_anchor = np.array([hold0[0], hold0[1], hold0[2] + 0.16])
                    target0 = withdraw_anchor
            else:
                target0 = withdraw_anchor
            target1 = np.array(base.eef_of(env, 1))
        elif stage == 9:    # lift1
            if lift1_anchor is None:
                lift1_anchor = np.array(base.eef_of(env, 1))
                lift1_anchor[2] = rest_z + base.LIFT_ABOVE + base.PAD_Z_OFFSET
            target0 = np.array(base.eef_of(env, 0))
            target1 = lift1_anchor
            R1 = recv_R

        a1 = arm_action_pose(env, 1, target1, arm1_grip, R_goal=R1)
        if rl_policy is not None and stage == 6:
            # The RL target is a 30 mm carrot; full OSC speed makes the final
            # centimetres feel like a lunge.  Run the RL segment at half speed
            # so contact with the wire is gentle.
            a1[:6] *= 0.7
        action = base.make_action(
            arm_action_pose(env, 0, target0, arm0_grip, R_goal=R0),
            a1,
        )
        if rl_policy is not None and getattr(env, "_rl_debug", False) \
                and stage == 6 and stage_step % 10 == 0:
            print(f"    rl_dbg step {stage_step}: eef={np.round(base.eef_of(env,1),4)} "
                  f"tgt={np.round(target1,4)} act={np.round(action[7:13],4)}")
        before_r0r1 = stats["r0r1_steps"] if stats is not None else 0
        env.step(action)
        if stage == 6 and target1 is not None:
            align_trace.append((np.array(base.eef_of(env, 1)),
                                np.array(target1, dtype=float)))
        if stats is not None and stats["r0r1_steps"] > before_r0r1:
            contacts_by_stage[stage] = contacts_by_stage.get(stage, 0) + 1
        if video:
            video.add(env)
        step += 1
        stage_step += 1

        # ------------- transitions ------------- #
        if stage == 0 and base.arrived(env, 0, target0):
            next_stage()
            print(f"  step {step}: {base.STAGE_NAMES[stage]} (descend onto wire)")
        elif stage == 1 and base.descend_done(env, 0, target0):
            # The needle is only 4 mg and rests on two tiny posts, so it can
            # drift a millimetre or two while the arm descends. Re-aim at the
            # live wire before closing -- otherwise the 1.8 mm-wide pad face
            # closes just beside it (measured 2.8 mm miss in paper mode).
            live0 = giver_grasp_world(env)
            err0 = float(np.linalg.norm(live0[:2] - grasp0_eef[:2]))
            if recenter0 < 6 and err0 > 0.0003:
                grasp0_eef[0], grasp0_eef[1] = live0[0], live0[1]
                recenter0 += 1
                print(f"  step {step}: recenter0 ({err0*1000:.1f} mm drift) -> "
                      f"re-aim at live wire")
            else:
                next_stage()
                print(f"  step {step}: {base.STAGE_NAMES[stage]} (close arm0)")
        elif stage == 2 and stage_step == base.SETTLE_STEPS:
            if getattr(args, "debug", False):
                wire0 = np.array(env.pinch_point_world(
                    -env._tip_sign,
                    inset=(GIVER_TAIL_INSET if not base.SMOOTH_NO_CROSS
                           else base.SMOOTH_GIVER_TAIL_INSET) * env.needle.chord))
                gripper0 = env.robots[0].gripper["right"]
                pad_names = (gripper0.important_geoms["left_fingerpad"]
                             + gripper0.important_geoms["right_fingerpad"])
                pcs0 = []
                for g in pad_names:
                    gid = env.sim.model.geom_name2id(g)
                    pcs0.append(env.sim.data.geom_xpos[gid].copy())
                q0 = []
                for j in gripper0.joints:
                    jid = env.sim.model.joint_name2id(j)
                    q0.append(float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]]))
                eef0 = np.array(base.eef_of(env, 0))
                R0 = base.eef_R(env, 0)
                rel = (wire0 - eef0)
                print(f"    close0 geom: q={np.round(q0,4)} "
                      f"padsep={np.linalg.norm(pcs0[0]-pcs0[1])*1000:.2f} mm "
                      f"wire={np.round(wire0,4)} eef={np.round(eef0,4)}")
                print(f"      eef->wire={np.round(rel*1000,2)} mm "
                      f"in_eef=({rel @ R0[:,0]*1000:.2f},"
                      f"{rel @ R0[:,1]*1000:.2f},{rel @ R0[:,2]*1000:.2f}) mm")
                for i, pc in enumerate(pcs0):
                    rel = (pc - wire0) * 1000
                    print(f"      pad{i+1} rel_wire={np.round(rel,2)} mm")
            if env._arm_is_holding(0):
                next_stage()
                print(f"  step {step}: grasp0 OK -> {base.STAGE_NAMES[stage]} (lift)")
            else:
                retries0 += 1
                if retries0 > 3:
                    result = "grasp0-failed"
                    print(f"  step {step}: arm0 failed to grasp ({retries0} tries)")
                    break
                print(f"  step {step}: grasp0 MISS ({retries0}/3), re-descend "
                      f"{base.GRASP_RETRY_DZ*1000:.1f} mm")
                grasp0_eef[2] -= base.GRASP_RETRY_DZ
                arm0_grip = base.GRASP_OPEN
                recenter0 = 0
                stage, stage_step = 1, 0
        elif stage == 3 and base.arrived(env, 0, target0):
            _, _, nh, th = env._get_task_info()
            if nh - th > env.height_threshold:
                next_stage()
                print(f"  step {step}: lift0 OK ({nh - th:.3f} m) -> {base.STAGE_NAMES[stage]}")
            else:
                result = "lift0-failed"
                print(f"  step {step}: needle did not rise ({nh - th:.3f} m)")
                break
        elif stage == 4 and base.arrived(env, 0, target0):
            next_stage()
            print(f"  step {step}: present OK -> {base.STAGE_NAMES[stage]} (arm1 side approach)")
        elif stage == 5 and stage_step >= base.SETTLE_STEPS and pregrasp is not None \
                and base.arrived(env, 1, target1, tol=APPROACH1_POS_TOL) \
                and _rot_err(env, 1, recv_R) < APPROACH1_ROT_TOL:
            next_stage()
            print(f"  step {step}: {base.STAGE_NAMES[stage]} "
                  f"(side advance to the wire; rot err {np.rad2deg(_rot_err(env,1,recv_R)):.1f} deg)")
        elif stage == 6:
            if rl_policy is not None:
                goal_p, goal_R = rl_policy.goal_world(env)
                err1 = float(np.linalg.norm(np.array(goal_p) - base.eef_of(env, 1)))
                rot1 = _rot_err(env, 1, goal_R)
                ok = err1 < 0.004 and rot1 < np.deg2rad(6.0)
                stalled = stage_step > 100 and err1 < 0.012 \
                    and rot1 < np.deg2rad(8.0)
                if ok or stalled:
                    if getattr(args, "debug", False):
                        _report_align_trace(align_trace, align_compute_s)
                    align_trace.clear()
                    align_compute_s = 0.0
                    next_stage()
                    print(f"  step {step}: RL align OK (pos={err1*1000:.2f} mm, "
                          f"rot={np.rad2deg(rot1):.1f} deg, "
                          f"{rl_align_steps} policy steps) -> "
                          f"{base.STAGE_NAMES[stage]}")
                elif stage_step >= 140:
                    result = "align1-failed"
                    print(f"  step {step}: RL align FAILED (pos={err1*1000:.2f} mm, "
                          f"rot={np.rad2deg(rot1):.1f} deg, {rl_align_steps} steps)")
                    break
            else:
                err1 = float(np.linalg.norm(np.array(target1) - base.eef_of(env, 1)))
                rot1 = _rot_err(env, 1, recv_R)
                if (err1 < base.ALIGN1_TOL and rot1 < ALIGN1_ROT_TOL) or \
                        (stage_step > 60 and err1 < base.ALIGN1_STALL_TOL and rot1 < ALIGN1_ROT_TOL):
                    if getattr(args, "debug", False):
                        _report_align_trace(align_trace, align_compute_s)
                    align_trace.clear()
                    align_compute_s = 0.0
                    next_stage()
                    print(f"  step {step}: align1 OK (pos={err1*1000:.2f} mm, "
                          f"rot={np.rad2deg(rot1):.1f} deg) -> {base.STAGE_NAMES[stage]}")
        elif stage == 7 and stage_step == base.SETTLE_STEPS:
            if getattr(args, "debug", False) and (
                getattr(args, "forceps", False) or getattr(args, "forceps_receiver", False)
            ):
                live = np.array(base.suture_pinch_point(env, env.needle.chord)) + PAD_ALONG * RECV_EEF_Z
                eef1 = np.array(base.eef_of(env, 1))
                R1 = base.eef_R(env, 1)
                rel = R1.T @ (live - eef1)
                g1 = env.robots[1].gripper["right"]
                pad_names = (g1.important_geoms["left_fingerpad"]
                             + g1.important_geoms["right_fingerpad"])
                print(f"    recv eef->wire={np.round(rel*1000,2)} mm "
                      f"eef={np.round(eef1,4)} live={np.round(live,4)}")
                for nm in pad_names:
                    gid = env.sim.model.geom_name2id(nm)
                    pc = env.sim.data.geom_xpos[gid]
                    print(f"      {nm} rel_wire={np.round((pc-live)*1000,2)} mm")
                for c in env.sim.data.contact[: env.sim.data.ncon]:
                    n1 = env.sim.model.geom_id2name(c.geom1) or ""
                    n2 = env.sim.model.geom_id2name(c.geom2) or ""
                    if "needle_" in n1 + n2 and ("jaw1_pad" in n1 + n2 or "jaw2_pad" in n1 + n2):
                        print(f"      contact {n1} <-> {n2} dist={c.dist*1000:.3f} mm")
            if getattr(args, "debug", False) and not (
                getattr(args, "forceps", False) or getattr(args, "forceps_receiver", False)
            ):
                # Pad / wire geometry at the moment of the close.
                pcs = []
                for g in ("gripper1_right_finger1_pad_collision",
                          "gripper1_right_finger2_pad_collision"):
                    gid = env.sim.model.geom_name2id(g)
                    pcs.append(env.sim.data.geom_xpos[gid].copy())
                q1 = float(env.sim.data.qpos[env.sim.model.jnt_qposadr[
                    env.sim.model.joint_name2id("gripper1_right_finger_joint1")]])
                q2 = float(env.sim.data.qpos[env.sim.model.jnt_qposadr[
                    env.sim.model.joint_name2id("gripper1_right_finger_joint2")]])
                print(f"    close1 geom: q1={q1:.4f} q2={q2:.4f} "
                      f"padsep={np.linalg.norm(pcs[0]-pcs[1])*1000:.2f} mm "
                      f"wire={np.round(base.suture_pinch_point(env, env.needle.chord),4)}")
                wire = np.array(base.suture_pinch_point(env, env.needle.chord))
                e1 = np.array(base.eef_of(env, 1))
                R1c = base.eef_R(env, 1)
                for i, pc in enumerate(pcs):
                    rel = pc - wire
                    print(f"      pad{i+1} rel_wire={np.round(rel*1000,2)} mm  "
                          f"in_eef=({rel @ R1c[:,0]*1000:.2f},"
                          f"{rel @ R1c[:,1]*1000:.2f},{rel @ R1c[:,2]*1000:.2f}) mm")
                for gname in ("gripper1_right_finger1_pad_collision",
                              "gripper1_right_finger2_pad_collision"):
                    gid = env.sim.model.geom_name2id(gname)
                    Rg = env.sim.data.geom_xmat[gid].reshape(3, 3)
                    s = env.sim.model.geom_size[gid]
                    loc = Rg.T @ (wire - env.sim.data.geom_xpos[gid])
                    print(f"      {gname.split('_')[3]} wire_in_pad={np.round(loc*1000,2)} mm "
                          f"half_size={np.round(s*1000,2)} mm")
                print(f"      eef1={np.round(e1,4)} target={np.round(target1,4)} "
                      f"err={np.linalg.norm(e1-np.array(target1))*1000:.2f} mm")
                for c in env.sim.data.contact[: env.sim.data.ncon]:
                    n1 = env.sim.model.geom_id2name(c.geom1) or ""
                    n2 = env.sim.model.geom_id2name(c.geom2) or ""
                    if "needle_" in n1 + n2 and "pad_collision" in n1 + n2:
                        print(f"      {n1} <-> {n2} dist={c.dist*1000:.3f} mm "
                              f"normal={np.round(c.frame[:3],2)}")
            if env._arm_is_holding(1):
                handover_ready = env.suture_ready(1)
                handover_pose = env.suture_pose_error(1)
                if getattr(args, "refine", False):
                    goal_p, goal_R = base.ideal_grasp_goal(env)
                    dp, dr = base.rel_pose_error(env, 1, goal_p, goal_R)
                    handover_strict = (dp, dr)
                    print(f"           paper-level needle-in-EE pose: "
                          f"pos={dp*1000:.2f} mm (target <=1.00), "
                          f"rot={np.rad2deg(dr):.2f} deg (target <=5.00)")
                if on_handover is not None:
                    on_handover(env)
                next_stage()
                print(f"  step {step}: grasp1 OK -> {base.STAGE_NAMES[stage]} (arm0 releases)")
                print(f"           {base.grip_separation_report(env)}")
            else:
                retries1 += 1
                if retries1 > 4:
                    result = "grasp1-failed"
                    print(f"  step {step}: arm1 failed to grasp ({retries1} tries)")
                    break
                print(f"  step {step}: grasp1 MISS ({retries1}/4), re-approach")
                arm1_grip = base.GRASP_OPEN
                grasp1_site = eef_grasp = pregrasp = None
                stage, stage_step = 5, 0
        elif stage == 8 and stage_step >= base.WITHDRAW_STEPS:
            if env._arm_is_holding(1):
                next_stage()
                print(f"  step {step}: arm0 clear, arm1 still holding -> {base.STAGE_NAMES[stage]}")
                print(f"           {base.pose_report(env, 1)}")
            else:
                result = "release-lost-needle"
                print(f"  step {step}: arm1 lost the needle during release")
                break
        elif stage == 9 and stage_step >= base.SETTLE_STEPS:
            success = env._check_success()
            ready = env.suture_ready(1)
            _, _, nh, th = env._get_task_info()
            a0h, a1h, _, _ = env._get_task_info()
            print(f"  step {step}: lift1 done, needle {nh-th:.3f} m above table, "
                  f"success={success}, reward={env.reward():.3f}, "
                  f"hold0={a0h}, hold1={a1h}")
            print(f"           {base.pose_report(env, 1)}")
            if handover_pose is not None:
                print(f"           at handover: flat={handover_pose['flat']:.3f} "
                      f"aim={handover_pose['aim']:.3f} grasp={handover_pose['grasp']:.3f} "
                      f"ready={handover_ready}")
            pose_bad = (handover_ready is False) or (ready is False)
            strict_ok = True
            if handover_strict is not None:
                strict_ok = (handover_strict[0] <= 0.001
                             and handover_strict[1] <= np.deg2rad(5.0))
            if success and args.require_suture and (pose_bad or not strict_ok):
                result = "handover-ok-pose-not-suture-ready"
            else:
                result = "success" if success else "failed"
            break

        if getattr(args, "debug", False) and not getattr(args, "forceps", False):
            if stage in (5, 6) and step % 200 == 0 and target1 is not None:
                e1 = base.eef_of(env, 1)
                print(f"    dbg step {step}: arm1 eef={np.round(e1,4)} "
                      f"target={np.round(target1,4)} "
                      f"pos_err={np.linalg.norm(np.array(target1)-e1)*1000:.1f} mm "
                      f"rot_err={np.rad2deg(_rot_err(env,1,recv_R)):.1f} deg")

            if stage in (3, 4) and step % 10 == 0:
                _, _, nh, th = env._get_task_info()
                gq = []
                for j in (1, 2):
                    jid = env.sim.model.joint_name2id(f"gripper0_right_finger_joint{j}")
                    gq.append(float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]]))
                print(f"    dbg step {step}: stage {base.STAGE_NAMES[stage]} "
                      f"eef0_z={base.eef_of(env,0)[2]:.4f} needle_height={nh-th:.4f} m "
                      f"hold0={env._arm_is_holding(0)} finger_q={np.round(gq,4)}")

            if stage == 8 and step % 5 == 0:
                n_nd = 0
                for c in env.sim.data.contact[: env.sim.data.ncon]:
                    n1 = env.sim.model.geom_id2name(c.geom1) or ""
                    n2 = env.sim.model.geom_id2name(c.geom2) or ""
                    if "needle_" in n1 + n2 and ("pad_collision" in n1 + n2):
                        n_nd += 1
                print(f"    dbg step {step}: arm1_hold={env._arm_is_holding(1)} "
                      f"arm0_hold={env._arm_is_holding(0)} pad_wire_contacts={n_nd} "
                      f"needle={np.round(env._needle_pos,4)}")

        if stage_step >= base.MAX_PHASE_STEPS:
            result = f"stage-timeout@{base.STAGE_NAMES[stage]}"
            print(f"  step {step}: phase timeout at {base.STAGE_NAMES[stage]}")
            if target1 is not None:
                e1 = base.eef_of(env, 1)
                print(f"    arm1 eef={np.round(e1,4)} target={np.round(target1,4)} "
                      f"pos_err={np.linalg.norm(np.array(target1)-e1)*1000:.1f} mm "
                      f"rot_err={np.rad2deg(_rot_err(env,1,recv_R)):.1f} deg")
            for arm in (0, 1):
                pts = []
                for k in (3, 4, 5, 6, 7):
                    nm = f"robot{arm}_link{k}"
                    try:
                        bid = env.sim.model.body_name2id(nm)
                        pts.append((nm, np.round(env.sim.data.body_xpos[bid], 3)))
                    except Exception:
                        pass
                print(f"    robot{arm} link xyz: {pts}")
            # joint positions vs limits for the receiver
            for j in range(1, 8):
                jid = env.sim.model.joint_name2id(f"robot1_joint{j}")
                adr = env.sim.model.jnt_qposadr[jid]
                print(f"    robot1_joint{j}: q={env.sim.data.qpos[adr]:+.3f} "
                      f"range=[{env.sim.model.jnt_range[jid][0]:+.3f},"
                      f"{env.sim.model.jnt_range[jid][1]:+.3f}]")
            print("    contacts involving robot1:")
            for c in env.sim.data.contact[: env.sim.data.ncon]:
                n1 = env.sim.model.geom_id2name(c.geom1) or ""
                n2 = env.sim.model.geom_id2name(c.geom2) or ""
                if "robot1" in n1 + n2 or "gripper1" in n1 + n2:
                    print(f"      {n1} <-> {n2}  dist={c.dist*1000:.3f} mm")
            break

    if video:
        video.close()
    if contacts_by_stage:
        named = {base.STAGE_NAMES[k]: v for k, v in sorted(contacts_by_stage.items())}
        print(f"  robot0<->robot1 contact steps by stage: {named}")
    print(f"[ep {ep_idx}] result = {result}  (steps = {step})")
    return result


def _make_contact_monitor(env):
    """Wrap env.step and accumulate robot-robot / needle-robot contact stats."""
    stats = {
        "r0r1_steps": 0,       # control steps with any robot0-robot1 contact
        "g0g1_steps": 0,       # ... specifically hand/gripper vs hand/gripper
        "needle_r_steps": 0,   # needle touching a robot while arm0 also holds
        "needle_body_steps": 0,  # needle vs robot geometry that is NOT a finger pad
        "max_pen_r0r1": 0.0,   # deepest robot0-robot1 penetration (m)
        "max_pen_needle_body": 0.0,
        "max_pen_needle_tbl": 0.0,
        "r0r1_pairs": set(),
    }

    def is_r0(n):
        return n.startswith("robot0_") or n.startswith("gripper0_")

    def is_r1(n):
        return n.startswith("robot1_") or n.startswith("gripper1_")

    def is_hand(n):
        return ("hand_collision" in n or "link7" in n or "finger" in n or "pad" in n)

    original = env.step

    def step(action):
        env_out = original(action)
        r0r1 = g0g1 = needle_r = needle_body = False
        for c in env.sim.data.contact[: env.sim.data.ncon]:
            n1 = env.sim.model.geom_id2name(c.geom1) or ""
            n2 = env.sim.model.geom_id2name(c.geom2) or ""
            if (is_r0(n1) and is_r1(n2)) or (is_r1(n1) and is_r0(n2)):
                r0r1 = True
                stats["max_pen_r0r1"] = max(stats["max_pen_r0r1"], -float(c.dist))
                stats["r0r1_pairs"].add(tuple(sorted((n1, n2))))
                if is_hand(n1) and is_hand(n2):
                    g0g1 = True
            if ("needle_" in n1 and (is_r0(n2) or is_r1(n2))) or \
               ("needle_" in n2 and (is_r0(n1) or is_r1(n1))):
                needle_r = True
                other = n2 if "needle_" in n1 else n1
                if "pad_collision" not in other:
                    needle_body = True
                    stats["max_pen_needle_body"] = max(
                        stats["max_pen_needle_body"], -float(c.dist))
                    if stats.get("first_needle_pair") is None:
                        stats["first_needle_pair"] = tuple(sorted((n1, n2)))
                        print(f"  [contact] first needle-vs-tool contact: {n1} <-> {n2}")
            if ("needle_" in n1 and "table" in n2) or ("needle_" in n2 and "table" in n1):
                stats["max_pen_needle_tbl"] = max(stats["max_pen_needle_tbl"], -float(c.dist))
        stats["r0r1_steps"] += int(r0r1)
        stats["g0g1_steps"] += int(g0g1)
        stats["needle_r_steps"] += int(needle_r)
        stats["needle_body_steps"] += int(needle_body)
        return env_out

    env.step = step
    return stats


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", choices=["opposed"], default="opposed",
                        help="two-arm base layout (the real-size side approach is "
                             "tuned for opposed)")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-width", type=int, default=640)
    parser.add_argument("--video-height", type=int, default=480)
    parser.add_argument("--camera", default="handoverview",
                        choices=["agentview", "needleview", "handoverview",
                                 "needlegraspview"])
    parser.add_argument("--track-camera", dest="track_camera", action="store_true",
                        default=True,
                        help="(default) video camera follows the needle")
    parser.add_argument("--no-track-camera", dest="track_camera",
                        action="store_false",
                        help="use the fixed --camera view instead")
    parser.add_argument("--track-distance", type=float, default=0.40,
                        help="camera distance from the needle in tracking mode (m)")
    parser.add_argument("--track-azimuth", type=float, default=180.0,
                        help="camera azimuth around the needle (deg; 0 = +x side)")
    parser.add_argument("--track-elevation", type=float, default=5.0,
                        help="camera elevation above the needle (deg)")
    parser.add_argument("--wide-camera", action="store_true",
                        help="fixed wide shot of both arms and the table "
                             "(instead of the close needle-tracking camera)")
    parser.add_argument("--wide-distance", type=float, default=2.80,
                        help="wide camera distance from the scene center (m)")
    parser.add_argument("--wide-look-z", type=float, default=1.30,
                        help="wide camera look-at height (m)")
    parser.add_argument("--wide-azimuth", type=float, default=180.0,
                        help="wide camera azimuth (deg; 0 = +x side)")
    parser.add_argument("--wide-elevation", type=float, default=6.0,
                        help="wide camera elevation (deg)")
    parser.add_argument("--dump-align-frame", action="store_true",
                        help="print the needle/receiver frames used for the "
                             "RL approach/align policy")
    parser.add_argument("--stock-fingers", action="store_true",
                        help="render the wide stock Panda finger meshes (they "
                             "visually interpenetrate on a real-size needle); "
                             "default is slim needle-driver-style jaws")
    parser.add_argument("--require-suture", action="store_true",
                        help="gate success on the pose constraint too")
    parser.add_argument("--debug", action="store_true",
                        help="print per-stage pad/wire geometry and tracking errors")
    parser.add_argument("--snapshot", action="store_true",
                        help="at the handover moment, render a sweep of free-camera "
                             "views into ./cam_sweep/ (camera selection aid)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper-grasp", dest="paper_grasp", action="store_true",
                      default=True,
                      help="(default) paper pose: giver holds the tail, receiver a "
                           "third up from the tail; satisfies flat + aim + grasp.")
    mode.add_argument("--smooth", dest="paper_grasp", action="store_false",
                      help="non-crossed variant: receiver holds the tip side. "
                           "flat + aim are kept, but the 1/3 grasp is not.")
    parser.add_argument("--collide-hands", action="store_true", default=True,
                        help="(default) keep wrist/palm collision shells")
    parser.add_argument("--allow-hand-clip", action="store_true",
                        help="disable wrist/palm collisions (hands may overlap)")
    parser.add_argument("--refine", action="store_true",
                        help="measure the paper-level needle-in-EE pose")
    parser.add_argument("--radius-mm", type=float, default=NEEDLE_RADIUS * 2000,
                        help="wire diameter in mm (default 0.30)")
    parser.add_argument("--chord-mm", type=float, default=NEEDLE_CHORD * 1000,
                        help="chord length in mm (default 24)")
    parser.add_argument("--recv-tilt-deg", type=float, default=RECV_TILT_DEG,
                        help="receiver approach tilt from vertical (default 45; "
                             "0=top-down, 90=horizontal)")
    parser.add_argument("--forceps", action="store_true",
                        help="replace the Panda hand with the ForceP2 surgical "
                             "forceps (rigid 0.60 m needle driver); lifts both "
                             "robot bases so the tip reaches the needle")
    parser.add_argument("--forceps-receiver", action="store_true",
                        help="hybrid: keep the Panda giver on arm0 and put the "
                             "ForceP2 forceps on the receiving arm1 (the side "
                             "handover is the forceps' natural grasp)")
    parser.add_argument("--base-lift", type=float, default=0.45,
                        help="robot base lift for --forceps in metres (default 0.45)")
    parser.add_argument("--align-back", type=float, default=0.09,
                        help="scripted receiver staging distance behind the "
                             "grasp in metres (default 0.09); RL uses 0.10")
    parser.add_argument("--rl-align", action="store_true",
                        help="replace the receiver's final 10 cm approach/align "
                             "with the DDPG+BC policy (ForceP2 only); jaw close "
                             "and release stay scripted")
    parser.add_argument("--rl-policy", default=os.path.join(
                            os.path.dirname(os.path.abspath(__file__)),
                            "../../../rl_repro/runs/forcep_align_s6/last.pt"),
                        help="checkpoint for --rl-align (default: the trained "
                             "27-D ForceP2 align policy)")
    args = parser.parse_args()

    # Receiver approach frame for this run.
    global RECV_R, RECV_EEF_Z, PAD_ALONG
    RECV_R = recv_frame(args.recv_tilt_deg)
    RECV_EEF_Z = RECV_R[:, 2].copy()

    if args.forceps and args.forceps_receiver:
        parser.error("--forceps and --forceps-receiver are mutually exclusive")
    if args.rl_align:
        if not args.forceps:
            parser.error("--rl-align requires --forceps (both ForceP2 arms)")
        args.rl_policy_obj = ForcepAlignPolicy(args.rl_policy)
        print(f"[rl-align] policy: {args.rl_policy}")

    # ForceP2's eef site is already the jaw pinch point, so the Panda-specific
    # 3.6 mm pad lead is zero.  In the hybrid mode only the receiver changes;
    # the Panda giver must keep its stock offset.
    if args.forceps:
        base.PAD_Z_OFFSET = 0.0
        PAD_ALONG = 0.0
    elif args.forceps_receiver:
        PAD_ALONG = 0.0

    radius = args.radius_mm / 2000.0
    chord = args.chord_mm / 1000.0

    base.SMOOTH_NO_CROSS = not args.paper_grasp
    env = TwoArmCurvedNeedleHandover(
        robots=["Panda", "Panda"],
        gripper_types=(
            ["PandaGripper", "Forcep2Gripper"] if args.forceps_receiver
            else ("Forcep2Gripper" if args.forceps else "default")
        ),
        base_lift=(
            [0.0, args.base_lift] if args.forceps_receiver
            else (args.base_lift if args.forceps else 0.0)
        ),
        # The 0.60 m tool bodies sweep a much larger volume than the stock
        # hand; in the both-forceps mode put the two arm-link groups on
        # separate collision bits so the tools cannot shove the other arm.
        allow_arm_interpenetration=(True if args.forceps else None),
        env_configuration=args.config,
        needle_radius=radius,
        needle_chord=chord,
        curvature=CURVATURE,
        tip_taper_length=TIP_TAPER_LENGTH,
        tip_radius_factor=TIP_RADIUS_FACTOR,
        n_segments=24,
        post_span=POST_SPAN,
        post_half_x=POST_HALF_X,
        post_half_y=POST_HALF_Y,
        post_half_h=POST_HALF_H,
        pad_half_width_factor=PAD_HALF_WIDTH_FACTOR,
        contact_solref=CONTACT_SOLREF,
        gripper_force_max=GRIPPER_FORCE_MAX,
        slim_finger_visuals=(False if args.forceps else not args.stock_fingers),
        has_renderer=not args.headless and not args.video,
        has_offscreen_renderer=args.headless or args.video,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=True,
        control_freq=20,
        horizon=3000,
        ignore_done=True,
        hard_reset=True,
        controller_configs=base.default_controller_configs(),
        render_camera=args.camera,
        seed=args.seed,
        collide_hands=not args.allow_hand_clip,
        # A ForceP2 receiving arm (either mode) needs its base further back: its
        # wrist sits 0.42 m behind the side-approach eef, and at y=0.50 that
        # wrist would fold into the shoulder.
        opposed_base_y=([0.50, 1.00] if (args.forceps or args.forceps_receiver) else 0.50),
    )
    # The needle rests ~19 mm above the table on its 20 mm holder, so the
    # threshold must clear that: 50 mm above the table means "genuinely lifted",
    # not "still on the holder".
    env.height_threshold = 0.050
    if getattr(args, "debug", False):
        env._forcep2_debug = True

    if env.action_spec[0].shape[0] != base.ACTION_DIM:
        raise SystemExit("Unexpected action dimension.")

    print(f"  needle: 3/8 circle, {chord*1000:.1f} mm chord, "
          f"{radius*2000:.2f} mm wire, mass~{env.needle_mass*1e6:.1f} mg")
    print(f"  holder: {2*POST_HALF_H*1000:.0f} mm tall posts")
    print(f"  receiver: {args.recv_tilt_deg:.0f} deg tilt from vertical")

    stats = _make_contact_monitor(env)
    env._contact_stats = stats

    # Save and override the base module's tuning for this needle size.
    saved = {}
    for key, val in REAL_TUNING.items():
        saved[key] = getattr(base, key)
        setattr(base, key, val)
    saved["SMOOTH_GIVER_TAIL_INSET"] = base.SMOOTH_GIVER_TAIL_INSET
    saved["SMOOTH_RECV_TIP_INSET"] = base.SMOOTH_RECV_TIP_INSET
    base.SMOOTH_GIVER_TAIL_INSET = 0.20
    base.SMOOTH_RECV_TIP_INSET = 0.20

    if getattr(args, "forceps", False):
        args.video_prefix = "curved_needle_real_forceps"
    elif getattr(args, "forceps_receiver", False):
        args.video_prefix = "curved_needle_real_forceps_recv"
    else:
        args.video_prefix = "curved_needle_real"
    if getattr(args, "rl_align", False):
        args.video_prefix += "_rl"
    if getattr(args, "wide_camera", False):
        args.video_prefix += "_wide"

    def _snapshot(env):
        import os
        from PIL import Image

        out = os.path.join(os.getcwd(), "cam_sweep")
        os.makedirs(out, exist_ok=True)
        look = np.array(env._needle_pos, dtype=float)
        dist = float(getattr(args, "track_distance", 0.40))
        azis = [-90, -45, 0, 45, 90, 135, 180]
        elevs = [-25, 0, 20, 45]
        ctx = env.sim._render_context_offscreen
        ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ctx.cam.lookat[:] = look
        ctx.cam.distance = dist
        tiles = []
        for el_deg in elevs:
            row = []
            for az_deg in azis:
                ctx.cam.azimuth = az_deg
                ctx.cam.elevation = el_deg
                img = env.sim.render(width=426, height=320, camera_name=None)[::-1]
                Image.fromarray(img).save(
                    os.path.join(out, f"az{az_deg}_el{el_deg}.png"))
                row.append(Image.fromarray(img))
            tiles.append(row)
        w, h = tiles[0][0].size
        montage = Image.new("RGB", (w * len(azis), h * len(elevs)))
        for rr, row in enumerate(tiles):
            for cc, im in enumerate(row):
                montage.paste(im, (cc * w, rr * h))
        montage.save(os.path.join(out, "montage.png"))
        # Quantify VISUAL overlap between the two grippers. The collision
        # monitor cannot see this: the coarse finger-body collision shells are
        # disabled, and the pads only keep their (shrunk) collision geoms.
        if getattr(args, "forceps", False) or getattr(args, "forceps_receiver", False):
            return
        vis = ["gripper0_right_finger_joint1_slim_visual",
               "gripper0_right_finger_joint2_slim_visual",
               "gripper0_right_finger1_pad_collision",
               "gripper0_right_finger2_pad_collision",
               "gripper0_right_hand_visual"]
        vis1 = ["gripper1_right_finger_joint1_slim_visual",
                "gripper1_right_finger_joint2_slim_visual",
                "gripper1_right_finger1_pad_collision",
                "gripper1_right_finger2_pad_collision",
                "gripper1_right_hand_visual"]
        print("  visual gripper-gripper distances (negative = interpenetration):")
        for a in vis:
            for b in vis1:
                if "hand" in a and "hand" not in b:
                    continue
                if "hand" in b and "hand" not in a:
                    continue
                try:
                    ga = env.sim.model.geom_name2id(a)
                    gb = env.sim.model.geom_name2id(b)
                    d = mujoco.mj_geomDistance(
                        env.sim.model._model, env.sim.data._data, ga, gb,
                        0.25, np.zeros(6))
                    print(f"    {a.split('_')[-2]}/{b.split('_')[-2]}: "
                          f"{d*1000:.2f} mm")
                except Exception as exc:
                    print("    distance failed:", a, b, exc)
        print(f"  snapshot: wrote camera sweep to {out}/montage.png")

    try:
        results = [run_episode_real(env, args, ep, stats,
                                    on_handover=_snapshot if args.snapshot else None)
                   for ep in range(args.episodes)]
    finally:
        for key, val in saved.items():
            setattr(base, key, val)

    print("contact summary:")
    print(f"  robot0<->robot1 contact steps : {stats['r0r1_steps']}")
    print(f"  hand<->hand contact steps     : {stats['g0g1_steps']}")
    print(f"  deepest robot0<->robot1 pen.  : {stats['max_pen_r0r1']*1000:.3f} mm")
    print(f"  needle vs robot non-pad steps : {stats['needle_body_steps']}")
    print(f"  deepest needle vs non-pad pen.: {stats['max_pen_needle_body']*1000:.3f} mm")
    print(f"  needle<->table penetration    : {stats['max_pen_needle_tbl']*1000:.3f} mm")
    if stats["r0r1_pairs"]:
        print("  robot0/robot1 pairs in contact:")
        for a, b in sorted(stats["r0r1_pairs"]):
            print(f"    {a}  <->  {b}")

    env.close()
    n_ok = sum(r == "success" for r in results)
    print(f"done. {n_ok}/{len(results)} episodes succeeded: {results}")


if __name__ == "__main__":
    main()
