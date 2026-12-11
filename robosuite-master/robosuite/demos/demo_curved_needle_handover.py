"""Scripted two-arm handover of a curved surgical needle (robosuite demo).

Runs a deterministic, phase-based policy on ``TwoArmCurvedNeedleHandover``
(see ``two_arm_curved_needle.py``) that performs the whole surgical needle
transfer:

    1. arm0 approaches the needle sitting on its holder on the table,
    2. descends and pinches one free end of the curved needle,
    3. lifts the needle clear of the holder,
    4. presents the needle at a shared handover point between the arms,
    5. arm1 approaches and pinches the *other* end,
      6. arm0 releases and withdraws,
      7. arm1 lifts the needle clear  ->  env._check_success().

Suture-scene pose constraint
----------------------------
A bare geometric hand-off is not enough for suturing: the receiving gripper
must end up holding the needle the way a surgeon does before a stitch. This
demo therefore also drives and reports the pose constraint defined in the env
(``suture_pose_error`` / ``suture_ready``), which encodes the shared finding of
the three papers this task follows:

* HOUSTON (Wilcox et al., ICRA 2022) -- the pre-handover pose must be FLAT,
  arc plane parallel to the table ("this flat configuration is critical for the
  grasping step"), with the needle tip pointing at the receiving arm.
* Chiu et al. (ICRA 2021) -- the receiver should grasp the needle "roughly one
  third needle length FROM THE SUTURE THREAD", i.e. a third of the way up from
  the blunt tail end (two thirds from the tip); their surgeon preset is
  alpha = 4pi/3 with d = 6.5-8 mm. This leaves the pointed end free to enter
  tissue while the thread trails behind.
* SutureBot (Haworth et al., 2025) -- pickup hands the needle over with the two
  grippers at opposite ends (one near the tip, one near the base), so the tip is
  the end offered on.

The present stage aims the needle at arm1 accordingly, each stage printout
shows the three residuals, and ``--require-suture`` makes success depend on the
pose constraint as well as the geometric hand-off.

Both base layouts are supported:

    python demo_curved_needle_handover.py --config parallel
    python demo_curved_needle_handover.py --config opposed

Add ``--headless`` to run without a window (useful over SSH) and ``--video``
to write an MP4 of the run.

Key geometry (all verified empirically, see the env module):

* The needle is a 3/8-circle arc of 7 mm wire with a 10 cm chord -- a scaled-up
  real suture needle, sized so stock Panda pads can actually pinch it.
* It rests flat, bulging sideways, on TWO posts placed either side of the apex,
  so both endpoints hang free for the grippers.
* The bases are pulled in (parallel 0.14 m half-spacing, opposed 0.60 m) so the
  two arms' workspaces overlap; at the stock 0.6 m spacing they never meet and
  no handover point exists.
* Pinching a few mm inside an endpoint (``GRASP_INSET``) seats the pads on a
  full wire segment; grabbing the bare tip lets the needle slip, especially in
  the opposed layout where the pads close along the wire's own chord.

Usage:
    python demo_curved_needle_handover.py                    # parallel, GUI
    python demo_curved_needle_handover.py --config opposed
    python demo_curved_needle_handover.py --headless --episodes 3
    python demo_curved_needle_handover.py --video --headless
    python demo_curved_needle_handover.py --config opposed --require-suture
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from two_arm_curved_needle import TwoArmCurvedNeedleHandover

# --------------------------------------------------------------------------- #
# Control tuning                                                              #
# --------------------------------------------------------------------------- #
POS_GAIN = 3.0            # proportional gain for the position servo
MAX_VEL = 0.05            # max eef travel per control step (m); slow = stable
ARRIVE_TOL = 0.010        # xy arrival tolerance (m)
DESCEND_Z_TOL = 0.006     # z tolerance while descending onto the wire

GRASP_OPEN = -1.0
GRASP_CLOSE = 1.0

# The eef site sits ~3.6 mm below the pad centre along the approach axis, so the
# site must be aimed this much lower for the PADS to land on the wire.
PAD_Z_OFFSET = -0.0036
# Pinch this far in from the endpoint, onto a full capsule segment. Measured per
# layout: 22 mm seats the pads on a fuller section of the wire in parallel (where
# 10 mm left arm1 dropping the needle on release in some seeds, and 28 mm runs
# past the usable arc), while opposed prefers the shallower 10 mm. Using one
# value for both costs about 2 seeds either way.
GRASP_INSET = {"parallel": 0.022, "opposed": 0.010}
# arm1 aims this far BELOW the far end. The wire droops a little under the
# contact force of arm1's descent; without the offset the pads close just above
# it. The amount differs by layout because the approach direction does:
#   * opposed  -- arm1 comes in along the needle's own axis, and the free half
#     sags noticeably, so ~12 mm of lead is right.
#   * parallel -- the needle is held level and steady (verified: ends level to
#     <2 mm, and arm0 keeps its pose to 0.3 mm once the arm-arm link collisions
#     are filtered), so there is almost no sag and a large lead would make the
#     pads close ~2 cm below the wire.
HANDOVER_Z_BIAS = {"parallel": 0.004, "opposed": 0.012}

# ---- smooth, non-crossed handover ----------------------------------------- #
# The paper's "receiver 1/3 from the thread" is physically on the giver's side
# of an opposed layout, so reaching it makes the receiver cross the giver's
# hand/forearm.  With stock Pandas that produces contact and a slide.  The
# smooth mode instead uses the natural non-crossed split: giver on the tail
# side, receiver on the tip side, each on its own side of the workspace.
SMOOTH_NO_CROSS = False
SMOOTH_GIVER_TAIL_INSET = 0.20   # giver pinches 20% of the chord from the tail
SMOOTH_RECV_TIP_INSET = 0.20     # receiver pinches 20% of the chord from the tip

HOVER_ABOVE = 0.10        # hover height above the grasp point before descending
LIFT_ABOVE = 0.18         # lift height above the resting needle (clears the posts)
APPROACH_ABOVE = 0.10     # arm1 hover height above the handover point

# Where the needle is presented for handover.
#
# This is the delicate part, and it is set by measured reach, not guesswork.
# In the parallel layout both bases sit on the -x side (y = -/+ 0.14), so their
# workspaces only touch along y = 0: arm0 can work y <= 0 and arm1 y >= 0, and
# neither can cross. The needle's chord lies along x (the pads close along y),
# so arm0's pinch and the far end share a y but differ by ~8 cm in x -- and the
# arc's lateral bulge pushes the far end a further ~5 cm off in y. To land the
# far end inside arm1's zone, arm0 must push its own pinch PAST y = 0, which it
# can only do high up: measured at z = 1.05 arm0 reaches y = +0.06 (far end
# then sits at y ~ 0.00) while arm1 also reaches y = 0.00. Hence PRESENT_Z is
# set near that height, and the presentation y is arm0's far limit.
PRESENT_X = {"parallel": None, "opposed": 0.0}
PRESENT_Y = {"parallel": 0.00, "opposed": -0.05}
PRESENT_Z_ABOVE = 0.13    # handover height above the resting needle (z ~ 0.95)
PINCH_SEPARATION = 0.08   # chord distance between the two graspable points

# ---- suture-scene pose constraint ----------------------------------------- #
# The papers' prescription, expressed as what the demo actively does.
#
# Chiu et al.: "Standard practice for surgeons is to regrasp the suture needle
# roughly one third needle length from the suture thread" -- a third of the way
# along measured from the THREAD (blunt tail) end, which is two thirds from the
# sharp tip. SutureBot's needle pickup agrees in spirit: the two grippers take
# opposite ends, one "near its tip" and the other "near the base".
#
# The needle lies flat already (its arc plane is horizontal on the table), and
# arm0's pinch keeps it flat through the lift and present stages, so the "flat"
# constraint is satisfied by construction; the presentation just has to keep the
# tip pointing at arm1 and hand over a pinch site a third of the way back from
# the thread end.
#
# NOTE ON DIRECTION: the fractions below state which end they count from.
# Getting this backwards (counting from the opposite end) is a silent
# half-needle error that still produces a small-looking residual, because the
# residual only compares against whatever target is configured.
#
# The two arms take the two ends, a third of the needle apart:
#   arm0 (giver)     : a third of the way up from the TIP
#   arm1 (receiver)  : a third of the way up from the TAIL  (the paper's rule)
SUTURE_GRASP_FRACTION_FROM_TAIL = 1.0 / 3.0   # arm1, the paper's prescription
SUTURE_GRASP_FRACTION_FROM_TIP = SUTURE_GRASP_FRACTION_FROM_TAIL  # arm0, by symmetry
# Inset from an ENDPOINT that lands the pinch there. The pinch point is
# addressed as ``chord_off = sign * (chord/2 - inset)``, so the inset is a
# distance IN FROM THE ENDPOINT and equals the fraction of the chord.
SUTURE_INSET_FROM_TAIL = SUTURE_GRASP_FRACTION_FROM_TAIL
SUTURE_INSET_FROM_TIP = SUTURE_GRASP_FRACTION_FROM_TIP

SETTLE_STEPS = 25         # steps to let a gripper command settle before checking
WITHDRAW_STEPS = 70       # steps for arm0's retreat after releasing
MAX_PHASE_STEPS = 1500
MAX_EPISODE_STEPS = 8000

# Alignment tolerances. These are absolute metres, so a real-size needle needs
# much tighter values than the 14-21 cm demos; they are module globals so a
# small-needle entry point can override them without touching the policy.
APPROACH1_TOL = 0.012     # stage 5 hover arrival
ALIGN1_TOL = 0.008        # stage 6 descent arrival (tight)
ALIGN1_STALL_TOL = 0.030  # stage 6 stalled-but-close-enough fallback
GRASP_RETRY_DZ = 0.004    # extra descent after a missed pinch

STAGE_NAMES = [
    "approach0",   # hover above the near end
    "descend0",    # lower until the pads straddle the wire
    "close0",      # pinch the near end
    "lift0",       # raise the needle off its holder
    "present",     # carry it to the handover point
    "approach1",   # arm1 hovers beside the far end
    "align1",      # arm1 moves to the far end (grasp pose)
    "close1",      # pinch the far end
    "release0",    # arm0 opens and withdraws
    "lift1",       # arm1 raises the needle clear -> success
]

ACTION_DIM = 14  # 2 robots x (6 OSC_POSE + 1 gripper)


# --------------------------------------------------------------------------- #
# Small control helpers                                                       #
# --------------------------------------------------------------------------- #
def make_action(a0, a1):
    return np.concatenate([a0, a1])


def base_R(env, arm):
    """World rotation of the robot's base frame (the OSC_POSE input frame)."""
    prefix = env.robots[arm].robot_model.naming_prefix
    bid = env.sim.model.body_name2id(prefix + "base")
    return env.sim.data.body_xmat[bid].reshape(3, 3)


def eef_of(env, arm):
    return env._eef0_xpos if arm == 0 else env._eef1_xpos


def arm_action(env, arm, target, grip):
    """OSC_POSE delta action: P-control toward ``target`` + a gripper command."""
    if target is None:
        delta = np.zeros(3)
    else:
        delta_world = np.clip(POS_GAIN * (np.array(target) - eef_of(env, arm)), -MAX_VEL, MAX_VEL)
        delta = base_R(env, arm).T @ delta_world
    return np.concatenate([delta, np.zeros(3), [grip]])


# --------------------------------------------------------------------------- #
# Paper-level pose measurement (Chiu et al.: 1 mm / 5 deg needle-in-EE)        #
# --------------------------------------------------------------------------- #
def eef_R(env, arm):
    """World rotation of the arm's gripper site (local z = approach axis)."""
    site_id = env.robots[arm].eef_site_id["right"]
    return env.sim.data.site_xmat[site_id].reshape(3, 3)


def needle_normal(env):
    n = env._needle_rot() @ np.array([0.0, 0.0, 1.0])
    return n / max(float(np.linalg.norm(n)), 1e-9)


def needle_tangent_world(env):
    """World tangent of the needle at the 1/3-from-tail grasp site."""
    needle = env.needle
    if SMOOTH_NO_CROSS:
        chord_off = -(needle.chord / 2.0 - SMOOTH_RECV_TIP_INSET * needle.chord)
    else:
        chord_off = needle.chord / 2.0 - SUTURE_INSET_FROM_TAIL * needle.chord
    phi = np.arcsin(np.clip(chord_off / needle.arc_radius, -1.0, 1.0))
    t_local = np.array([np.cos(phi), -np.sin(phi), 0.0])
    t_world = env._needle_rot() @ t_local
    return t_world / max(float(np.linalg.norm(t_world)), 1e-9)


def receiver_target_pose(env, bias=0.0):
    """Ideal receiving-EE pose: pads on the wire, approach along the normal,
    jaws along the tangent.  ``bias=0`` is the paper-level grasp pose."""
    n = needle_normal(env)
    t = needle_tangent_world(env)
    grasp = suture_pinch_point(env, env.needle.chord)
    site_pos = grasp + n * (PAD_Z_OFFSET - bias)
    z_col = -n
    c = np.cross(z_col, t)
    c /= max(float(np.linalg.norm(c)), 1e-9)
    x_cur = eef_R(env, 1)[:, 0]
    x_cur = x_cur - np.dot(x_cur, z_col) * z_col
    if np.dot(c, x_cur) < 0.0:
        c = -c
    y_col = np.cross(z_col, c)
    y_col /= max(float(np.linalg.norm(y_col)), 1e-9)
    c = np.cross(y_col, z_col)
    c /= max(float(np.linalg.norm(c)), 1e-9)
    return site_pos, np.column_stack([c, y_col, z_col])


def needle_pose_in_ee(env, arm):
    p_ee = np.asarray(eef_of(env, arm), dtype=float)
    R_ee = eef_R(env, arm)
    p_n = np.asarray(env._needle_pos, dtype=float)
    R_n = env._needle_rot()
    return R_ee.T @ (p_n - p_ee), R_ee.T @ R_n


def ideal_grasp_goal(env):
    """Needle pose in the receiving EE frame for the ideal paper grasp."""
    p_ideal, R_ideal = receiver_target_pose(env, bias=0.0)
    return (R_ideal.T @ (env._needle_pos - p_ideal),
            R_ideal.T @ env._needle_rot())


def rel_pose_error(env, arm, goal_p, goal_R):
    p, R = needle_pose_in_ee(env, arm)
    dp = float(np.linalg.norm(p - goal_p))
    dr = float(Rot.from_matrix(goal_R.T @ R).magnitude())
    return dp, dr


def arrived(env, arm, target, tol=ARRIVE_TOL):
    return float(np.linalg.norm(np.array(target) - eef_of(env, arm))) < tol


def arrived_xy(env, arm, target, tol=ARRIVE_TOL):
    return float(np.linalg.norm(np.array(target)[:2] - eef_of(env, arm)[:2])) < tol


def descend_done(env, arm, target, z_tol=DESCEND_Z_TOL):
    """Descend arrival: xy aligned and z at or just past the target."""
    return arrived_xy(env, arm, target) and float(eef_of(env, arm)[2]) <= float(target[2]) + z_tol


def suture_pinch_point(env, chord):
    """Pinch point for the RECEIVING arm that satisfies the pre-throw constraint.

    Chiu et al. put the receiver a third of the needle length from the THREAD
    (blunt tail) end -- their surgeon preset is alpha = 4pi/3 with d = 6.5-8 mm.
    That is the same point as two thirds from the sharp tip, and it leaves the
    pointed end free to enter tissue while the thread trails behind.

    Addressing the end by ROLE (``env._tip_sign``) rather than by "whichever
    endpoint is nearer the gripper" is what puts the grasp in the right place:
    the needle is asymmetric, and a nearest-endpoint test picks the same end for
    both arms when they start above the needle's centre.

    Note the receiver is still OFFERED the tip end (see the ``aim`` constraint);
    holding a third of the way from the tail is what leaves that tip free.
    """
    if SMOOTH_NO_CROSS:
        # receiver on the tip side (its own side of the opposed layout)
        return np.array(env.pinch_point_world(env._tip_sign,
                                              inset=SMOOTH_RECV_TIP_INSET * chord))
    # The tail (thread) end and a third of the chord in from it.
    return np.array(env.pinch_point_world(-env._tip_sign, inset=SUTURE_INSET_FROM_TAIL * chord))


def giver_pinch_point(env, chord):
    """Pinch point for the GIVING arm: a third of the way up from the TIP end.

    This is the mirror of ``suture_pinch_point`` and is what puts the two
    grippers at opposite ends of the needle. SutureBot's needle pickup has the
    left gripper take the needle "near its tip" before handing it to the right,
    which takes it "near the base"; the papers' shared picture is two grippers at
    the two ends, not one hand at the mid-point.

    Holding the mid-point instead (the earlier behaviour) left only ~2.4 cm
    between the two pinches on a 14 cm needle, so the receiving gripper had to
    close essentially on top of the giving one. A third from each end separates
    them by a third of the needle (~4.7 cm).

    A third of the way in from the tip -- rather than the bare tip -- is
    deliberate: an endpoint grab makes the needle a pendulum and it is dropped
    during the present stage (measured).
    """
    if SMOOTH_NO_CROSS:
        # giver on the tail side (its own side of the opposed layout)
        return np.array(env.pinch_point_world(-env._tip_sign,
                                              inset=SMOOTH_GIVER_TAIL_INSET * chord))
    # The tip end and a third of the chord in from it.
    return np.array(env.pinch_point_world(env._tip_sign, inset=SUTURE_INSET_FROM_TIP * chord))


def pose_report(env, arm=1):
    """Compact one-line summary of the suture-scene pose residuals.

    The measured grasp fraction is printed alongside the residual and labelled
    with the end it counts from, so the direction is visible in the run output
    rather than only in the code (a wrong direction would otherwise look like a
    small, plausible residual).
    """
    e = env.suture_pose_error(arm)
    ready = env.suture_ready(arm)
    frac = env.needle_grasp_fraction_from_tail(arm)
    target = env.suture_grasp_fraction_from_tail
    return (f"pose[flat={e['flat']:.2f} aim={e['aim']:.2f} grasp={e['grasp']:.2f} "
            f"total={e['total']:.2f} frac_from_tail={frac:.2f}(target {target:.2f}) "
            f"ready={ready}]")


def grip_separation_report(env):
    """One-line report of how far apart the two grippers grip the needle.

    The surgical picture is two grippers at opposite ENDS of the needle, so a
    third of its length apart. A collapse here is what makes the arms crowd or
    overlap: when the giving arm held the mid-point this read 0.024 m (17% of
    the needle), i.e. the receiving gripper had to close within 2.4 cm of the
    giving one.

    Must be called while BOTH arms hold the needle. Once the giving arm
    withdraws, its gripper is off the wire and the projection clamps to an
    endpoint, making the number meaningless.
    """
    g0, g1 = env.grip_points_world()
    sep = env.grip_separation()
    pct = env.grip_separation_fraction()
    return (f"grip_sep={sep:.3f}m ({pct:.0%} of needle)  "
            f"giver={np.round(g0, 3)} receiver={np.round(g1, 3)}")


# --------------------------------------------------------------------------- #
# Episode                                                                     #
# --------------------------------------------------------------------------- #
def run_episode(env, args, ep_idx):
    env.reset()
    if env.has_renderer:
        env.viewer.set_camera(camera_id=0)

    video = _VideoWriter(args) if args.video else None

    # ---- let the scene settle so the arc seats on its posts ----
    for _ in range(60):
        env.step(np.zeros(ACTION_DIM))
        if video:
            video.add(env)
        if env.has_renderer:
            env.render()

    present_x = PRESENT_X[env.env_configuration]
    present_y = PRESENT_Y[env.env_configuration]
    handover_bias = HANDOVER_Z_BIAS[env.env_configuration]
    print(f"[ep {ep_idx}] config={env.env_configuration}  needle at {np.round(env._needle_pos, 3)}")

    # ---- arm0 grasps the needle a third of the way up from the TIP end ----
    # The surgical pattern is two grippers at OPPOSITE ends of the needle, not
    # one hand in the middle: SutureBot's needle pickup has the left gripper take
    # the needle "near its tip" then hand it to the right, which takes it "near
    # the base". Grabbing near the apex (the earlier behaviour) put arm0's pinch
    # at the needle's mid-point and left arm1 only ~2.4 cm of separation from it,
    # i.e. the two grippers had to close on top of each other.
    #
    # So arm0 takes the tip-side third and arm1 the tail-side third; the two
    # pinch points then sit a third of the needle apart (~4.7 cm on this 14 cm
    # needle), which is the arrangement the papers describe.
    #
    # This is NOT a bare-endpoint grab. Holding the extreme tip makes the needle
    # a pendulum and it is lost during the present stage (measured); a third of
    # the way in from the tip keeps a real wire segment between the pads and
    # leaves the grip balanced enough to carry.
    #
    # SUTURE-SCENE ORIENTATION. The tip must be the end offered to arm1, and in
    # the opposed layout it already is: the needle's yaw at reset puts the sharp
    # tip on arm1's side (measured tip_response = +1.0), so the receiving arm is
    # offered the point -- the surgical pre-throw arrangement. This is set by the
    # environment, not by the policy, because the giving arm cannot roll a thin
    # pinched wire (a full-scale wrist-yaw command leaves the heading unchanged).
    grasp0_world = giver_pinch_point(env, env.needle.chord)
    grasp0_eef = np.array([grasp0_world[0], grasp0_world[1], grasp0_world[2] + PAD_Z_OFFSET])
    rest_z = float(env._needle_pos[2])

    stage = 0
    stage_step = 0
    step = 0
    result = "timeout"
    retries0 = 0
    retries1 = 0

    arm0_grip, arm1_grip = GRASP_OPEN, GRASP_OPEN
    lift0_anchor = present_anchor = None
    hold0 = None                     # arm0 pose frozen during the handover
    grasp1_eef = None                # arm1's aim point (re-read each step)
    best1 = None                     # best align residual seen this stage
    near_enough = [False]            # arm1 close enough to freeze the target
    frozen = [None]                  # the frozen far-end target
    withdraw_anchor = None
    lift1_anchor = None
    hold1 = None                     # arm1's frozen close pose

    # optional paper-level measurement (no motion change)
    measure_pose = bool(getattr(args, "refine", False))
    handover_strict = None           # (pos, rot) needle-in-EE at handover
    handover_ready = None            # suture_ready while both arms hold
    handover_pose = None             # flat/aim/grasp at handover

    def next_stage():
        nonlocal stage, stage_step
        stage += 1
        stage_step = 0

    while step < MAX_EPISODE_STEPS:
        target0 = target1 = None

        if stage == 0:      # approach0: hover above the near end
            target0 = np.array([grasp0_eef[0], grasp0_eef[1], grasp0_eef[2] + HOVER_ABOVE])

        elif stage == 1:    # descend0: lower onto the wire
            target0 = grasp0_eef

        elif stage == 2:    # close0
            arm0_grip = GRASP_CLOSE

        elif stage == 3:    # lift0: raise the needle off the holder
            if lift0_anchor is None:
                lift0_anchor = np.array([grasp0_eef[0], grasp0_eef[1],
                                         rest_z + LIFT_ABOVE + PAD_Z_OFFSET])
            target0 = lift0_anchor

        elif stage == 4:    # present: carry the needle to the handover point. Keep
                            # arm0's own grasp x (the far end's x is tied to it)
                            # unless the layout overrides it, and move y/z to the
                            # shared spot.
            if present_anchor is None:
                px = grasp0_eef[0] if present_x is None else present_x
                present_anchor = np.array([px, present_y,
                                           rest_z + PRESENT_Z_ABOVE + PAD_Z_OFFSET])
            target0 = present_anchor

        elif stage == 5:    # approach1: let the needle settle, capture the far end
                            # ONCE, and hover above it. No live tracking: the
                            # needle is held by arm0 and the capture happens after
                            # it has stopped swinging, so a fixed target is both
                            # accurate and -- crucially -- convergent. (Refreshing
                            # the target while hovering was measured to break the
                            # opposed layout: 10/10 -> 0/10.)
            if hold0 is None:
                hold0 = np.array(eef_of(env, 0))
            target0 = hold0
            if stage_step < SETTLE_STEPS:
                target1 = np.array(eef_of(env, 1))          # hold, let it settle
            else:
                if grasp1_eef is None:
                    # Aim arm1's pinch at the suture-constrained site (about a
                    # third of the way up from the thread end), not the bare end.
                    grasp1_eef = suture_pinch_point(env, env.needle.chord) + \
                        np.array([0.0, 0.0, PAD_Z_OFFSET - handover_bias])
                target1 = np.array([grasp1_eef[0], grasp1_eef[1],
                                    grasp1_eef[2] + APPROACH_ABOVE])

        elif stage == 6:    # align1: descend straight onto the captured far end.
                            # The target stays fixed so the descent converges.
            target0 = hold0
            if grasp1_eef is None:      # safety: capture if stage 5 never did
                grasp1_eef = suture_pinch_point(env, env.needle.chord) + \
                    np.array([0.0, 0.0, PAD_Z_OFFSET - handover_bias])
            target1 = grasp1_eef

        elif stage == 7:    # close1: pinch the far end. The target keeps softly
                            # tracking the live wire: it creeps a little as the
                            # pads close, and following it is what seats the pinch
                            # (freezing here was measured to drop opposed from
                            # 10/10 to 1/10).
            target0 = hold0
            live = suture_pinch_point(env, env.needle.chord) + \
                np.array([0.0, 0.0, PAD_Z_OFFSET - handover_bias])
            if grasp1_eef is not None:
                grasp1_eef = 0.6 * grasp1_eef + 0.4 * live
            target1 = grasp1_eef
            arm1_grip = GRASP_CLOSE

        elif stage == 8:    # release0: arm0 opens and withdraws.
            arm0_grip = GRASP_OPEN
            if hold0 is None:
                hold0 = np.array(eef_of(env, 0))
            if withdraw_anchor is None:
                # Withdraw AWAY from arm1's corridor, along the direction that
                # separates the two layouts: in opposed the arms face each other
                # along y, so arm0 backs off in -y; in parallel arm1 approaches
                # from +y, so backing off in -y would drag the needle across its
                # grip -- there arm0 rises instead.
                #
                # Two geometry-derived alternatives were tried and both measured
                # WORSE, so the plain rule stays: backing off along the
                # grip-to-grip offset runs along the needle itself (both grips
                # are on it) and swings the needle ~180 deg (aim 1.30 vs 0.13);
                # backing off perpendicular to the needle gives aim 0.48.
                if env.env_configuration == "parallel":
                    withdraw_anchor = np.array([hold0[0], hold0[1], hold0[2] + 0.16])
                else:
                    withdraw_anchor = np.array([hold0[0], hold0[1] - 0.14, hold0[2] + 0.08])
            target0 = withdraw_anchor
            # arm1 keeps holding the far end where it grabbed it
            target1 = np.array(eef_of(env, 1))

        elif stage == 9:    # lift1: arm1 raises the needle clear
            if lift1_anchor is None:
                lift1_anchor = np.array(eef_of(env, 1))
                lift1_anchor[2] = rest_z + LIFT_ABOVE + PAD_Z_OFFSET
            target0 = np.array(eef_of(env, 0))
            target1 = lift1_anchor

        action = make_action(
            arm_action(env, 0, target0, arm0_grip),
            arm_action(env, 1, target1, arm1_grip),
        )
        env.step(action)
        if video:
            video.add(env)
        if env.has_renderer:
            env.render()
        step += 1
        stage_step += 1

        # ---------------- transitions and checks ---------------- #
        if stage == 0 and arrived(env, 0, target0):
            next_stage()
            print(f"  step {step}: {STAGE_NAMES[stage]} (descend onto wire)")

        elif stage == 1 and descend_done(env, 0, target0):
            next_stage()
            print(f"  step {step}: {STAGE_NAMES[stage]} (close arm0)")

        elif stage == 2 and stage_step == SETTLE_STEPS:
            if env._arm_is_holding(0):
                next_stage()
                print(f"  step {step}: grasp0 OK -> {STAGE_NAMES[stage]} (lift)")
            else:
                retries0 += 1
                if retries0 > 3:
                    result = "grasp0-failed"
                    print(f"  step {step}: arm0 failed to grasp the needle ({retries0} tries)")
                    break
                print(f"  step {step}: grasp0 MISS ({retries0}/3), re-descending {GRASP_RETRY_DZ*1000:.1f} mm deeper")
                grasp0_eef[2] -= GRASP_RETRY_DZ
                arm0_grip = GRASP_OPEN
                stage, stage_step = 1, 0

        elif stage == 3 and arrived(env, 0, target0):
            _, _, nh, th = env._get_task_info()
            if nh - th > env.height_threshold:
                next_stage()
                print(f"  step {step}: lift0 OK ({nh - th:.3f} m off table) -> {STAGE_NAMES[stage]}")
            else:
                print(f"  step {step}: needle did not rise ({nh - th:.3f} m)")
                result = "lift0-failed"
                break

        elif stage == 4 and arrived(env, 0, target0):
            next_stage()
            print(f"  step {step}: present OK -> {STAGE_NAMES[stage]} (arm1 approaches far end)")

        elif stage == 5 and arrived(env, 1, target1, tol=APPROACH1_TOL):
            next_stage()
            print(f"  step {step}: {STAGE_NAMES[stage]} (arm1 descends onto the wire)")

        elif stage == 6:
            # Accept arrival on tolerance, OR once arm1 has stopped making
            # progress: the needle still creeps a little under arm0's pinch, so
            # insisting on a tight tolerance can stall forever. Committing to
            # the close is safe -- if the pads miss, stage 7 retries and re-reads.
            err1 = float(np.linalg.norm(np.array(target1) - eef_of(env, 1)))
            best1 = err1 if best1 is None else min(best1, err1)
            stalled = stage_step > 40 and (best1 - err1) < 1e-4 and stage_step % 40 == 0
            if err1 < ALIGN1_TOL or (stalled and err1 < ALIGN1_STALL_TOL):
                next_stage()
                print(f"  step {step}: align1 OK (err={err1:.4f}) -> {STAGE_NAMES[stage]} (close arm1)")

        elif stage == 7 and stage_step == SETTLE_STEPS:
            if env._arm_is_holding(1):
                if measure_pose:
                    goal_p, goal_R = ideal_grasp_goal(env)
                    dp, dr = rel_pose_error(env, 1, goal_p, goal_R)
                    handover_strict = (dp, dr)
                    handover_ready = env.suture_ready(1)
                    handover_pose = env.suture_pose_error(1)
                    print(f"           paper-level needle-in-EE pose: "
                          f"pos={dp*1000:.2f} mm (target <=1.00), "
                          f"rot={np.rad2deg(dr):.2f} deg (target <=5.00)")
                next_stage()
                print(f"  step {step}: grasp1 OK -> {STAGE_NAMES[stage]} (arm0 releases)")
                # Both arms hold the needle right now -- the only moment the grip
                # separation is meaningful. (After arm0 withdraws its gripper is
                # off the needle, so projecting it later clamps to an endpoint
                # and reports a meaningless ~0.)
                print(f"           {grip_separation_report(env)}")
            else:
                retries1 += 1
                if retries1 > 4:
                    result = "grasp1-failed"
                    print(f"  step {step}: arm1 failed to grasp the needle ({retries1} tries)")
                    break
                print(f"  step {step}: grasp1 MISS ({retries1}/4), re-aligning on the far end")
                arm1_grip = GRASP_OPEN
                grasp1_eef = None          # re-capture the (settled) far end
                best1 = None
                near_enough[0] = False
                frozen[0] = None
                stage, stage_step = 5, 0

        elif stage == 8 and stage_step >= WITHDRAW_STEPS:
            if env._arm_is_holding(1):
                next_stage()
                print(f"  step {step}: arm0 clear, arm1 still holding -> {STAGE_NAMES[stage]} (lift)")
                print(f"           {pose_report(env, 1)}")
            else:
                result = "release-lost-needle"
                print(f"  step {step}: arm1 lost the needle during the handover")
                break

        elif stage == 9 and stage_step >= SETTLE_STEPS:
            success = env._check_success()
            ready = env.suture_ready(1)
            _, _, nh, th = env._get_task_info()
            print(f"  step {step}: lift1 done, needle {nh - th:.3f} m above table, "
                  f"success={success}, reward={env.reward():.3f}")
            print(f"           {pose_report(env, 1)}")
            if measure_pose and handover_pose is not None:
                print(f"           at handover (both holding): "
                      f"flat={handover_pose['flat']:.3f} "
                      f"aim={handover_pose['aim']:.3f} "
                      f"grasp={handover_pose['grasp']:.3f} "
                      f"ready={handover_ready}")
            strict_ok = True
            if handover_strict is not None:
                strict_ok = (handover_strict[0] <= 0.001
                             and handover_strict[1] <= np.deg2rad(5.0))
            ready_at_handover = handover_ready if handover_ready is not None else ready
            pose_bad = (not ready_at_handover) or (measure_pose and not strict_ok)
            if success and args.require_suture and pose_bad:
                # The hand-off happened, but the pose is not one a throw can
                # start from -- report it distinctly rather than as a success.
                result = "handover-ok-pose-not-suture-ready"
            else:
                result = "success" if success else "failed"
            break

        if stage_step >= MAX_PHASE_STEPS:
            result = f"stage-timeout@{STAGE_NAMES[stage]}"
            print(f"  step {step}: phase timeout at {STAGE_NAMES[stage]}")
            break

    if video:
        video.close()

    print(f"[ep {ep_idx}] result = {result}  (steps = {step})")
    return result


# --------------------------------------------------------------------------- #
# Optional video recording (offscreen RGB -> ffmpeg -> mp4)                   #
# --------------------------------------------------------------------------- #
class _VideoWriter:
    """Offscreen frame recorder.

    Pipes RGB frames into ffmpeg to make an MP4 when ffmpeg is available. If it
    is not (common on minimal installs), it falls back to writing every Nth frame
    as a PNG into a ``frames_.../`` directory, so there is still a visual record.
    """

    def __init__(self, args):
        import shutil
        import subprocess

        self.w = int(getattr(args, "video_width", 640) or 640)
        self.h = int(getattr(args, "video_height", 480) or 480)
        self.camera = getattr(args, "camera", "agentview")
        self.every = 2                 # save every Nth frame in PNG fallback
        self.i = 0
        self.proc = None
        self.dir = None
        self.path = f"{getattr(args, 'video_prefix', 'curved_needle')}_{args.config}_seed{args.seed}.mp4"
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{self.w}x{self.h}", "-r", "20", "-i", "-",
                 "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", self.path],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            import os
            self.dir = f"frames_{args.config}_seed{args.seed}"
            os.makedirs(self.dir, exist_ok=True)
            print(f"  ffmpeg not found -- saving PNG frames to {self.dir}/")

    def add(self, env):
        frame = env.sim.render(width=self.w, height=self.h, camera_name=self.camera)[::-1]
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        elif self.dir is not None and self.i % self.every == 0:
            try:
                from PIL import Image
                Image.fromarray(frame).save(f"{self.dir}/f{self.i:05d}.png")
            except Exception:
                pass
        self.i += 1

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
            print(f"  wrote {self.path}")
        elif self.dir is not None:
            print(f"  wrote {self.i // self.every} frames to {self.dir}/")


# --------------------------------------------------------------------------- #
# Entry point                                                                 #
# --------------------------------------------------------------------------- #
def default_controller_configs():
    """OSC_POSE controller block, also reusable by other scripts."""
    return {
        "type": "BASIC",
        "body_parts": {
            "right": {
                "type": "OSC_POSE",
                "input_max": 1,
                "input_min": -1,
                "output_max": [0.1, 0.1, 0.1, 0.5, 0.5, 0.5],
                "output_min": [-0.1, -0.1, -0.1, -0.5, -0.5, -0.5],
                "kp": 300,
                "damping_ratio": 1,
                "impedance_mode": "fixed",
                "uncouple_pos_ori": True,
                "input_type": "delta",
                "input_ref_frame": "base",
                "interpolation": None,
                "gripper": {"type": "GRIP"},
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=["parallel", "opposed"], default="parallel",
                        help="two-arm base layout (default: parallel)")
    parser.add_argument("--headless", action="store_true", help="run without a GUI window")
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--camera", default="agentview",
                        choices=["agentview", "needleview"],
                        help="view to render. 'needleview' is a close top-down shot "
                             "that shows the needle's arc clearly; 'agentview' is the "
                             "stock side view, where the flat needle looks edge-on")

    parser.add_argument("--video", action="store_true",
                        help="write an MP4 of the run (implies offscreen rendering)")
    parser.add_argument("--video-width", type=int, default=640,
                        help="recorded frame width (default 640)")
    parser.add_argument("--video-height", type=int, default=480,
                        help="recorded frame height (default 480)")
    parser.add_argument("--require-suture", action="store_true",
                        help="count a hand-off as success only if it also satisfies the "
                             "suture-scene pose constraint (flat arc plane, tip toward the "
                             "receiver, receiver pinching ~1/3 of the way up from the "
                             "thread end). Without this flag the pose is measured and "
                             "reported but does not gate success.")
    parser.add_argument("--smooth", action="store_true", default=True,
                        help="(default) non-crossed handover: giver holds the tail "
                             "side, receiver the tip side, each on its own side; "
                             "no arm-arm contact and no clipping.")
    parser.add_argument("--paper-grasp", action="store_true",
                        help="use the paper's crossing 1/3-from-tail receiver grasp "
                             "(still no clipping, but the arms may contact/slide).")
    parser.add_argument("--collide-hands", action="store_true", default=True,
                        help="(default) keep the wrist/palm collision shells so the "
                             "two hands cannot interpenetrate; only the coarse "
                             "finger-body shells stay off so the pads can pinch.")
    parser.add_argument("--allow-hand-clip", action="store_true",
                        help="opt out of the no-clip default: disable wrist/palm "
                             "collisions so the receiver can reach the 1/3 grasp "
                             "site; the two hands may then visually overlap.")
    parser.add_argument("--refine", action="store_true",
                        help="measure the paper-level (Chiu et al.) needle-in-EE pose "
                             "at handover: position <= 1 mm and rotation <= 5 deg. "
                             "This is measurement-only; with --require-suture it also "
                             "gates success.")
    args = parser.parse_args()

    global SMOOTH_NO_CROSS
    SMOOTH_NO_CROSS = bool(args.smooth and not args.paper_grasp
                          and not args.allow_hand_clip)
    env = TwoArmCurvedNeedleHandover(
        robots=["Panda", "Panda"],
        env_configuration=args.config,
        has_renderer=not args.headless and not args.video,
        has_offscreen_renderer=args.headless or args.video,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=True,
        control_freq=20,
        horizon=3000,
        ignore_done=True,
        hard_reset=True,
        controller_configs=default_controller_configs(),
        render_camera=args.camera,
        seed=args.seed,
        collide_hands=not args.allow_hand_clip,
        opposed_base_y=0.50 if SMOOTH_NO_CROSS else 0.45,
    )
    # A thin needle only needs to clear the holder by a few cm to count as lifted.
    env.height_threshold = 0.05

    lo, hi = env.action_spec
    if lo.shape[0] != ACTION_DIM:
        raise SystemExit(
            f"Unexpected action dim {lo.shape[0]} (expected {ACTION_DIM}); "
            "pass an explicit OSC_POSE controller_configs."
        )

    results = [run_episode(env, args, ep) for ep in range(args.episodes)]
    env.close()

    n_ok = sum(r == "success" for r in results)
    print(f"done. {n_ok}/{len(results)} episodes succeeded: {results}")

if __name__ == "__main__":
    main()
