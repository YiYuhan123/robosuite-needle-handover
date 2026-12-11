"""Kinematic reproduction of the RL needle-regrasping task.

Chiu, Richter, Funk, Orosco, Yip, "Bimanual Regrasping for Suture Needles
using Reinforcement Learning for Rapid Motion Planning", ICRA 2021.

What is reproduced
------------------
* the needle / grasping-point / end-effector frames of the paper (Fig. 2),
* the exact initialisation and goal samplings (Sec. IV),
* the ego-centric 21-D state and 6-DoF relative action (Sec. III-B),
* the sparse reward (-1 collision, +1 within 1 mm / 5 deg, beta otherwise),
* an analytic, kinematic collision model that keeps the "funnel" property of
  Fig. 4 (the collision-free space narrows sharply near the grasp).

What is simplified
------------------
* no V-REP scene, no dVRK dynamics / joint limits / arm meshes: this is the
  planning-level problem the paper actually solves, not the hardware layer,
* the gripper is a pair of pads + palm boxes instead of a CAD mesh,
* d_goal is fixed at the middle of [6.5, 8] mm so the target relative pose is
  identical for every episode (the paper samples it per episode),
* the 4-D quaternion action is represented by its 3-DoF rotation vector.
  This is the same number of degrees of freedom and is numerically stabler.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# --------------------------------------------------------------------------- #
# Needle geometry (paper Sec. IV: R = 5.4 mm)                                  #
# --------------------------------------------------------------------------- #
R_NEEDLE = 0.0054            # curvature radius of the semicircular needle [m]
WIRE_RADIUS = 0.00035        # wire radius [m] (not stated in the paper)
N_NEEDLE_POINTS = 61         # collision samples along the semicircle

ALPHA_GOAL = 4.0 * np.pi / 3.0          # paper: goal grasping angle
D_GOAL = 0.00725                         # midpoint of paper's [6.5, 8] mm
ALPHA_INIT = (11.0 * np.pi / 18.0, 13.0 * np.pi / 18.0)
D_INIT = (0.0065, 0.008)
THETA_INIT = (0.0, 2.0 * np.pi)
PHI_INIT = (0.0, 0.4 * np.pi)

# --------------------------------------------------------------------------- #
# Gripper geometry in its local frame: +z is the approach axis, the pads are    #
# separated along x, and the needle runs along y.  Sized so that a 5.4 mm      #
# radius wire fits between the pads over their width (the real funnel).        #
# --------------------------------------------------------------------------- #
GAP_HALF = 0.0018            # half jaw opening [m]
PAD_THICK = 0.0015           # pad thickness along x [m]
PAD_HALF_Y = 0.0022          # pad half width along the needle [m]
PAD_Z0, PAD_Z1 = -0.001, 0.010   # pad extent along the approach axis [m]
PALM_X, PALM_Y = 0.010, 0.006
PALM_Z0, PALM_Z1 = -0.012, -0.003
GRASP_EE_CLEARANCE = 0.007   # min distance between the two EE origins [m]

# --------------------------------------------------------------------------- #
# Task constants                                                               #
# --------------------------------------------------------------------------- #
POS_TOL = 0.001              # 1 mm
ROT_TOL = np.deg2rad(5.0)    # 5 degrees
BETA = -0.02                 # per-step reward before success
COLLISION_REWARD = -1.0
MAX_STEPS = 100              # paper's horizon T

ACTION_P_SCALE = 0.002       # 2 mm per control step
ACTION_R_SCALE = np.deg2rad(10.0)   # 10 deg per control step
SUBSTEPS = 5                 # collision checks inside one step
STATE_DIM = 21
ACTION_DIM = 6


# --------------------------------------------------------------------------- #
# Small SE(3) helpers (positions in metres, quaternions xyzw as scipy)         #
# --------------------------------------------------------------------------- #
def canonical_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return -q if q[3] < 0.0 else q


def pose_inv(p: np.ndarray, q: np.ndarray):
    r = Rot.from_quat(q)
    return -r.inv().apply(p), r.inv().as_quat()


def compose(p1, q1, p2, q2):
    """H1 * H2 for H = (p, q)."""
    r1 = Rot.from_quat(q1)
    return p1 + r1.apply(p2), (r1 * Rot.from_quat(q2)).as_quat()


def tangent(alpha: float) -> np.ndarray:
    return np.array([0.0, -np.sin(alpha), np.cos(alpha)])


def needle_arc_points(n: int = N_NEEDLE_POINTS) -> np.ndarray:
    a = np.linspace(0.5 * np.pi, 1.5 * np.pi, n)
    return np.stack([np.zeros_like(a), R_NEEDLE * np.cos(a), R_NEEDLE * np.sin(a)], axis=1)


def grasp_ee_pose(alpha: float, d: float, theta: float, phi: float):
    """Pose of an end-effector grasping the needle at angle ``alpha``.

    Implements the paper's needle frame (eq. 1), grasping-point frame (eq. 2)
    and H^n_e = H^n_g H^g_e (eq. 3).  The gripper's local +z points from the
    EE origin to the grasp point and its local +y is the needle tangent.
    """
    p_g = np.array([0.0, R_NEEDLE * np.cos(alpha), R_NEEDLE * np.sin(alpha)])
    p_e_in_g = np.array([
        d * np.cos(phi),
        d * np.sin(phi) * np.cos(theta),
        d * np.sin(phi) * np.sin(theta),
    ])
    z = -p_e_in_g / np.linalg.norm(p_e_in_g)
    t = tangent(alpha)
    y = t - np.dot(t, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    r_e = np.column_stack([x, y, z])
    return p_g + p_e_in_g, Rot.from_matrix(r_e).as_quat()


GOAL_P, GOAL_Q = grasp_ee_pose(ALPHA_GOAL, D_GOAL, 0.0, np.pi)
# needle pose expressed in the regrasping EE frame at the goal
GOAL_NEEDLE_IN_ER_P, GOAL_NEEDLE_IN_ER_Q = pose_inv(GOAL_P, GOAL_Q)


# --------------------------------------------------------------------------- #
# Environment                                                                  #
# --------------------------------------------------------------------------- #
class NeedleRegraspEnv:
    """Single-needle, two-effector regrasping as a kinematic MDP."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.needle_pts = needle_arc_points()
        self.reset()

    # -- reset / sampling -------------------------------------------------- #
    def _sample_initial_grasp(self):
        a = self.rng.uniform(*ALPHA_INIT)
        d = self.rng.uniform(*D_INIT)
        th = self.rng.uniform(*THETA_INIT)
        ph = self.rng.uniform(*PHI_INIT)
        return grasp_ee_pose(a, d, th, ph)

    def _sample_initial_regrasp(self):
        p = np.array([-0.013, 0.0, 0.0]) + self.rng.uniform(-0.001, 0.001, 3)
        z = -p / np.linalg.norm(p)
        t = tangent(ALPHA_GOAL)
        y = t - np.dot(t, z) * z
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        q = Rot.from_matrix(np.column_stack([x, y, z]))
        axis = self.rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        perturb = Rot.from_rotvec(axis * np.deg2rad(self.rng.uniform(-5.0, 5.0)))
        return p, (perturb * q).as_quat()

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for _ in range(2000):
            p_eg_n, q_eg_n = self._sample_initial_grasp()       # grasping EE in needle frame
            p_n_er, q_n_er = self._sample_initial_regrasp()     # regrasping EE in needle frame

            # needle pose in the grasping EE frame (constant during the episode)
            self.p_eg_n, self.q_eg_n = pose_inv(p_eg_n, q_eg_n)
            self.p_n_eg, self.q_n_eg = p_eg_n, q_eg_n

            # regrasping EE pose in the grasping EE frame
            self.p_eg_er, self.q_eg_er = compose(
                self.p_eg_n, self.q_eg_n, p_n_er, q_n_er)

            self.t = 0
            self.done = False
            self.prev_dp = np.zeros(3)
            self.p_n_er, self.q_n_er = p_n_er, q_n_er
            if not self._collides():
                break
        else:
            raise RuntimeError("failed to sample a collision-free start state")
        self.start_pose_in_needle = (p_n_er.copy(), q_n_er.copy())
        self._update_needle_in_er()
        return self.state()

    # -- kinematics --------------------------------------------------------- #
    def _update_needle_in_er(self):
        # H^eg_er = H^eg_n H^n_er  ->  H^n_er = (H^eg_n)^-1 H^eg_er
        self.p_n_er, self.q_n_er = compose(
            self.p_n_eg, self.q_n_eg, self.p_eg_er, self.q_eg_er)
        self.p_er_n, self.q_er_n = pose_inv(self.p_n_er, self.q_n_er)

    def state(self) -> np.ndarray:
        return np.concatenate([
            self.p_eg_n, canonical_quat(self.q_eg_n),
            self.p_eg_er, canonical_quat(self.q_eg_er),
            self.p_er_n, canonical_quat(self.q_er_n),
        ]).astype(np.float32)

    def goal_needle_in_er(self):
        return GOAL_NEEDLE_IN_ER_P.copy(), GOAL_NEEDLE_IN_ER_Q.copy()

    # -- collision ---------------------------------------------------------- #
    def _collides(self) -> bool:
        r = Rot.from_quat(self.q_n_er)
        local = (self.needle_pts - self.p_n_er) @ r.as_matrix()   # = R^T (x - p)
        x, y, z = local[:, 0], local[:, 1], local[:, 2]

        wr = WIRE_RADIUS
        # pads (expanded by the wire radius)
        left = (
            (x >= GAP_HALF - wr) & (x <= GAP_HALF + PAD_THICK + wr)
            & (np.abs(y) <= PAD_HALF_Y + wr)
            & (z >= PAD_Z0 - wr) & (z <= PAD_Z1 + wr)
        )
        right = (
            (x <= -GAP_HALF + wr) & (x >= -GAP_HALF - PAD_THICK - wr)
            & (np.abs(y) <= PAD_HALF_Y + wr)
            & (z >= PAD_Z0 - wr) & (z <= PAD_Z1 + wr)
        )
        palm = (
            (np.abs(x) <= PALM_X + wr) & (np.abs(y) <= PALM_Y + wr)
            & (z >= PALM_Z0 - wr) & (z <= PALM_Z1 + wr)
        )
        if np.any(left | right | palm):
            return True

        # the two gripper bodies must not overlap
        if np.linalg.norm(self.p_n_er - self.p_n_eg) < GRASP_EE_CLEARANCE:
            return True
        return False

    # -- MDP ---------------------------------------------------------------- #
    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        dp = action[:3] * ACTION_P_SCALE
        dr = action[3:] * ACTION_R_SCALE
        p0, q0 = self.p_eg_er.copy(), self.q_eg_er.copy()

        collided = False
        for i in range(1, SUBSTEPS + 1):
            f = i / SUBSTEPS
            self.p_eg_er = p0 + f * dp
            self.q_eg_er = (Rot.from_rotvec(f * dr) * Rot.from_quat(q0)).as_quat()
            self._update_needle_in_er()
            if self._collides():
                collided = True
                break
        if not collided:
            self.p_eg_er, self.q_eg_er = p0 + dp, (
                Rot.from_rotvec(dr) * Rot.from_quat(q0)).as_quat()
            self._update_needle_in_er()

        self.t += 1
        success = (not collided) and self.is_success()
        if collided:
            reward, done = COLLISION_REWARD, True
        elif success:
            reward, done = 1.0, True
        else:
            reward, done = BETA, self.t >= MAX_STEPS
        self.done = done
        return self.state(), reward, done, {
            "success": success,
            "collision": collided,
            "pos_err": self.pos_error(),
            "rot_err": self.rot_error(),
        }

    def pos_error(self) -> float:
        return float(np.linalg.norm(self.p_er_n - GOAL_NEEDLE_IN_ER_P))

    def rot_error(self) -> float:
        q_err = Rot.from_quat(self.q_er_n) * Rot.from_quat(GOAL_NEEDLE_IN_ER_Q).inv()
        return float(np.linalg.norm(q_err.as_rotvec()))

    def is_success(self) -> bool:
        return self.pos_error() <= POS_TOL and self.rot_error() <= ROT_TOL

    # -- evaluation helpers ------------------------------------------------- #
    def restore_start(self):
        """Put the regrasping EE back at this episode's initial pose."""
        p, q = self.start_pose_in_needle
        self.p_eg_er, self.q_eg_er = compose(self.p_eg_n, self.q_eg_n, p, q)
        self._update_needle_in_er()
        self.t = 0
        self.done = False
        return self.state()

    def expert_path(self, rng, max_iter: int = 2500):
        """Plan a collision-free EE path from the current pose to the goal.

        Returns a list of ``(p, q)`` poses in the needle frame, ordered from the
        current start to the goal, or ``None`` if planning failed.
        """
        from planner import plan_regrasp_path
        return plan_regrasp_path(
            start_p=self.p_n_er, start_q=self.q_n_er,
            goal_p=GOAL_P, goal_q=GOAL_Q,
            collision_fn=self._pose_collides,
            rng=rng, max_iter=max_iter,
        )

    def _pose_collides(self, p, q) -> bool:
        """Collision check for an arbitrary regrasping EE pose in the needle frame."""
        saved = (self.p_eg_er, self.q_eg_er)
        self.p_eg_er, self.q_eg_er = compose(self.p_eg_n, self.q_eg_n, p, q)
        self._update_needle_in_er()
        hit = self._collides()
        self.p_eg_er, self.q_eg_er = saved
        self._update_needle_in_er()
        return hit
