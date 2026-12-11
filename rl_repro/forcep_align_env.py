"""Kinematic approach/alignment task for the ForceP2 needle handover.

The RL policy only replaces the receiver's final approach + alignment in the
physical robosuite demo.  Grasping (jaw close), the giver's release and the
final lift stay scripted.

The MDP follows Chiu et al., ICRA 2021 (the paper reproduced in
``rl_repro/``): a 21-D ego-centric state, a 6-D relative end-effector action,
and a sparse success test.  The geometry is changed to the actual scene:

* needle: 24 mm chord, 3/8 circle -> arc radius 12.99 mm, 135 deg span,
  0.30 mm wire,
* receiver: ForceP2 forceps with two 10 x 0.27 x 12 mm jaw pads, 18.5 mm
  opening; only the pads are colliders (the real tool shell is visual-only),
* goal: the scripted surgeon grasp at 40% of the chord from the tail, with
  the scripted 45 deg side approach (``recv_frame`` in the demo).

The giver pose and the needle-in-receiver goal are taken from a scripted
physical run (seed 0); the giver/needle relative pose is randomised a little
so the policy does not overfit one handover pose.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# --------------------------------------------------------------------------- #
# Geometry                                                                     #
# --------------------------------------------------------------------------- #
NEEDLE_CHORD = 0.024
NEEDLE_THETA_MAX = np.deg2rad(67.5)              # 3/8 circle
NEEDLE_R = (NEEDLE_CHORD / 2.0) / np.sin(NEEDLE_THETA_MAX)  # 12.988 mm
WIRE_RADIUS = 0.00015                            # 0.30 mm wire

# ForceP2 jaw pads in the receiver eef frame: x = jaw closing, z = approach,
# y = across the jaws.  Open pad centres are +/-9.25 mm; the closed cold gap
# is 0.15 mm, but the approach runs with the jaws open.
PAD_X = 0.00925
PAD_HALF_X = 0.000135
PAD_HALF_Y = 0.0060
PAD_HALF_Z = 0.0050
PAD_CENTER_Z = -0.00241

# Goal from the physical scripted run (needle frame): receiver eef pose that
# puts the pads on the 40%-from-tail pinch point with recv_frame orientation.
GOAL_P = np.array([0.00042849, 0.00094897, 0.01130801])
GOAL_Q = np.array([0.43111988, 0.77548079, -0.02389627, -0.46064537])  # xyzw

# Giver eef pose in the needle frame at the same physical handover.
GIVER_P = np.array([-0.00202326, 0.01038691, 0.00910385])
GIVER_Q = np.array([0.70730616, -0.22202145, -0.59056327, 0.31884087])

# Task constants (paper: 2 mm / 10 deg per step, T = 100; ours starts farther
# back so the policy has to cover the scripted 18 cm approach corridor).
POS_TOL = 0.001
ROT_TOL = np.deg2rad(5.0)
MAX_STEPS = 120
ACTION_P_SCALE = 0.002
ACTION_R_SCALE = np.deg2rad(10.0)
SUBSTEPS = 4
BETA = -0.004
COLLISION_REWARD = -0.5
SUCCESS_REWARD = 1.0
STATE_DIM = 6    # err6 default input (explicit goal error, robust physical
                 # servo state); ego21 uses 21 (see ForcepAlignEnv.state_dim)
ACTION_DIM = 6

# Randomisation ranges.
START_BACK = (0.08, 0.12)      # metres behind the goal along the approach axis
START_LATERAL = 0.012          # metres in the approach plane
START_ROT = np.deg2rad(8.0)
GIVER_POS_NOISE = 0.005
GIVER_ROT_NOISE = np.deg2rad(5.0)


# --------------------------------------------------------------------------- #
# SE(3) helpers                                                                #
# --------------------------------------------------------------------------- #
def canonical_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return -q if q[3] < 0.0 else q


def pose_inv(p: np.ndarray, q: np.ndarray):
    r = Rot.from_quat(q)
    return -r.inv().apply(p), r.inv().as_quat()


def compose(p1, q1, p2, q2):
    r1 = Rot.from_quat(q1)
    return p1 + r1.apply(p2), (r1 * Rot.from_quat(q2)).as_quat()


def needle_points(n: int = 121) -> np.ndarray:
    """Needle arc in the needle frame: lies in y-z, x=0 (paper convention)."""
    a = np.linspace(np.pi / 2.0 - NEEDLE_THETA_MAX,
                    np.pi / 2.0 + NEEDLE_THETA_MAX, n)
    return np.stack([np.zeros_like(a),
                     NEEDLE_R * np.cos(a),
                     NEEDLE_R * np.sin(a)], axis=1)


class ForcepAlignEnv:
    """Local approach/alignment MDP for the ForceP2 receiver.

    Ablation knobs (swept by ``run_ablations.sh``):

    * ``state_mode``: "err6" (default) is the 6-D explicit goal error used for
      physical deployment; "ego21" is the paper's 21-D ego-centric state
      (needle/giver, receiver/giver, needle/receiver, each as pos + canonical
      xyzw quaternion, same layout as ``needle_env.py``).  The paper's 21-D
      state is kinematically 100% but diverges on the physical robot -- the
      A1 ablation quantifies exactly that gap.
    * ``reward_mode``: "dense" (default) adds position/orientation error
      shaping to the per-step reward; "sparse" keeps the same terminal
      magnitudes (collision -0.5, success +1, beta -0.004) and only drops the
      shaping terms, so the comparison isolates the shaping effect itself.
    """

    def __init__(self, seed: int | None = None, state_mode: str = "err6",
                 reward_mode: str = "dense"):
        if state_mode not in ("err6", "ego21"):
            raise ValueError(f"unknown state_mode {state_mode!r}")
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        self.state_mode = state_mode
        self.reward_mode = reward_mode
        self.rng = np.random.default_rng(seed)
        self.pts = needle_points()
        self.p_n_eg_base = GIVER_P.copy()
        self.q_n_eg_base = GIVER_Q.copy()
        self.p_n_er_goal = GOAL_P.copy()
        self.q_n_er_goal = GOAL_Q.copy()
        self.p_er_n_goal, self.q_er_n_goal = pose_inv(
            self.p_n_er_goal, self.q_n_er_goal)
        self.reset()

    # -- reset -------------------------------------------------------------- #
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # Randomise how the giver holds the needle, but keep the same
        # needle-relative goal (the paper's fixed surgeon grasp).
        q_noise = Rot.from_rotvec(
            self.rng.normal(size=3) / np.sqrt(3.0)
            * self.rng.uniform(0.0, GIVER_ROT_NOISE))
        self.q_n_eg = (q_noise * Rot.from_quat(self.q_n_eg_base)).as_quat()
        self.p_n_eg = self.p_n_eg_base + self.rng.uniform(
            -GIVER_POS_NOISE, GIVER_POS_NOISE, 3)

        # Receiver starts behind the goal along the goal's +z approach axis,
        # with a little lateral and orientation scatter (the scripted pregrasp
        # is 18 cm back; the RL corridor is 12-20 cm).
        back = self.rng.uniform(*START_BACK)
        lat = self.rng.uniform(-START_LATERAL, START_LATERAL, 2)
        p = self.p_n_er_goal - back * Rot.from_quat(self.q_n_er_goal).as_matrix()[:, 2]
        p = p + Rot.from_quat(self.q_n_er_goal).as_matrix()[:, :2] @ lat
        q = (Rot.from_rotvec(
            self.rng.normal(size=3) / np.sqrt(3.0)
            * self.rng.uniform(0.0, START_ROT))
             * Rot.from_quat(self.q_n_er_goal)).as_quat()
        self.p_n_er, self.q_n_er = p, q

        self.p_eg_n, self.q_eg_n = pose_inv(self.p_n_eg, self.q_n_eg)
        self.p_eg_er, self.q_eg_er = compose(
            self.p_eg_n, self.q_eg_n, self.p_n_er, self.q_n_er)
        self.p_eg_er_goal, self.q_eg_er_goal = compose(
            self.p_eg_n, self.q_eg_n,
            self.p_n_er_goal, self.q_n_er_goal)
        self._update_needle_in_er()
        self.t = 0
        self.done = False
        self.prev_dp = np.zeros(3)
        return self.state()

    def _update_needle_in_er(self):
        # T^n_er = T^n_eg T^eg_er  (giver-in-needle * receiver-in-giver)
        self.p_n_er, self.q_n_er = compose(
            self.p_n_eg, self.q_n_eg, self.p_eg_er, self.q_eg_er)
        self.p_er_n, self.q_er_n = pose_inv(self.p_n_er, self.q_n_er)

    # -- state -------------------------------------------------------------- #
    def state(self) -> np.ndarray:
        if self.state_mode == "ego21":
            # Paper's 21-D ego-centric state: needle in giver EE, receiver in
            # giver EE, needle in receiver EE, each as position + canonical
            # xyzw quaternion (see needle_env.py).
            return np.concatenate([
                self.p_eg_n, canonical_quat(self.q_eg_n),
                self.p_eg_er, canonical_quat(self.q_eg_er),
                self.p_er_n, canonical_quat(self.q_er_n),
            ]).astype(np.float32)
        ep = self.p_eg_er_goal - self.p_eg_er
        eq = (Rot.from_quat(self.q_eg_er_goal)
              * Rot.from_quat(self.q_eg_er).inv()).as_rotvec()
        return np.concatenate([ep, eq]).astype(np.float32)

    @property
    def state_dim(self) -> int:
        """Policy input dimension for the selected state mode."""
        return 21 if self.state_mode == "ego21" else 6

    # -- collision ---------------------------------------------------------- #
    def _collides(self) -> bool:
        """No hard collision model inside the final grasp envelope.

        At the goal the needle is *supposed* to sit between the pads (the
        closed pads touch it -- that is the grasp), so a box-vs-wire test would
        flag every successful goal.  In the physical scene the forceps shell
        and shaft are visual-only and only the two pads collide; the scripted
        close handles that contact.  The RL layer therefore treats this as a
        free-space alignment problem and leaves contact to MuJoCo.
        """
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
            self.q_eg_er = (Rot.from_rotvec(f * dr)
                            * Rot.from_quat(q0)).as_quat()
            self._update_needle_in_er()
            if self._collides():
                collided = True
                break
        if not collided:
            self.p_eg_er = p0 + dp
            self.q_eg_er = (Rot.from_rotvec(dr)
                            * Rot.from_quat(q0)).as_quat()
            self._update_needle_in_er()

        self.t += 1
        success = (not collided) and self.is_success()
        pos_err = self.pos_error()
        rot_err = self.rot_error()
        if collided:
            reward, done = COLLISION_REWARD, True
        elif success:
            reward, done = SUCCESS_REWARD, True
        elif self.reward_mode == "sparse":
            reward, done = BETA, self.t >= MAX_STEPS
        else:
            reward = (BETA
                      - 0.5 * min(pos_err / 0.01, 2.0)
                      - 0.2 * min(rot_err / 0.1, 2.0))
            done = self.t >= MAX_STEPS
        self.done = done
        return self.state(), reward, done, {
            "success": success,
            "collision": collided,
            "pos_err": pos_err,
            "rot_err": rot_err,
        }

    def pos_error(self) -> float:
        return float(np.linalg.norm(self.p_er_n - self.p_er_n_goal))

    def rot_error(self) -> float:
        q_err = Rot.from_quat(self.q_er_n) * Rot.from_quat(
            self.q_er_n_goal).inv()
        return float(np.linalg.norm(q_err.as_rotvec()))

    def is_success(self) -> bool:
        return self.pos_error() <= POS_TOL and self.rot_error() <= ROT_TOL

    # -- expert ------------------------------------------------------------- #
    def expert_path(self, rng, kp: float = 0.6, kr: float = 0.6,
                    max_steps: int = MAX_STEPS):
        """Proportional feedback path to the goal.

        The demo's scripted align stage advances straight along the approach
        axis and corrects the live target each step.  A proportional pose
        controller is the closest local equivalent and, unlike a fixed-step
        interpolation, produces non-tiny orientation actions for the small
        (2-10 deg) initial misalignments of the physical staging pose.

        Returns a list of (p, q) receiver poses in the needle frame.
        """
        p, q = self.p_n_er.copy(), self.q_n_er.copy()
        p_start, q_start = p.copy(), q.copy()
        path = []
        for _ in range(max_steps):
            dp = kp * (self.p_n_er_goal - p)
            dn = float(np.linalg.norm(dp))
            if dn > ACTION_P_SCALE:
                dp = dp * (ACTION_P_SCALE / dn)
            dq = Rot.from_quat(self.q_n_er_goal) * Rot.from_quat(q).inv()
            dr = kr * dq.as_rotvec()
            an = float(np.linalg.norm(dr))
            if an > ACTION_R_SCALE:
                dr = dr * (ACTION_R_SCALE / an)
            p = p + dp
            q = (Rot.from_rotvec(dr) * Rot.from_quat(q)).as_quat()
            path.append((p.copy(), q.copy()))
            self.p_eg_er, self.q_eg_er = compose(
                self.p_eg_n, self.q_eg_n, p, q)
            self._update_needle_in_er()
            if self.is_success():
                break
        self.p_eg_er, self.q_eg_er = compose(
            self.p_eg_n, self.q_eg_n, p_start, q_start)
        self._update_needle_in_er()
        return path

    def make_action(self, next_p, next_q) -> np.ndarray:
        """Normalised action moving the receiver to (next_p, next_q) in n."""
        p_t, q_t = compose(self.p_eg_n, self.q_eg_n, next_p, next_q)
        dp = p_t - self.p_eg_er
        dq = Rot.from_quat(q_t) * Rot.from_quat(self.q_eg_er).inv()
        return np.clip(np.concatenate([
            dp / ACTION_P_SCALE, dq.as_rotvec() / ACTION_R_SCALE,
        ]), -1.0, 1.0).astype(np.float32)
