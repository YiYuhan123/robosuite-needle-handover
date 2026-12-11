"""Deploy the DDPG+BC approach/alignment policy inside the physical demo.

The policy is trained in ``rl_repro/forcep_align_env.py``.  Two state modes
are supported, matching the training env:

* 6-D explicit goal error (``err6``, default) -- the robust physical servo
  state,
* 21-D ego-centric state (``ego21``, the paper's) -- needle in giver EE,
  receiver in giver EE, needle in receiver EE, each as position + canonical
  xyzw quaternion (ablation B6).

The receiver's jaw close, the giver's release and the final lift remain
scripted in ``demo_curved_needle_handover_real.py``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as Rot

# The policy is a 6->512x3->6 MLP: one thread is faster than 40 (no sync).
torch.set_num_threads(1)


class _Actor(nn.Module):
    """Same 3x512 tanh MLP as ``rl_repro/ddpg_bc.py``."""

    def __init__(self, in_dim=6, out_dim=6, hidden=512, layers=3):
        super().__init__()
        mods = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU(inplace=True)]
            d = hidden
        mods.append(nn.Linear(d, out_dim))
        mods.append(nn.Tanh())
        self.net = nn.Sequential(*mods)

    def forward(self, s):
        return self.net(s)


def _T(p, R):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def _T_inv(T):
    R = T[:3, :3]
    p = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def _q_from_T(T):
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    return -q if q[3] < 0.0 else q


def needle_frame_world(env):
    """Needle frame used by training: origin at arc centre, x = arc normal."""
    nid = env.sim.model.body_name2id(env.needle.root_body)
    p_b = np.array(env.sim.data.body_xpos[nid], dtype=float)
    R_b = np.array(env.sim.data.body_xmat[nid], dtype=float).reshape(3, 3)
    R_n = np.column_stack([R_b[:, 2], R_b[:, 0], R_b[:, 1]])
    c_b = np.array([0.0, -env.needle.arc_radius * np.cos(env.needle.theta_max), 0.0])
    p_n = p_b + R_b @ c_b
    return _T(p_n, R_n)


class ForcepAlignPolicy:
    """6-D error (or 21-D ego-centric) state -> 6-D action -> world target."""

    def __init__(self, ckpt_path, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        actor_state = ckpt["actor"]
        # Infer the state dimension from the first layer: 6 = the explicit
        # goal error used by the physical deployment, 21 = the paper's
        # ego-centric state (ablation B6).
        first = next(iter(actor_state.values()))
        state_dim = int(first.shape[1])
        if state_dim not in (6, 21):
            raise ValueError(f"unsupported state dim {state_dim} "
                             f"(expected 6 or 21)")
        self.state_dim = state_dim
        self.actor = _Actor(state_dim, 6, 512).to(self.device)
        self.actor.load_state_dict(actor_state)
        self.actor.eval()
        self.action_p = 0.030
        self.action_r = np.deg2rad(10.0)
        self.prev_a = np.zeros(6)
        self.prev_target = None
        self.prev_R = None
        self.last_pos = None
        self.last_R = None

    def setup(self, goal_p_world, goal_R_world, env):
        """Freeze the scripted grasp pose in the needle frame."""
        self.T_n_w_setup = needle_frame_world(env)
        self.T_er_w_goal = _T(goal_p_world, goal_R_world)
        # Receiver pose in the needle frame (the training goal T_n_er).
        self.T_n_er_goal = _T_inv(self.T_n_w_setup) @ self.T_er_w_goal
        self.k = 0
        self.prev_a[:] = 0.0
        self.prev_target = None
        self.prev_R = None
        self.last_pos = None
        self.last_R = None

    def goal_world(self, env):
        T_n_w = needle_frame_world(env)
        T = T_n_w @ self.T_n_er_goal
        return T[:3, 3], T[:3, :3]

    def act(self, env, giver_pos, giver_R, recv_pos, recv_R):
        """Return (target_pos_world, target_R_world) for the receiver arm."""
        T_n_w = needle_frame_world(env)
        T_eg_w = _T(giver_pos, giver_R)
        T_er_w = _T(recv_pos, recv_R)

        T_eg_n = _T_inv(T_eg_w) @ T_n_w          # needle in giver
        T_n_eg = _T_inv(T_eg_n)                  # giver in needle
        T_eg_er = _T_inv(T_eg_w) @ T_er_w        # receiver in giver
        T_er_n = _T_inv(T_er_w) @ T_n_w          # needle in receiver

        T_er_w_goal = T_n_w @ self.T_n_er_goal
        T_eg_er_goal = _T_inv(T_eg_w) @ T_er_w_goal

        # Goal error in the giver frame: the err6 state, and the diagnostics
        # used below regardless of state mode.
        ep = T_eg_er_goal[:3, 3] - T_eg_er[:3, 3]
        r_err = T_eg_er_goal[:3, :3] @ T_eg_er[:3, :3].T
        eq = Rot.from_matrix(r_err).as_rotvec()

        if self.state_dim == 21:
            # Paper's 21-D ego-centric state, same layout as the training
            # env's ego21 mode (forcep_align_env.py): needle in giver EE,
            # receiver in giver EE, needle in receiver EE, each as position
            # + canonical xyzw quaternion.  All three transforms are already
            # computed above.
            state = np.concatenate([
                T_eg_n[:3, 3], _q_from_T(T_eg_n),
                T_eg_er[:3, 3], _q_from_T(T_eg_er),
                T_er_n[:3, 3], _q_from_T(T_er_n),
            ]).astype(np.float32)
        else:
            state = np.concatenate([ep, eq]).astype(np.float32)
        with torch.no_grad():
            a = self.actor(torch.as_tensor(
                state, dtype=torch.float32, device=self.device)).cpu().numpy()
        a = np.clip(a, -1.0, 1.0)
        # Low-pass the policy output: the 512x3 MLP can flip its correction
        # near the goal, and the 30 mm lookahead turns that into a visible jerk.
        a = 0.6 * a + 0.4 * self.prev_a
        self.prev_a = a

        # The paper's action updates position and orientation independently:
        # p <- p + dp, R <- exp(dr) R.  Do NOT multiply the full transform --
        # that would also rotate the existing position about the giver origin.
        err = float(np.linalg.norm(ep))
        rot_err = float(np.linalg.norm(eq))
        p_des = T_eg_er[:3, 3] + a[:3] * self.action_p
        R_des = Rot.from_rotvec(
            a[3:] * self.action_r).as_matrix() @ T_eg_er[:3, :3]

        # Cap the commanded target step.  Recomputed from the measured pose,
        # so a policy flip cannot command a lunge; 4 mm matches the arm's
        # comfortable per-step tracking distance.
        if self.prev_target is not None:
            dp_t = p_des - self.prev_target
            dn = float(np.linalg.norm(dp_t))
            if dn > 0.004:
                p_des = self.prev_target + dp_t * (0.004 / dn)
            dR = R_des @ self.prev_R.T
            rv = Rot.from_matrix(dR).as_rotvec()
            an = float(np.linalg.norm(rv))
            if an > np.deg2rad(4.0):
                rv = rv * (np.deg2rad(4.0) / an)
                R_des = Rot.from_rotvec(rv).as_matrix() @ self.prev_R
        self.prev_target = p_des
        self.prev_R = R_des
        self.last_pos = p_des
        self.last_R = R_des

        T_eg_er_des = _T(p_des, R_des)
        T_er_w_des = T_eg_w @ T_eg_er_des
        if getattr(env, "_rl_debug", False) and self.k < 4:
            print(f"[rl] k={self.k} ep={np.round(ep*1000,2)} mm "
                  f"eq={np.round(np.rad2deg(eq),2)} deg")
            print(f"     recv={np.round(T_er_w[:3,3],4)} "
                  f"goal={np.round(T_er_w_goal[:3,3],4)} "
                  f"target={np.round(T_er_w_des[:3,3],4)} a={np.round(a,3)}")
        self.k += 1
        return T_er_w_des[:3, 3], T_er_w_des[:3, :3]
