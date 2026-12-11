"""Sweep receiver wrist roll about the approach axis for reachability.

Arm1 alone is sent to the handover grasp pose with different gripper rolls
about its -y approach axis. We record final position/orientation error and how
close each joint is to its limit; a roll whose pose is reachable (small error,
joints away from limits) is a candidate for the real-size handover.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

import demo_curved_needle_handover as base
import demo_curved_needle_handover_real as real
from two_arm_curved_needle import TwoArmCurvedNeedleHandover

TARGET = np.array([0.0, 0.042, 0.916])


def frame(roll_deg):
    t = np.deg2rad(roll_deg)
    ex = np.cos(t) * np.array([0.0, 0.0, 1.0]) - np.sin(t) * np.array([1.0, 0.0, 0.0])
    ey = -np.sin(t) * np.array([0.0, 0.0, 1.0]) - np.cos(t) * np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, -1.0, 0.0])
    return np.column_stack([ex, ey, ez])


env = TwoArmCurvedNeedleHandover(
    robots=["Panda", "Panda"], env_configuration="opposed",
    needle_radius=real.NEEDLE_RADIUS, needle_chord=real.NEEDLE_CHORD,
    curvature=real.CURVATURE, tip_taper_length=real.TIP_TAPER_LENGTH,
    tip_radius_factor=real.TIP_RADIUS_FACTOR, n_segments=24,
    post_span=real.POST_SPAN, post_half_x=real.POST_HALF_X,
    post_half_y=real.POST_HALF_Y, post_half_h=real.POST_HALF_H,
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
    use_object_obs=True, reward_shaping=True, control_freq=20, horizon=3000,
    ignore_done=True, hard_reset=True,
    controller_configs=base.default_controller_configs(), seed=0,
    collide_hands=True, opposed_base_y=0.50,
)
env.reset()

print(f"{'roll':>6} {'pos_err_mm':>10} {'rot_deg':>8}  joint margins (rad, min over 1..7)")
for roll in (0, 30, 45, 60, 90, 120, 135, 150, 180, -30, -45, -60, -90):
    env.reset()
    for _ in range(60):
        env.step(np.zeros(base.ACTION_DIM))
    R = frame(roll)
    for _ in range(400):
        a0 = base.arm_action(env, 0, None, base.GRASP_OPEN)
        a1 = real.arm_action_pose(env, 1, TARGET, base.GRASP_OPEN, R_goal=R)
        env.step(base.make_action(a0, a1))
    e = base.eef_of(env, 1)
    pe = float(np.linalg.norm(TARGET - e)) * 1000
    re = np.rad2deg(real._rot_err(env, 1, R))
    margins = []
    for j in range(1, 8):
        jid = env.sim.model.joint_name2id(f"robot1_joint{j}")
        q = float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]])
        lo, hi = env.sim.model.jnt_range[jid]
        margins.append(min(q - lo, hi - q))
    print(f"{roll:>6} {pe:>10.1f} {re:>8.1f}  "
          f"{np.round(margins,3)}  min={min(margins):.3f}")
env.close()
