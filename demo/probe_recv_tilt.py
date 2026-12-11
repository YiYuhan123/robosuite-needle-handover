"""Sweep receiver approach tilt and handover height for reachability.

Approach direction eef_z = (0, -sin(a), -cos(a)): a=0 is top-down, a=90 is
horizontal from the receiver's +y side. Jaws close along world x (perpendicular
to the needle chord). We record the final position error and joint margins.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

import demo_curved_needle_handover as base
import demo_curved_needle_handover_real as real
from two_arm_curved_needle import TwoArmCurvedNeedleHandover


def frame(alpha_deg):
    a = np.deg2rad(alpha_deg)
    ex = np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, -np.sin(a), -np.cos(a)])
    ey = np.cross(ez, ex)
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

print(f"{'tilt':>5} {'z':>6} {'y':>6} {'pos_mm':>8} {'rot':>6} {'j5':>7} {'j4':>7} {'j7':>7}")
for alpha in (30, 35, 40, 45, 50):
    for z in (1.04, 1.08, 1.12, 1.16):
        target = np.array([0.0, 0.042, z])
        env.reset()
        for _ in range(40):
            env.step(np.zeros(base.ACTION_DIM))
        R = frame(alpha)
        for _ in range(260):
            env.step(base.make_action(
                base.arm_action(env, 0, None, base.GRASP_OPEN),
                real.arm_action_pose(env, 1, target, base.GRASP_OPEN, R_goal=R)))
        e = base.eef_of(env, 1)
        pe = float(np.linalg.norm(target - e)) * 1000
        re = np.rad2deg(real._rot_err(env, 1, R))
        qs = {}
        for j in range(1, 8):
            jid = env.sim.model.joint_name2id(f"robot1_joint{j}")
            qs[j] = float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]])
        print(f"{alpha:>5} {z:>6.3f} {target[1]:>6.3f} {pe:>8.1f} {re:>6.1f} "
              f"{qs[5]:>7.3f} {qs[4]:>7.3f} {qs[7]:>7.3f}")
env.close()
