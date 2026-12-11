"""How close to the tail (thread) end can the top-down giver actually hold?"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

import demo_curved_needle_handover as base
import demo_curved_needle_handover_real as real
from two_arm_curved_needle import TwoArmCurvedNeedleHandover

env = TwoArmCurvedNeedleHandover(
    robots=["Panda", "Panda"], env_configuration="opposed",
    needle_radius=real.NEEDLE_RADIUS, needle_chord=real.NEEDLE_CHORD,
    curvature=real.CURVATURE, tip_taper_length=real.TIP_TAPER_LENGTH,
    tip_radius_factor=real.TIP_RADIUS_FACTOR, n_segments=24,
    post_span=real.POST_SPAN, post_half_x=real.POST_HALF_X,
    post_half_y=real.POST_HALF_Y, post_half_h=real.POST_HALF_H,
    pad_half_width_factor=real.PAD_HALF_WIDTH_FACTOR,
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
    use_object_obs=True, reward_shaping=True, control_freq=20, horizon=3000,
    ignore_done=True, hard_reset=True,
    controller_configs=base.default_controller_configs(), seed=0,
    collide_hands=True, opposed_base_y=0.50,
)
env.reset()


def trial(inset_frac):
    env.reset()
    for _ in range(80):
        env.step(np.zeros(base.ACTION_DIM))
    # tail end = -tip_sign
    p = np.array(env.pinch_point_world(-env._tip_sign, inset=inset_frac * real.NEEDLE_CHORD))
    target = p + np.array([0.0, 0.0, base.PAD_Z_OFFSET])
    for _ in range(200):
        t = np.array([target[0], target[1], target[2] + 0.08])
        env.step(base.make_action(base.arm_action(env, 0, t, base.GRASP_OPEN),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
        if base.arrived(env, 0, t):
            break
    for _ in range(300):
        env.step(base.make_action(base.arm_action(env, 0, target, base.GRASP_OPEN),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
        if base.descend_done(env, 0, target, z_tol=0.002):
            break
    for _ in range(40):
        env.step(base.make_action(base.arm_action(env, 0, target, base.GRASP_CLOSE),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
    hold0 = env._arm_is_holding(0)
    z0 = env._needle_pos[2]
    lift = np.array([target[0], target[1], target[2] + 0.15])
    for _ in range(200):
        env.step(base.make_action(base.arm_action(env, 0, lift, base.GRASP_CLOSE),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
    hold1 = env._arm_is_holding(0)
    dz = env._needle_pos[2] - z0
    print(f"tail inset {inset_frac:.2f} ({inset_frac*real.NEEDLE_CHORD*1000:.2f} mm): "
          f"hold@close={hold0} hold@lift={hold1} dz={dz*1000:.1f} mm")


for f in (0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
    trial(f)
env.close()
