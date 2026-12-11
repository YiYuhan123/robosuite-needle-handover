import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)
from two_arm_curved_needle import TwoArmCurvedNeedleHandover
import demo_curved_needle_handover as base

env = TwoArmCurvedNeedleHandover(
    robots=["Panda", "Panda"], env_configuration="opposed",
    needle_radius=0.0003, needle_chord=0.024, curvature=0.375,
    tip_taper_length=0.003, tip_radius_factor=0.30, n_segments=24,
    post_span=0.004, post_half_x=0.0015, post_half_y=0.0020, post_half_h=0.010,
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
    use_object_obs=True, reward_shaping=True, control_freq=20, horizon=3000,
    ignore_done=True, hard_reset=True,
    controller_configs=base.default_controller_configs(), seed=0,
    collide_hands=True, opposed_base_y=0.50,
)
env.reset()
for _ in range(80):
    env.step(np.zeros(base.ACTION_DIM))

# command full close
for _ in range(60):
    env.step(base.make_action(base.arm_action(env, 0, None, base.GRASP_CLOSE),
                              base.arm_action(env, 1, None, base.GRASP_CLOSE)))

names = ["gripper0_right_finger1_pad_collision", "gripper0_right_finger2_pad_collision"]
info = []
for nm in names:
    gid = env.sim.model.geom_name2id(nm)
    p = env.sim.data.geom_xpos[gid].copy()
    R = env.sim.data.geom_xmat[gid].reshape(3, 3).copy()
    s = env.sim.model.geom_size[gid].copy()
    info.append((nm, p, R, s))
    print(nm)
    print("  pos", np.round(p, 6), "size", s)
    print("  axes(eef-world):", np.round(R, 3).tolist())

p1, R1, s1 = info[0][1], info[0][2], info[0][3]
p2, R2, s2 = info[1][1], info[1][2], info[1][3]
d = p1 - p2
d /= np.linalg.norm(d)

def support(R, s, axis):
    return float(np.sum(np.abs(R.T @ axis) * s))

# face positions along d: pad1's face toward pad2 is p1 - support1*d
gap = (np.dot(p1, d) - support(R1, s1, d)) - (np.dot(p2, d) + support(R2, s2, d))
print("center separation", np.linalg.norm(p1 - p2) * 1000, "mm")
print("closing axis", np.round(d, 3))
print("support1", support(R1, s1, d) * 1000, "support2", support(R2, s2, d) * 1000)
print("FACING FACE GAP =", gap * 1000, "mm   (needle dia 0.6 mm)")

# eef frame
site = env.robots[0].eef_site_id["right"]
Re = env.sim.data.site_xmat[site].reshape(3, 3)
print("eef_R:\n", np.round(Re, 3))
print("d in eef frame:", np.round(Re.T @ d, 3))
# which local pad axes map where
print("pad1 local axes in world:\n", np.round(R1, 3))
print("pad2 local axes in world:\n", np.round(R2, 3))
env.close()
