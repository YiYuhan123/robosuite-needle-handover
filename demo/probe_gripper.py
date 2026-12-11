import os, sys, time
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
    post_span=0.004, post_half_x=0.0015, post_half_y=0.0020, post_half_h=0.0020,
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
    use_object_obs=True, reward_shaping=True, control_freq=20, horizon=3000,
    ignore_done=True, hard_reset=True,
    controller_configs=base.default_controller_configs(), seed=0,
    collide_hands=True, opposed_base_y=0.50,
)
env.reset()

def state(tag):
    jq = {}
    for arm in (0, 1):
        for j in (1, 2):
            nm = f"gripper{arm}_right_finger_joint{j}"
            jid = env.sim.model.joint_name2id(nm)
            jq[nm.split("_")[-1] + f"a{arm}"] = round(float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]]), 5)
    g0 = env.sim.model.geom_name2id("gripper0_right_finger1_pad_collision")
    g1 = env.sim.model.geom_name2id("gripper0_right_finger2_pad_collision")
    sep = float(np.linalg.norm(env.sim.data.geom_xpos[g0] - env.sim.data.geom_xpos[g1]))
    ca = env.robots[0].gripper["right"].current_action
    # actuator ctrl for gripper0
    ctrls = []
    for nm in ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2"):
        try:
            ctrls.append(round(float(env.sim.data.ctrl[env.sim.model.actuator_name2id(nm)]), 5))
        except Exception:
            ctrls.append(None)
    print(f"{tag}: joints={jq} padsep={sep*1000:.2f}mm current_action={np.round(ca,3)} ctrl={ctrls}")

state("reset")
for k in range(60):
    env.step(np.zeros(base.ACTION_DIM))
state("idle60")

for grip_cmd in (-1.0, 1.0, -1.0):
    for k in range(60):
        a = base.make_action(base.arm_action(env, 0, None, grip_cmd),
                             base.arm_action(env, 1, None, grip_cmd))
        env.step(a)
    state(f"grip{grip_cmd:+.0f}_60")
env.close()
