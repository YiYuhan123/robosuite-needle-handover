"""Probe: is a REAL-SIZE suture needle graspable by stock Panda pads?

Builds the curved-needle env at real dimensions (24 mm chord, 0.6 mm wire),
prints the compiled geometry, then drives arm0 down onto one end and closes.
No rendering, CPU only.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

from two_arm_curved_needle import TwoArmCurvedNeedleHandover  # noqa: E402
import demo_curved_needle_handover as base  # noqa: E402

RADIUS = 0.0003
CHORD = 0.024

env = TwoArmCurvedNeedleHandover(
    robots=["Panda", "Panda"],
    env_configuration="opposed",
    needle_radius=RADIUS,
    needle_chord=CHORD,
    curvature=0.375,
    tip_taper_length=0.003,
    tip_radius_factor=0.30,
    n_segments=24,
    post_span=0.004,
    post_half_x=0.0015,
    post_half_y=0.0020,
    post_half_h=0.010,
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    use_object_obs=True,
    reward_shaping=True,
    control_freq=20,
    horizon=3000,
    ignore_done=True,
    hard_reset=True,
    controller_configs=base.default_controller_configs(),
    seed=0,
    collide_hands=True,
    opposed_base_y=0.50,
)
env.height_threshold = 0.006

print("=== compiled geometry ===")
print(f"needle mass estimate: {env.needle_mass*1e3:.4f} g")
print(f"arc radius {env.needle.arc_radius*1000:.2f} mm, apex {env.needle.apex_offset*1000:.2f} mm")
print(f"posts top z {env._post_arc_underside_z:.5f}")
for g in env.model.root.iter("geom"):
    nm = g.get("name", "") or ""
    if "pad_collision" in nm:
        print("PAD", nm, "size", g.get("size"), "contype", g.get("contype"),
              "conaff", g.get("conaffinity"), "friction", g.get("friction"))

env.reset()
for _ in range(80):
    env.step(np.zeros(base.ACTION_DIM))

print("\n=== after settle ===")
print("needle pos", np.round(env._needle_pos, 5), "planarity", env.needle_planarity)
for arm in (0, 1):
    print(f"arm{arm} eef", np.round(base.eef_of(env, arm), 4))
# pad world positions and sizes
for g in ["gripper0_right_finger1_pad_collision", "gripper0_right_finger2_pad_collision",
          "gripper1_right_finger1_pad_collision", "gripper1_right_finger2_pad_collision"]:
    gid = env.sim.model.geom_name2id(g)
    print(g, "pos", np.round(env.sim.data.geom_xpos[gid], 5),
          "size", np.round(env.sim.model.geom_size[gid], 6))

# ---- try grasp with arm0 at a few insets ----
def grasp_trial(inset_frac, descend_extra=0.0):
    env.reset()
    for _ in range(80):
        env.step(np.zeros(base.ACTION_DIM))
    # giver point: tip end (-x local) inset fraction from the endpoint
    p = np.array(env.pinch_point_world(env._tip_sign, inset=inset_frac * CHORD))
    target = p + np.array([0.0, 0.0, base.PAD_Z_OFFSET + descend_extra])
    grip = base.GRASP_OPEN
    steps = 0
    # hover
    for _ in range(200):
        t = np.array([target[0], target[1], target[2] + 0.08])
        env.step(base.make_action(base.arm_action(env, 0, t, grip),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
        steps += 1
        if base.arrived(env, 0, t):
            break
    # descend
    for _ in range(300):
        env.step(base.make_action(base.arm_action(env, 0, target, grip),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
        steps += 1
        if base.descend_done(env, 0, target, z_tol=0.003):
            break
    # close
    for ci in range(40):
        env.step(base.make_action(base.arm_action(env, 0, target, base.GRASP_CLOSE),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
        if ci % 8 == 7:
            g0 = env.sim.model.geom_name2id("gripper0_right_finger1_pad_collision")
            g1 = env.sim.model.geom_name2id("gripper0_right_finger2_pad_collision")
            sep = float(np.linalg.norm(env.sim.data.geom_xpos[g0] - env.sim.data.geom_xpos[g1]))
            jid = env.sim.model.joint_name2id("gripper0_right_finger_joint1")
            q1 = float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]])
            ca = env.robots[0].gripper["right"].current_action
            print(f"      close step {ci+1}: padsep={sep*1000:.1f}mm q1={q1:.4f} "
                  f"ca={np.round(ca,2)} eefz={base.eef_of(env,0)[2]:.4f}")
    holding = env._arm_is_holding(0)
    eef_now = np.round(base.eef_of(env, 0), 5)
    padv = []
    for g in ("gripper0_right_finger1_pad_collision", "gripper0_right_finger2_pad_collision"):
        gid = env.sim.model.geom_name2id(g)
        padv.append(np.round(env.sim.data.geom_xpos[gid], 5))
    # contacts involving the needle and the pads
    nd_geoms = set(env.needle.contact_geoms)
    pairs = []
    for c in env.sim.data.contact[: env.sim.data.ncon]:
        n1 = env.sim.model.geom_id2name(c.geom1) or ""
        n2 = env.sim.model.geom_id2name(c.geom2) or ""
        if "needle" in n1 + n2 or "pad_collision" in n1 + n2:
            pairs.append((n1, n2, round(float(np.linalg.norm(c.pos - env._needle_pos)), 5),
                          np.round(c.pos, 5), np.round(c.frame[:3], 3)))
    Rd = np.round(base.eef_R(env, 0), 3)
    print(f"   eef={eef_now} target={np.round(target,5)}")
    print(f"   pad_centers={padv[0]}/{padv[1]} diff={np.round(padv[0]-padv[1],5)}")
    print(f"   eef_R={Rd.tolist()}")
    for p in pairs[:12]:
        print("     contact", p)
    # lift
    z0 = env._needle_pos[2]
    lift = np.array([target[0], target[1], target[2] + 0.10])
    for _ in range(150):
        env.step(base.make_action(base.arm_action(env, 0, lift, base.GRASP_CLOSE),
                                  base.arm_action(env, 1, None, base.GRASP_OPEN)))
    hold_lift = env._arm_is_holding(0)
    dz = env._needle_pos[2] - z0
    # finger joint positions
    q = []
    for j in ("finger_joint1", "finger_joint2"):
        jid = env.sim.model.joint_name2id("gripper0_right_" + j)
        q.append(float(env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]]))
    print(f"inset {inset_frac:.2%} ({inset_frac*CHORD*1000:.1f} mm): "
          f"hold@close={holding} hold@lift={hold_lift} dz={dz*1000:.2f} mm "
          f"joints={np.round(q,5)} needle={np.round(env._needle_pos,4)}")
    return holding, hold_lift, dz

print("\n=== grasp trials ===")
for frac in (0.10,):
    grasp_trial(frac)

env.close()
