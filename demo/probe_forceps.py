"""Build the curved-needle env with the ForceP2 forceps and inspect it.

Checks that the tool mounts on both Pandas, that the single gripper command
opens/closes the two jaws in the expected direction, and that the ~0.60 m tool
tip can reach the needle with the lifted bases.  Saves a screenshot to
``demo/media/forceps_probe.png``.
"""

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

import demo_curved_needle_handover as base  # noqa: E402
from two_arm_curved_needle import TwoArmCurvedNeedleHandover  # noqa: E402


def make_env(base_lift=0.45, camera="agentview"):
    return TwoArmCurvedNeedleHandover(
        robots=["Panda", "Panda"],
        gripper_types="Forcep2Gripper",
        base_lift=base_lift,
        allow_arm_interpenetration=True,
        env_configuration="opposed",
        needle_radius=0.00015,
        needle_chord=0.024,
        curvature=0.375,
        tip_taper_length=0.003,
        tip_radius_factor=0.30,
        n_segments=24,
        post_span=0.20 * 0.024,
        post_half_x=0.0015,
        post_half_y=0.0020,
        post_half_h=0.0100,
        pad_half_width_factor=3.0,
        contact_solref=(0.002, 1.0),
        gripper_force_max=5.0,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=camera,
        camera_heights=640,
        camera_widths=640,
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


def gripper_action(value):
    """14-D action: hold both arms, apply the same gripper command to both."""
    action = np.zeros(base.ACTION_DIM)
    action[6] = value
    action[13] = value
    return action


def describe(env, tag):
    print(f"\n--- {tag} ---")
    for arm in (0, 1):
        gripper = env.robots[arm].gripper["right"]
        robot = env.robots[arm]
        q = np.array(robot._ref_gripper_joint_pos_indexes["right"])
        qpos = env.sim.data.qpos[q]
        eef = env.sim.data.site_xpos[robot.eef_site_id["right"]]
        print(
            f"arm{arm}: dof={gripper.dof} joints={gripper.joints} qpos={np.round(qpos, 4)} "
            f"eef={np.round(eef, 4)}"
        )
        if arm == 0:
            print(f"      important_geoms={gripper.important_geoms}")
            print(f"      important_sites={gripper.important_sites}")
            print(f"      base_pos={np.round(env.sim.data.body_xpos[env.sim.model.body_name2id('robot0_base')], 4)}")
    table_z = float(env.sim.data.site_xpos[env.table_top_id][2])
    eef0 = np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]])
    print(f"table_z={table_z:.4f}  eef0_z={eef0[2]:.4f}  clearance={eef0[2] - table_z:.4f} m")


def main():
    env = make_env()
    obs = env.reset()
    describe(env, "reset")

    action = gripper_action(0.0)
    for _ in range(30):
        obs, _, _, _ = env.step(action)
    describe(env, "after 30 idle steps")

    for value, label in ((-1.0, "open"), (1.0, "close")):
        action = gripper_action(value)
        for _ in range(80):
            obs, _, _, _ = env.step(action)
        describe(env, f"after {label} (grip={value:+.0f})")

    image = obs["agentview_image"]
    out = os.path.join(HERE, "media", "forceps_probe.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(image).save(out)
    print(f"\nsaved {out}")
    env.close()
    print("PROBE_OK")


if __name__ == "__main__":
    main()
