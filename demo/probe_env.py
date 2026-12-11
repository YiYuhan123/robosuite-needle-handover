"""Probe the TwoArmHandover environment to inspect geometry and verify headless rendering."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image

import robosuite as suite
import robosuite.macros as macros

macros.IMAGE_CONVENTION = "opencv"

env = suite.make(
    "TwoArmHandover",
    robots=["Panda", "Panda"],
    env_configuration="opposed",
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_names="agentview",
    camera_heights=512,
    camera_widths=512,
    use_object_obs=True,
    control_freq=20,
    horizon=5000,
    ignore_done=True,
    prehensile=True,
)

obs = env.reset()
print("env:", type(env).__name__)
print("env_configuration:", env.env_configuration)
print("n_robots:", len(env.robots))
for i, r in enumerate(env.robots):
    print(f"robot{i}: dof={r.dof} action_dim={r.action_dim} arms={r.arms}")
print("total action_dim:", env.action_dim)
print("action_spec:", env.action_spec)
print("obs keys:", sorted(obs.keys()))
for k in sorted(obs.keys()):
    try:
        print(f"  {k}: shape={np.asarray(obs[k]).shape}")
    except Exception as e:  # noqa
        print(f"  {k}: {type(obs[k])}")

print("--- geometry ---")
print("hammer_pos:", np.round(obs["hammer_pos"], 4))
print("hammer_quat:", np.round(obs["hammer_quat"], 4))
print("handle_xpos:", np.round(obs["handle_xpos"], 4))
print("eef0:", np.round(obs["robot0_eef_pos"], 4), "quat", np.round(obs["robot0_eef_quat"], 4))
print("eef1:", np.round(obs["robot1_eef_pos"], 4), "quat", np.round(obs["robot1_eef_quat"], 4))
print("gripper0_qpos:", np.round(obs["robot0_gripper_qpos"], 4))
print("gripper1_qpos:", np.round(obs["robot1_gripper_qpos"], 4))
print("table_top z:", env.sim.data.site_xpos[env.table_top_id])
print("hammer handle_length:", env.hammer.handle_length)
print("hammer head_halfsize:", env.hammer.head_halfsize)
print("hammer top_offset:", env.hammer.top_offset)
print("gripper0_to_handle:", np.round(obs["gripper0_to_handle"], 4))
print("gripper1_to_handle:", np.round(obs["gripper1_to_handle"], 4))
print("robot0 base pos:", env.robots[0].robot_model.base_pos)
print("robot1 base pos:", env.robots[1].robot_model.base_pos)
print("robot0 base ori:", env.robots[0].robot_model.base_ori)
print("robot1 base ori:", env.robots[1].robot_model.base_ori)

img = obs["agentview_image"]
print("image shape:", img.shape, "dtype:", img.dtype, "min/max:", img.min(), img.max())
Image.fromarray(img).save("/home/tiger/Documents/robosuite/demo/reset_view.png")
print("saved reset_view.png")

env.close()
print("PROBE_OK")
