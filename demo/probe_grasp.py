"""Focused probe: set hammer yaw so handle is along -y, then inspect gripper/object geometry."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

import robosuite.macros as macros
import robosuite.utils.transform_utils as T

from calibrate_grasp import make_env, move_to, base_rot, grasped

macros.IMAGE_CONVENTION = "opencv"


def set_hammer_axis(env, obs, target_axis=(0.0, -1.0, 0.0)):
    R = T.quat2mat(obs["hammer_quat"])
    axis = R @ np.array([0.0, 0.0, 1.0])
    a_now = np.arctan2(axis[1], axis[0])
    a_tgt = np.arctan2(target_axis[1], target_axis[0])
    d = a_tgt - a_now
    R_new = T.euler2mat([0, 0, d]) @ R
    q_xyzw = T.mat2quat(R_new)
    q_wxyz = q_xyzw[[3, 0, 1, 2]]
    pos = np.array([0.0, 0.0, 0.8 + env.hammer.handle_radius])
    env.sim.data.set_joint_qpos(env.hammer.joints[0], np.concatenate([pos, q_wxyz]))
    env.sim.forward()
    return pos


def finger_positions(env, i=0):
    out = {}
    for name in [
        f"gripper{i}_right_leftfinger",
        f"gripper{i}_right_rightfinger",
        f"gripper{i}_right_finger_joint1_tip",
        f"gripper{i}_right_finger_joint2_tip",
        f"gripper{i}_right_eef",
    ]:
        bid = env.sim.model.body_name2id(name)
        out[name] = env.sim.data.body_xpos[bid].copy()
    return out


if __name__ == "__main__":
    env = make_env(seed=7)
    obs = env.reset()
    pos = set_hammer_axis(env, obs)
    for _ in range(10):
        env.step(np.zeros(env.action_dim))
    obs = env._get_observations(force_update=True)
    R = T.quat2mat(obs["hammer_quat"])
    print("hammer pos:", np.round(obs["hammer_pos"], 4), "handle:", np.round(obs["handle_xpos"], 4))
    print("handle axis:", np.round(R @ [0, 0, 1], 4))

    handle = np.array(obs["handle_xpos"])
    for dy in [-0.000]:
        tx, ty = handle[0], handle[1] + dy
        obs, _ = move_to(env, obs, 0, [tx, ty, 1.10], grip=-1.0)
        obs, err = move_to(env, obs, 0, [tx, ty, 0.93], grip=-1.0)
        fp = finger_positions(env)
        print(f"\nopen at target err={err:.4f} eef={np.round(obs['robot0_eef_pos'],4)}")
        for k, v in fp.items():
            print("   ", k, np.round(v, 4))
        # close
        hist = []
        for _ in range(40):
            a = np.zeros(env.action_dim)
            a[6] = 1.0
            obs, _, _, _ = env.step(a)
            hist.append(np.array(obs["robot0_gripper_qpos"]))
        print("grasp_any:", grasped(env, 0), "grasp_handle:", grasped(env, 0, handle_only=True))
        print("gq final:", np.round(obs["robot0_gripper_qpos"], 4))
        fp = finger_positions(env)
        for k, v in fp.items():
            print("   closed", k, np.round(v, 4))
        print("handle after close:", np.round(np.array(obs["handle_xpos"]), 4))
    env.close()
    print("PROBE2_DONE")
