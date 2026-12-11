"""Diagnose arm1 grasp during handover and sweep its grasp parameters."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

import robosuite.macros as macros
import robosuite.utils.transform_utils as T

from franka_handover import (
    make_env, set_hammer_axis, settle, move_arms, close_gripper, grasp_state,
    eef_pos, dual_action,
    ARM0_GRASP_DY, ARM0_GRASP_Z, LIFT_Z, HANDOVER_X, HANDOVER_Y, HANDOVER_Z, TABLE_Z,
)

macros.IMAGE_CONVENTION = "opencv"


def finger_positions(env, i):
    out = {}
    for name in [
        f"gripper{i}_right_leftfinger",
        f"gripper{i}_right_rightfinger",
        f"gripper{i}_right_finger_joint1_tip",
        f"gripper{i}_right_finger_joint2_tip",
        f"gripper{i}_right_eef",
    ]:
        bid = env.sim.model.body_name2id(name)
        out[name.replace(f"gripper{i}_right_", "")] = env.sim.data.body_xpos[bid].copy()
    return out


def bring_to_handover(env):
    obs = env.reset()
    set_hammer_axis(env, obs)
    obs = settle(env, obs, 10)
    handle = np.array(obs["handle_xpos"])
    target_xy = np.array([handle[0], handle[1] + ARM0_GRASP_DY])
    obs = move_arms(env, obs, [np.r_[target_xy, 1.10], None], [-1.0, 0.0])
    obs = move_arms(env, obs, [np.r_[target_xy, ARM0_GRASP_Z], None], [-1.0, 0.0])
    obs = close_gripper(env, obs, 0, steps=40)
    obs = move_arms(env, obs, [[target_xy[0], target_xy[1], LIFT_Z], None], [1.0, 0.0])
    obs = move_arms(env, obs, [[HANDOVER_X, HANDOVER_Y, HANDOVER_Z], None], [1.0, 0.0])
    obs = settle(env, obs, 5)
    return env, obs


if __name__ == "__main__":
    env, obs = bring_to_handover(make_env(seed=7))
    handle = np.array(obs["handle_xpos"])
    R = T.quat2mat(obs["hammer_quat"])
    axis = R @ [0, 0, 1]
    print("handle:", np.round(handle, 4), " axis:", np.round(axis, 4))
    print("arm0 eef:", np.round(eef_pos(env, 0), 4), " arm1 eef:", np.round(eef_pos(env, 1), 4))
    fp = finger_positions(env, 0)
    print("arm0 fingers:")
    for k, v in fp.items():
        print("   ", k, np.round(v, 4))

    # sweep arm1 grasp dy / dz relative to handle centre
    for dy in [0.03, 0.05, 0.065, 0.08]:
        for dz in [-0.005, 0.005, 0.015, 0.03]:
            env, obs = bring_to_handover(make_env(seed=7))
            handle = np.array(obs["handle_xpos"])
            a1_xy = np.array([handle[0], handle[1] + dy])
            gz = handle[2] + dz
            obs = move_arms(env, obs,
                            [[HANDOVER_X, HANDOVER_Y, HANDOVER_Z], np.r_[a1_xy, gz + 0.15]],
                            [1.0, -1.0])
            obs = move_arms(env, obs,
                            [[HANDOVER_X, HANDOVER_Y, HANDOVER_Z], np.r_[a1_xy, gz]],
                            [1.0, -1.0])
            err = np.linalg.norm(np.r_[a1_xy, gz] - eef_pos(env, 1))
            obs = close_gripper(env, obs, 1, steps=45,
                                other_target=[HANDOVER_X, HANDOVER_Y, HANDOVER_Z], other_grip=1.0)
            g1 = grasp_state(env, 1, handle_only=True)
            gq = np.array(obs["robot1_gripper_qpos"])
            a0 = grasp_state(env, 0)
            print(f"dy={dy:.3f} dz={dz:+.3f} err={err:.4f} arm1_handle={int(g1)} "
                  f"gq={np.round(gq,4)} arm0still={int(a0)}")
            env.close()
    print("HANDOVER_PROBE_DONE")
