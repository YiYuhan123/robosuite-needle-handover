"""Sweep grasp height and grasp offset with the hammer handle aligned to -y."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

import robosuite.macros as macros
import robosuite.utils.transform_utils as T

from calibrate_grasp import make_env, move_to, grasped
from probe_grasp import set_hammer_axis

macros.IMAGE_CONVENTION = "opencv"


def trial(zc, dy, g_steps=40):
    env = make_env(seed=7)
    obs = env.reset()
    set_hammer_axis(env, obs)
    for _ in range(10):
        env.step(np.zeros(env.action_dim))
    obs = env._get_observations(force_update=True)
    handle = np.array(obs["handle_xpos"])
    tx, ty = handle[0], handle[1] + dy
    obs, _ = move_to(env, obs, 0, [tx, ty, 1.10], grip=-1.0)
    obs, err = move_to(env, obs, 0, [tx, ty, zc], grip=-1.0)
    for _ in range(g_steps):
        a = np.zeros(env.action_dim)
        a[6] = 1.0
        obs, _, _, _ = env.step(a)
    g_any = grasped(env, 0)
    g_hand = grasped(env, 0, handle_only=True)
    gq = np.array(obs["robot0_gripper_qpos"])
    # try lifting
    obs, _ = move_to(env, obs, 0, [tx, ty, 1.05], grip=1.0, max_steps=60)
    lift = np.array(obs["handle_xpos"])[2] - 0.8
    env.close()
    return err, g_any, g_hand, gq, lift


if __name__ == "__main__":
    for dy in [0.0, -0.03, -0.05]:
        for zc in [0.88, 0.86, 0.85, 0.84, 0.83]:
            err, g_any, g_hand, gq, lift = trial(zc, dy)
            print(f"dy={dy:+.3f} zc={zc:.3f} err={err:.4f} any={int(g_any)} handle={int(g_hand)} "
                  f"gq={np.round(gq,4)} lift_dz={lift:.4f}")
    print("SWEEP_DONE")
