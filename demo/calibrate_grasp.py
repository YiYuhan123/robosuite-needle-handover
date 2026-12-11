"""Calibrate approach height / grasp point for the centered Franka handover scene."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

import robosuite as suite
import robosuite.macros as macros
from robosuite.environments.manipulation.two_arm_handover import TwoArmHandover
from robosuite.utils.placement_samplers import UniformRandomSampler

macros.IMAGE_CONVENTION = "opencv"

TABLE_Z = 0.8
ARM_Y = 0.5


class CenteredHandover(TwoArmHandover):
    """TwoArmHandover with a centered table and arms pulled close enough to reach it."""

    def _load_model(self):
        self.table_offset = [0.0, 0.0, TABLE_Z]
        super()._load_model()
        for robot, y, rot in zip(self.robots, (-ARM_Y, ARM_Y), (np.pi / 2, -np.pi / 2)):
            robot.robot_model.set_base_xpos(np.array([0.0, y, 0.0]))
            robot.robot_model.set_base_ori(np.array([0.0, 0.0, rot]))


def make_env(**kwargs):
    sampler = UniformRandomSampler(
        name="ObjectSampler",
        mujoco_objects=None,
        x_range=(0.0, 0.0),
        y_range=(0.0, 0.0),
        rotation=-np.pi / 2,  # handle long axis -> world -y (hammer head on arm0 side)
        rotation_axis="z",
        ensure_object_boundary_in_range=False,
        ensure_valid_placement=False,
        reference_pos=[0.0, 0.0, TABLE_Z],
    )
    return CenteredHandover(
        robots=["Panda", "Panda"],
        env_configuration="opposed",
        placement_initializer=sampler,
        has_renderer=False,
        has_offscreen_renderer=kwargs.pop("has_offscreen_renderer", False),
        use_camera_obs=kwargs.pop("use_camera_obs", False),
        use_object_obs=True,
        control_freq=20,
        horizon=8000,
        ignore_done=True,
        **kwargs,
    )


def base_rot(env, i):
    r = env.robots[i]
    bid = env.sim.model.body_name2id(r.robot_model.root_body)
    return env.sim.data.body_xmat[bid].reshape(3, 3)


def arm_action(env, i, pid, target_world, grip=0.0):
    """Proportional Cartesian velocity action for arm i in its base frame."""
    eef = env.sim.data.site_xpos[env.robots[i].eef_site_id["right"]]
    dw = np.asarray(target_world) - eef
    db = base_rot(env, i).T @ dw
    db = np.clip(db * 12.0, -1.0, 1.0)
    part = env.robots[i].action_dim  # 7 per robot
    off = i * part
    action = np.zeros(env.action_dim)
    action[off:off + 3] = db
    action[off + 6] = grip
    return action, eef


def move_to(env, obs, i, target, grip=0.0, max_steps=120, tol=0.008):
    for _ in range(max_steps):
        a, eef = arm_action(env, i, None, target, grip)
        obs, _, _, _ = env.step(a)
        if np.linalg.norm(np.asarray(target) - eef) < tol:
            break
    return obs, np.linalg.norm(np.asarray(target) - eef)


def grasped(env, i, handle_only=False):
    geoms = env.hammer.handle_geoms if handle_only else env.hammer
    return env._check_grasp(gripper=env.robots[i].gripper, object_geoms=geoms)


if __name__ == "__main__":
    import robosuite.utils.transform_utils as T

    # One probe run for geometry / frame sanity
    env = make_env(seed=7)
    obs = env.reset()
    handle = np.array(obs["handle_xpos"])
    print("handle:", np.round(handle, 4))
    print("hammer quat:", np.round(obs["hammer_quat"], 4))
    Rh = T.quat2mat(obs["hammer_quat"])
    print("handle axis (R@z):", np.round(Rh @ [0, 0, 1], 4))
    print("base0 rot:\n", np.round(base_rot(env, 0), 3))
    print("base1 rot:\n", np.round(base_rot(env, 1), 3))
    for name in ["gripper0_right_finger0", "gripper0_right_finger1", "robot0_right_hand"]:
        try:
            bid = env.sim.model.body_name2id(name)
            print(name, "pos", np.round(env.sim.data.body_xpos[bid], 4))
        except Exception as e:  # noqa
            print(name, "ERR", e)
    print("eef0:", np.round(obs["robot0_eef_pos"], 4))
    env.close()

    # Sweep the descent height; reset for each trial.
    for zc in [0.95, 0.92, 0.89, 0.86, 0.83]:
        env = make_env(seed=7)
        obs = env.reset()
        handle = np.array(obs["handle_xpos"])
        tx, ty = handle[0], handle[1] - 0.02
        obs, _ = move_to(env, obs, 0, [tx, ty, 1.10], grip=-1.0)
        obs, err = move_to(env, obs, 0, [tx, ty, zc], grip=-1.0)
        for _ in range(30):
            a = np.zeros(env.action_dim)
            a[6] = 1.0
            obs, _, _, _ = env.step(a)
        g0 = grasped(env, 0)
        g_handle = grasped(env, 0, handle_only=True)
        # lift test
        obs, _ = move_to(env, obs, 0, [tx, ty, 1.08], grip=1.0, max_steps=80)
        hz = np.array(obs["handle_xpos"])[2] - TABLE_Z
        print(f"zc={zc} err={err:.4f} closed_eef_z={obs['robot0_eef_pos'][2]:.4f} "
              f"grasp_any={g0} grasp_handle={g_handle} lift_dz={hz:.4f} "
              f"gq={np.round(obs['robot0_gripper_qpos'],4)}")
        env.close()

    print("CALIB_DONE")
