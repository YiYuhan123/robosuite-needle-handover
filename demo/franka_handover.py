"""Franka (Panda) dual-arm object handover in robosuite.

Scene
-----
Two Franka Emika Panda arms (robosuite robot model ``Panda``) face each other over a
table with a hammer lying in the middle.  The stock ``TwoArmHandover`` layout places
the table off-centre so the second arm cannot reach it, so this script uses a small
subclass that centres the table and pulls both bases to symmetric, reachable positions.

Task
----
Arm 0 grasps the hammer near the head, lifts it, carries it toward arm 1, arm 1 grasps
the free end of the handle, and arm 0 releases.  Success is robosuite's own
``TwoArmHandover._check_success`` predicate: arm 1 alone holds the handle with the
hammer lifted above the table.

Run:
    python demo/franka_handover.py                 # headless, logs only
    python demo/franka_handover.py --video out.mp4 # also record agentview video
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

import robosuite.macros as macros
import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_handover import TwoArmHandover
from robosuite.utils.placement_samplers import UniformRandomSampler

macros.IMAGE_CONVENTION = "opencv"

TABLE_Z = 0.8
ARM_Y = 0.5
POS_SCALE = 12.0  # action units per metre (OSC output_max is 0.05 m / step)

# Grasp points are expressed as a fraction of the (randomised) handle half-length,
# measured along the handle's current 3D axis, so the script adapts to each episode.
ARM0_GRASP_FRAC = 0.55  # toward the hammer head (-y side)
ARM1_GRASP_FRAC = 0.50  # toward the free end (+y side)
LIFT_Z = 1.08
HANDOVER_X = 0.0
HANDOVER_Y = 0.09
HANDOVER_Z = 1.05
# Descending eef offsets (relative to the 3D grasp point) tried in order until a grasp holds.
ARM0_DZ_ATTEMPTS = (0.0, -0.012, -0.024)
ARM1_DZ_ATTEMPTS = (0.005, -0.010, -0.025, 0.020)


class CenteredHandover(TwoArmHandover):
    """TwoArmHandover with a centred table, reachable arms and a fixed hammer size.

    The stock environment randomises the hammer handle length per episode, which makes
    the contact geometry (and therefore the fingerpad grasp) vary a lot between seeds.
    A fixed, comfortably graspable hammer keeps the demo reproducible.
    """

    def _load_model(self):
        import robosuite.environments.manipulation.two_arm_handover as tah

        original = tah.HammerObject

        class FixedHammer(original):
            def __init__(self, name, **kwargs):
                super().__init__(
                    name,
                    handle_radius=0.017,
                    handle_length=(0.21, 0.21),
                    handle_density=(150, 150),
                    handle_friction=(4.0, 4.0),
                    **kwargs,
                )

        tah.HammerObject = FixedHammer
        try:
            self.table_offset = [0.0, 0.0, TABLE_Z]
            super()._load_model()
        finally:
            tah.HammerObject = original
        for robot, y, rot in zip(self.robots, (-ARM_Y, ARM_Y), (np.pi / 2, -np.pi / 2)):
            robot.robot_model.set_base_xpos(np.array([0.0, y, 0.0]))
            robot.robot_model.set_base_ori(np.array([0.0, 0.0, rot]))


def make_env(seed=7, video=False):
    sampler = UniformRandomSampler(
        name="ObjectSampler",
        mujoco_objects=None,
        x_range=(0.0, 0.0),
        y_range=(0.0, 0.0),
        rotation=-np.pi / 2,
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
        has_offscreen_renderer=video,
        use_camera_obs=video,
        camera_names="agentview",
        camera_heights=512,
        camera_widths=512,
        use_object_obs=True,
        control_freq=20,
        horizon=8000,
        ignore_done=True,
        seed=seed,
    )


def base_rot(env, i):
    r = env.robots[i]
    bid = env.sim.model.body_name2id(r.robot_model.root_body)
    return env.sim.data.body_xmat[bid].reshape(3, 3)


def eef_pos(env, i):
    return env.sim.data.site_xpos[env.robots[i].eef_site_id["right"]].copy()


def dual_action(env, targets, grips, pos_scale=POS_SCALE):
    """Cartesian proportional action for both arms in their own base frames."""
    action = np.zeros(env.action_dim)
    for i in (0, 1):
        off = i * env.robots[i].action_dim
        if targets[i] is not None:
            dw = np.asarray(targets[i]) - eef_pos(env, i)
            db = base_rot(env, i).T @ dw
            action[off:off + 3] = np.clip(db * pos_scale, -1.0, 1.0)
        action[off + 6] = grips[i]
    return action


def settle(env, obs, steps=1, on_step=None):
    for _ in range(steps):
        obs, _, _, _ = env.step(np.zeros(env.action_dim))
        if on_step is not None:
            on_step(obs, env)
    return obs


def grasp_state(env, i, handle_only=False):
    geoms = env.hammer.handle_geoms if handle_only else env.hammer
    return env._check_grasp(gripper=env.robots[i].gripper, object_geoms=geoms)


def move_arms(env, obs, targets, grips, max_steps=160, tol=0.01, frames=None,
              pos_scale=POS_SCALE, on_step=None):
    """Drive both arms to targets; returns when both are within tol."""
    for _ in range(max_steps):
        action = dual_action(env, targets, grips, pos_scale=pos_scale)
        obs, _, _, _ = env.step(action)
        if frames is not None:
            frames.append(obs["agentview_image"])
        if on_step is not None:
            on_step(obs, env)
        errs = [np.linalg.norm(np.asarray(targets[i]) - eef_pos(env, i))
                for i in (0, 1) if targets[i] is not None]
        if max(errs) < tol:
            break
    return obs


def close_gripper(env, obs, i, steps=40, frames=None, other_target=None, other_grip=1.0,
                  on_step=None):
    for _ in range(steps):
        targets = [eef_pos(env, 0), eef_pos(env, 1)]
        if other_target is not None:
            j = 1 - i
            targets[j] = other_target
        grips = [0.0, 0.0]
        grips[i] = 1.0
        grips[1 - i] = other_grip
        obs, _, _, _ = env.step(dual_action(env, targets, grips))
        if frames is not None:
            frames.append(obs["agentview_image"])
        if on_step is not None:
            on_step(obs, env)
    return obs


def open_gripper(env, obs, i, steps=25, frames=None, on_step=None):
    for _ in range(steps):
        targets = [eef_pos(env, 0), eef_pos(env, 1)]
        grips = [0.0, 0.0]
        grips[i] = -1.0
        obs, _, _, _ = env.step(dual_action(env, targets, grips))
        if frames is not None:
            frames.append(obs["agentview_image"])
        if on_step is not None:
            on_step(obs, env)
    return obs


def set_hammer_axis(env, obs, target_axis=(0.0, -1.0, 0.0)):
    """Place the hammer in the table centre with its handle pointing along target_axis."""
    R = T.quat2mat(obs["hammer_quat"])
    axis = R @ np.array([0.0, 0.0, 1.0])
    a_now = np.arctan2(axis[1], axis[0])
    a_tgt = np.arctan2(target_axis[1], target_axis[0])
    R_new = T.euler2mat([0, 0, a_tgt - a_now]) @ R
    q_wxyz = T.mat2quat(R_new)[[3, 0, 1, 2]]
    pos = np.array([0.0, 0.0, TABLE_Z + env.hammer.handle_radius])
    env.sim.data.set_joint_qpos(env.hammer.joints[0], np.concatenate([pos, q_wxyz]))
    env.sim.forward()


def handle_axis(obs):
    """Unit vector along the hammer handle (hammer local +z) in world coordinates."""
    a = T.quat2mat(obs["hammer_quat"]) @ np.array([0.0, 0.0, 1.0])
    return a / np.linalg.norm(a)


def handle_point(obs, s):
    """Point on the handle axis, ``s`` metres from the handle centre along +local z."""
    return np.array(obs["handle_xpos"]) + handle_axis(obs) * s


def run(video_path=None, seed=7, verbose=True, on_step=None):
    frames = [] if video_path else None
    env = make_env(seed=seed, video=bool(video_path))
    obs = env.reset()
    set_hammer_axis(env, obs)
    obs = settle(env, obs, 10, on_step=on_step)

    handle = np.array(obs["handle_xpos"])
    half = env.hammer.handle_length / 2.0
    log = print if verbose else (lambda *a, **k: None)
    log(f"[setup] handle={np.round(handle, 4)} handle_len={2 * half:.4f} "
        f"radius={env.hammer.handle_radius:.4f} action_dim={env.action_dim}")

    # --- Phase 1: arm 0 reaches, grasps and lifts the hammer -------------------
    log("[1] arm0 approaching the head-side of the handle")
    ok0 = False
    for dz in ARM0_DZ_ATTEMPTS:
        p0 = handle_point(obs, ARM0_GRASP_FRAC * half)
        obs = move_arms(env, obs, [p0 + [0, 0, 0.20], None], [-1.0, 0.0], frames=frames,
                        on_step=on_step)
        obs = move_arms(env, obs, [p0 + [0, 0, dz], None], [-1.0, 0.0], frames=frames,
                        pos_scale=8.0, on_step=on_step)
        obs = close_gripper(env, obs, 0, steps=40, frames=frames, on_step=on_step)
        obs = move_arms(env, obs, [eef_pos(env, 0) + [0, 0, 0.08], None], [1.0, 0.0],
                        frames=frames, on_step=on_step)
        lift = np.array(obs["handle_xpos"])[2] - TABLE_Z
        ok0 = bool(grasp_state(env, 0)) and lift > 0.05
        log(f"    attempt dz={dz:+.3f}: grasp={grasp_state(env, 0)} lift_dz={lift:.4f}")
        if ok0:
            break
        obs = open_gripper(env, obs, 0, steps=20, frames=frames, on_step=on_step)
        obs = move_arms(env, obs, [eef_pos(env, 0) + [0, 0, 0.12], None], [-1.0, 0.0],
                        frames=frames, on_step=on_step)
    if not ok0:
        log("[!] arm0 could not establish a grasp")

    obs = move_arms(env, obs, [[handle_point(obs, ARM0_GRASP_FRAC * half)[0],
                                eef_pos(env, 0)[1], LIFT_Z], None], [1.0, 0.0], frames=frames,
                    on_step=on_step)
    log(f"[2] lifted: handle dz={np.array(obs['handle_xpos'])[2] - TABLE_Z:.4f}")

    # --- Phase 2: arm 0 carries the hammer toward arm 1 -----------------------
    log("[3] arm0 carries hammer toward arm1")
    obs = move_arms(env, obs, [[HANDOVER_X, HANDOVER_Y, LIFT_Z], None], [1.0, 0.0],
                    frames=frames, pos_scale=8.0, on_step=on_step)
    obs = move_arms(env, obs, [[HANDOVER_X, HANDOVER_Y, HANDOVER_Z], None], [1.0, 0.0],
                    frames=frames, pos_scale=8.0, on_step=on_step)
    obs = settle(env, obs, 5, on_step=on_step)
    log(f"    handover handle={np.round(np.array(obs['handle_xpos']), 4)}")

    # --- Phase 3: arm 1 grasps the free end of the handle ---------------------
    log("[4] arm1 approaching the free end of the handle")
    arm0_hold = [HANDOVER_X, HANDOVER_Y, HANDOVER_Z]
    ok1 = False
    for dz in ARM1_DZ_ATTEMPTS:
        p1 = handle_point(obs, -ARM1_GRASP_FRAC * half)
        obs = move_arms(env, obs, [arm0_hold, p1 + [0, 0, 0.16]], [1.0, -1.0],
                        frames=frames, pos_scale=8.0, on_step=on_step)
        obs = move_arms(env, obs, [arm0_hold, p1 + [0, 0, dz]], [1.0, -1.0],
                        frames=frames, pos_scale=6.0, on_step=on_step)
        obs = close_gripper(env, obs, 1, steps=45, frames=frames,
                            other_target=arm0_hold, other_grip=1.0, on_step=on_step)
        ok1 = bool(grasp_state(env, 1, handle_only=True))
        log(f"    attempt dz={dz:+.3f}: arm1 grasp_handle={grasp_state(env, 1, handle_only=True)}")
        if ok1:
            break
        obs = open_gripper(env, obs, 1, steps=20, frames=frames, on_step=on_step)
        obs = move_arms(env, obs, [arm0_hold, eef_pos(env, 1) + [0, 0, 0.12]], [1.0, -1.0],
                        frames=frames, on_step=on_step)
    if not ok1:
        log("[!] arm1 could not establish a grasp")

    # --- Phase 4: arm 0 releases and retreats; arm 1 lifts the object --------
    log("[5] arm0 releases, arm1 lifts and holds")
    obs = open_gripper(env, obs, 0, steps=30, frames=frames, on_step=on_step)
    obs = move_arms(
        env, obs,
        [[HANDOVER_X, HANDOVER_Y - 0.30, HANDOVER_Z + 0.15], eef_pos(env, 1) + [0, 0, 0.16]],
        [-1.0, 1.0], frames=frames,
        max_steps=200, on_step=on_step,
    )
    obs = settle(env, obs, 15, on_step=on_step)

    # --- Verdict --------------------------------------------------------------
    arm0_any, arm1_handle, hammer_h, table_h = env._get_task_info()
    success = env._check_success()
    reward = env.reward()
    if verbose:
        for name, geoms in [
            ("handle", env.hammer.handle_geoms),
            ("head", env.hammer.head_geoms),
            ("face", env.hammer.face_geoms),
            ("claw", env.hammer.claw_geoms),
        ]:
            log(f"    arm1 contact[{name}]={env._check_grasp(gripper=env.robots[1].gripper, object_geoms=geoms)}")
        log(f"    arm1 gripper qpos={np.round(obs['robot1_gripper_qpos'], 4)}")
        pairs = set()
        for c in env.sim.data.contact[: env.sim.data.ncon]:
            g1 = env.sim.model.geom_id2name(c.geom1) or ""
            g2 = env.sim.model.geom_id2name(c.geom2) or ""
            if "hammer" in g1 or "hammer" in g2:
                pairs.add((g1, g2))
        log(f"    hammer contacts: {sorted(pairs)}")
    log("=" * 60)
    log(f"final: arm0_grasp_any={arm0_any} arm1_grasp_handle={arm1_handle} "
        f"hammer_height={hammer_h - table_h:.4f}")
    log(f"robosuite _check_success()={success} reward={reward:.4f}")
    log("=" * 60)

    if video_path and frames:
        import imageio

        writer = imageio.get_writer(video_path, fps=20)
        for f in frames:
            writer.append_data(f)
        writer.close()
        log(f"video saved to {video_path} ({len(frames)} frames)")

    env.close()
    return success, reward, len(frames) if frames else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    ok, rew, nf = run(video_path=args.video, seed=args.seed, verbose=not args.quiet)
    print("RESULT:", "SUCCESS" if ok else "FAIL", "reward=%.3f" % rew, "frames=%d" % nf)
    raise SystemExit(0 if ok else 1)
