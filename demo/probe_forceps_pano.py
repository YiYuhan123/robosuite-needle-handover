"""ForceP2 双臂装配全景截图（固定广角自由相机）。

与 demo_curved_needle_handover_real.py 的 _WideVideoWriter 同一机位：
lookat (0, 0, 1.30)、距离 2.80 m、方位 180°、俯仰 6°，
一次拍下两支 ForceP2 长杆钳、抬高的基座、桌面与持针位。
输出 demo/media/forceps_probe_pano.png（1280x640）。
"""

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(HERE), "robosuite-master", "robosuite", "demos")
sys.path.insert(0, DEMOS)

import demo_curved_needle_handover as base  # noqa: E402
from two_arm_curved_needle import TwoArmCurvedNeedleHandover  # noqa: E402


def make_env():
    return TwoArmCurvedNeedleHandover(
        robots=["Panda", "Panda"],
        gripper_types="Forcep2Gripper",
        base_lift=0.45,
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
        camera_names="agentview",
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


def main():
    env = make_env()
    obs = env.reset()

    action = np.zeros(base.ACTION_DIM)
    for _ in range(30):
        obs, _, _, _ = env.step(action)

    ctx = env.sim._render_context_offscreen
    ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ctx.cam.lookat[:] = np.array([0.0, 0.0, 1.30])
    ctx.cam.distance = 2.80
    ctx.cam.azimuth = 180.0
    ctx.cam.elevation = 6.0

    frame = env.sim.render(width=1280, height=640, camera_name=None)[::-1]
    out = os.path.join(HERE, "media", "forceps_probe_pano.png")
    Image.fromarray(frame).save(out)
    print(f"saved {out}  {frame.shape}")
    env.close()
    print("PANO_OK")


if __name__ == "__main__":
    main()
