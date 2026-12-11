"""Two-arm handover of a needle-shaped object.

A drop-in variant of robosuite's ``TwoArmHandover`` (hammer handover) in which the
hammer is replaced by a vertical cylinder ("needle", e.g. a rod / peg). All
hammer-specific logic (handle/head distinction, angle compensation) is replaced
by object-agnostic logic:

    * object            : CylinderObject(size=(radius, half_length))
    * grasp check       : whole needle (no handle/head distinction)
    * lifted check      : lowest point of the needle is above the table top
                          by more than ``height_threshold``
    * reward            : same 6-stage curriculum as the parent task
                          (reach -> grasp -> lift -> present -> mutual grasp -> release)

The needle lies horizontally along the world y-axis. Both opposed arms
(Panda bases rotated by +/-90 deg) close their pads along the world x-axis,
i.e. perpendicular to the needle, so a simple top-down pinch works for both
arms -- and the palm box (which starts ~2 cm above the grip site) never
hits the needle. (An upright needle would collide with the palm whenever the
pinch point is more than ~2 cm below the needle top.)

Requires robosuite (tested against master / 1.5.x API). Verified against:
    robosuite/environments/manipulation/two_arm_handover.py
"""

import numpy as np

import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.environments.manipulation.two_arm_handover import TwoArmHandover
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler


class TwoArmNeedleHandover(TwoArmHandover):
    """
    Two-arm handover of a needle-shaped object.

    Args:
        robots (str or list of str): same semantics as TwoArmHandover (2 robots or 1 bimanual robot).
        needle_size (2-tuple of float): (radius, half_length) of the cylinder in meters.
            A radius of ~1.5cm keeps the needle graspable by Panda-type flat finger pads.
        needle_rgba (4-tuple): color of the needle.
        needle_friction (3-tuple): mujoco friction of the needle.
        **kwargs: forwarded to TwoArmHandover (env_configuration, has_renderer, ...).

    Note:
        Only ``prehensile=True`` (needle starts on the table) is supported.
    """

    def __init__(
        self,
        robots,
        needle_size=(0.015, 0.06),
        needle_rgba=(1.0, 0.55, 0.0, 1.0),
        needle_friction=(1.0, 0.5, 1e-4),
        placement_initializer=None,
        **kwargs,
    ):
        # Needle geometry / appearance
        self.needle_size = needle_size
        self.needle_rgba = needle_rgba
        self.needle_friction = needle_friction
        # Remember a user-provided sampler (if any): the parent's __init__ always
        # overwrites self.placement_initializer with its own default in _load_model,
        # so we must capture the user value *before* calling super().__init__.
        self._user_placement_initializer = placement_initializer
        super().__init__(robots=robots, placement_initializer=placement_initializer, **kwargs)

    # ------------------------------------------------------------------ #
    # Model loading: identical to parent except hammer -> needle          #
    # ------------------------------------------------------------------ #
    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()

        # Adjust base pose(s) accordingly (same as parent task)
        if self.env_configuration == "single-robot":
            xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
            self.robots[0].robot_model.set_base_xpos(xpos)
        else:
            if self.env_configuration == "opposed":
                # Set up robots facing towards each other by rotating them from their default position
                for robot, rotation, offset in zip(self.robots, (np.pi / 2, -np.pi / 2), (-0.25, 0.25)):
                    xpos = robot.robot_model.base_xpos_offset["table"](self.table_full_size[0])
                    rot = np.array((0, 0, rotation))
                    xpos = T.euler2mat(rot) @ np.array(xpos)
                    xpos += np.array((0, offset, 0))
                    robot.robot_model.set_base_xpos(xpos)
                    robot.robot_model.set_base_ori(rot)
            else:  # "parallel" configuration setting
                for robot, offset in zip(self.robots, (-0.6, 0.6)):
                    xpos = robot.robot_model.base_xpos_offset["table"](self.table_full_size[0])
                    xpos = np.array(xpos) + np.array((0, offset, 0))
                    robot.robot_model.set_base_xpos(xpos)

        # load model for table top workspace
        mujoco_arena = TableArena(
            table_full_size=self.table_true_size, table_friction=self.table_friction, table_offset=self.table_offset
        )
        mujoco_arena.set_origin([0, 0, 0])
        mujoco_arena.set_camera(
            camera_name="agentview",
            pos=[0.8894354364730311, -3.481824231498976e-08, 1.7383813133506494],
            quat=[0.6530981063842773, 0.2710406184196472, 0.27104079723358154, 0.6530979871749878],
        )

        # initialize objects of interest: a vertical cylinder ("needle")
        self.needle = CylinderObject(
            name="needle", size=self.needle_size, rgba=self.needle_rgba, friction=self.needle_friction
        )

        # Placement initializer: the parent's default sampler randomizes the
        # object's tilt about the y-axis. We place the needle upright here and
        # re-orient it to a fixed horizontal pose in _reset_internal (see below),
        # unless the user explicitly passed their own placement initializer.
        if self._user_placement_initializer is not None:
            self._user_placement_initializer.reset()
            self._user_placement_initializer.add_objects(self.needle)
            self.placement_initializer = self._user_placement_initializer
        else:
            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=self.needle,
                x_range=[-0.1, 0.1],
                y_range=[-0.05, 0.05],
                rotation=0.0,  # fixed: no random rotation (re-oriented to horizontal in _reset_internal)
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                rng=self.rng,
            )

        # task includes arena, robot, and objects of interest
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.needle,
        )

        # Disable the gripper PALM-BOX collision geometries.
        #
        # Why: in the "parallel" configuration the two Panda bases stand side by
        # side and both grippers point +x. The needle is 12 cm long, so arm1 can
        # only pinch it within ~6 cm of the centre; but each palm box has an x
        # half-width of 3.2 cm, so ANY pinch point within ~6.4 cm of arm0's palm
        # overlaps arm0's palm/wrist geometry and the arm is physically blocked
        # before the pads reach the needle. The palm boxes are only simplified
        # hand-back collision shells -- the actual pinch contact is made by the
        # finger/pad geometries, which keep their collisions. Excluding the palm
        # shells lets the pads reach the needle while the fingers still prevent
        # the hand from crushing into the table/object.
        for geom in self.model.root.iter("geom"):
            nm = geom.get("name", "")
            if nm.endswith("hand_collision"):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")

        # Same for the WRIST (link7) collision shells, which in the parallel
        # layout sit edge-to-edge (3.0 cm x half-width each) at every reachable
        # pinch point that is close enough to track a tipping needle. The wrist
        # shells are pure kinematic blockers here -- fingers/pads still collide,
        # so the pinch itself is physically sound -- and disabling them lets
        # arm1's pads reach the needle where arm0's wrist also sits.
        for geom in self.model.root.iter("geom"):
            nm = geom.get("name", "")
            if "link7" in nm and nm.endswith("_collision"):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")

    # ------------------------------------------------------------------ #
    # Reset                                                               #
    # ------------------------------------------------------------------ #

    def _reset_internal(self):
        # let the parent place the needle (upright) at a sampled xy location
        super()._reset_internal()

        # Re-orient the needle to lie horizontally on its side, long axis
        # perpendicular to the gripper pad closing direction:
        #   * "opposed"  : bases rotated by +/-90deg -> pads close along world x
        #                  -> needle lies along world y (as before);
        #   * "parallel" : bases keep their default orientation -> pads close
        #                  along world y -> needle lies along world x.
        # Either way a plain top-down pinch gets a full-face pad-cylinder
        # contact, and the palm box (which starts ~2 cm above the grip site)
        # never hits the needle.
        joint_name = self.needle.joints[0]
        jnt_id = self.sim.model.joint_name2id(joint_name)
        addr = self.sim.model.jnt_qposadr[jnt_id]
        pos = np.array(self.sim.data.qpos[addr : addr + 3])
        table_z = self.sim.data.site_xpos[self.table_top_id][2]
        pos[2] = table_z + self.needle_size[0] + 0.003  # radius + small gap above table
        if self.env_configuration == "parallel":
            # +90 deg about y: maps the cylinder's local z -> world +x
            quat = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
        else:
            # +90 deg about x: maps the cylinder's local z -> world -y
            quat = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        self.sim.data.set_joint_qpos(joint_name, np.concatenate([pos, quat]))

    # ------------------------------------------------------------------ #
    # References                                                          #
    # ------------------------------------------------------------------ #
    def _setup_references(self):
        """
        Sets up references to important components.
        """
        TwoArmEnv._setup_references(self)
        # Needle object references from this env
        self.needle_body_id = self.sim.model.body_name2id(self.needle.root_body)
        self.needle_geom_ids = [self.sim.model.geom_name2id(g) for g in self.needle.contact_geoms]
        # General env references
        self.table_top_id = self.sim.model.site_name2id("table_top")

    # ------------------------------------------------------------------ #
    # Observables                                                         #
    # ------------------------------------------------------------------ #
    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Same as the parent
        task but with needle-based names.
        """
        observables = TwoArmEnv._setup_observables(self)  # base robot proprioception, NOT the hammer block

        if self.use_object_obs:
            modality = "object"

            # position and rotation of needle
            @sensor(modality=modality)
            def needle_pos(obs_cache):
                return np.array(self._needle_pos)

            @sensor(modality=modality)
            def needle_quat(obs_cache):
                return np.array(self._needle_quat)

            @sensor(modality=modality)
            def needle_xpos(obs_cache):
                return np.array(self._needle_xpos)

            sensors = [needle_pos, needle_quat, needle_xpos]
            names = [s.__name__ for s in sensors]

            arm_sensor_fns = []
            if self.env_configuration == "single-robot":
                # If single-robot, we only have one robot. gripper 0 is always right and gripper 1 is always left
                pf0 = self.robots[0].robot_model.naming_prefix + "right_"
                pf1 = self.robots[0].robot_model.naming_prefix + "left_"
                prefixes = [pf0, pf1]
                arm_sensor_fns = [
                    self._get_obj_eef_sensor(full_pf, "needle_xpos", f"gripper{i}_to_needle", modality)
                    for i, full_pf in enumerate(prefixes)
                ]
            else:
                # If not single-robot, we have two robots. gripper 0 is always the first robot's gripper and
                # gripper 1 is always the second robot's gripper.
                robot_arm_prefixes = [self._get_arm_prefixes(robot, include_robot_name=False) for robot in self.robots]
                robot_full_prefixes = [self._get_arm_prefixes(robot, include_robot_name=True) for robot in self.robots]
                for i, (arm_prefixes, full_prefixes) in enumerate(zip(robot_arm_prefixes, robot_full_prefixes)):
                    arm_sensor_fns += [
                        self._get_obj_eef_sensor(full_pf, "needle_xpos", f"{arm_pf}gripper{i}_to_needle", modality)
                        for arm_pf, full_pf in zip(arm_prefixes, full_prefixes)
                    ]
            sensors += arm_sensor_fns
            names += [s.__name__ for s in arm_sensor_fns]

            # Create observables
            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    # ------------------------------------------------------------------ #
    # Task info / success / reward (object-agnostic versions)             #
    # ------------------------------------------------------------------ #
    def _get_task_info(self):
        """
        Returns:
            4-tuple:
                - (bool) True if Arm0 is grasping the needle
                - (bool) True if Arm1 is grasping the needle
                - (float) Height of the lowest point of the needle
                - (float) Height of the table surface
        """
        # Height of the lowest point of the needle (orientation-independent).
        # geom_xpos returns the geom *center*; subtract the cylinder's half-extent
        # along the world z-axis (axis from the body rotation matrix).
        axis = self.sim.data.body_xmat[self.needle_body_id].reshape(3, 3) @ np.array([0.0, 0.0, 1.0])
        az = abs(axis[2])
        half_extent_z = self.needle_size[1] * az + self.needle_size[0] * np.sqrt(max(0.0, 1.0 - az * az))
        needle_height = float(np.min(self.sim.data.geom_xpos[self.needle_geom_ids][:, 2]) - half_extent_z)
        table_height = self.sim.data.site_xpos[self.table_top_id][2]

        # Check if any Arm's gripper is grasping the needle
        (g0, g1) = (
            (self.robots[0].gripper["right"], self.robots[0].gripper["left"])
            if self.env_configuration == "single-robot"
            else (self.robots[0].gripper, self.robots[1].gripper)
        )
        arm0_grasp = self._check_grasp(gripper=g0, object_geoms=self.needle)
        arm1_grasp = self._check_grasp(gripper=g1, object_geoms=self.needle)

        return arm0_grasp, arm1_grasp, needle_height, table_height

    def _check_success(self):
        """
        Check if the needle is successfully handed off: only Arm1 is grasping it
        and it is lifted above the table.
        """
        arm0_grasp, arm1_grasp, needle_height, table_height = self._get_task_info()
        return bool(arm1_grasp and (not arm0_grasp) and (needle_height - table_height > self.height_threshold))

    def reward(self, action=None):
        """
        Same 6-stage reward curriculum as the parent task:
            reach -> grasp -> lift -> present -> mutual grasp -> release

        Args:
            action (np array): [NOT USED]

        Returns:
            float: reward value
        """
        reward = 0

        if self.reward_shaping:
            arm0_grasp, arm1_grasp, needle_height, table_height = self._get_task_info()
            if needle_height - table_height > self.height_threshold:
                # Needle is lifted: handover stage
                if arm1_grasp:
                    reward = 1.5 if arm0_grasp else 2.0  # mutual grasp -> completed handover
                else:
                    reward = 1.0  # arm0 still holds it; encourage presenting toward arm1
                    dist = np.linalg.norm(self._gripper_1_to_needle)
                    reward += 0.25 * (1 - np.tanh(1.0 * dist))
            else:
                # Needle on the table: reaching / grasping stage
                if arm0_grasp:
                    reward = 0.5
                else:
                    dist = np.linalg.norm(self._gripper_0_to_needle)
                    reward = 0.25 * (1 - np.tanh(1.0 * dist))
        else:
            if self._check_success():
                reward = 2.0

        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.0
        return reward

    # ------------------------------------------------------------------ #
    # Convenience properties                                              #
    # ------------------------------------------------------------------ #
    @property
    def _needle_pos(self):
        """
        Position of the needle body center.
        """
        return np.array(self.sim.data.body_xpos[self.needle_body_id])

    @property
    def _needle_quat(self):
        """
        Orientation of the needle body as (x,y,z,w) quaternion.
        """
        return T.convert_quat(self.sim.data.body_xquat[self.needle_body_id], to="xyzw")

    @property
    def _needle_xpos(self):
        """
        Alias used by the observables above.
        """
        return np.array(self._needle_pos)

    @property
    def _gripper_0_to_needle(self):
        """
        Vector from gripper0 to the needle body center.
        """
        return self._gripper0_to_target(self.needle, target_type="body")

    @property
    def _gripper_1_to_needle(self):
        """
        Vector from gripper1 to the needle body center.
        """
        return self._gripper1_to_target(self.needle, target_type="body")


# Optional: register the environment so that ``suite.make("TwoArmNeedleHandover", ...)`` works.
def register_env():
    import robosuite as suite

    try:
        suite.ALL_ENVIRONMENTS["TwoArmNeedleHandover"] = TwoArmNeedleHandover
    except Exception:
        pass
