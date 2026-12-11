"""Two-arm handover of a CURVED SURGICAL NEEDLE -- environment definition.

A drop-in variant of robosuite's ``TwoArmHandover`` in which the hammer is
replaced by a curved suture needle: a thin arc of wire, as used in open surgery.

The curvature is selectable via ``curvature`` (or the demo's ``--curvature``):
1/4, 3/8, 1/2 or 5/8 of a circle. The default is 3/8 (135 deg), the most common
general-purpose suture needle; 1/2 (180 deg) is a true semicircle, used for deep
cavities. Endpoints, apex, holder posts and grasp points are all derived from the
chosen curvature, so nothing needs repositioning by hand.
(cf. YY/T 0043-2016 for the standard needle shapes.)

Why this file exists
--------------------
The earlier curved-needle environment in this folder (``two_arm_suture_big.py``)
models a *1.8 mm* wire resting on a fixed rail. That combination cannot actually
be picked up with stock Panda grippers: the pad faces are 16 mm wide and stall on
the rail before they ever reach a 1.8 mm wire, so ``_check_grasp`` reports
success on mere body contact while the needle never leaves the table. The demo
built on it therefore always ends in ``lift0-failed`` / ``failed``.

This environment fixes the three root causes rather than patching around them:

1. **Scaled wire.** Real suture needles are 0.2--1.3 mm in diameter and cannot be
   pinched by a Panda pad at all. The needle here is scaled up to
   ``needle_radius=0.0035`` (7 mm diameter) with a ``needle_chord=0.10``
   (10 cm chord) -- a 3/8-circle arc, still visibly a curved surgical needle,
   but thick enough that flat pads get a genuine two-sided contact. The arc
   radius, apex height and the whole rest pose are *derived* from these numbers,
   so changing the scale never leaves stale hard-coded offsets behind.

2. **A free-hanging grasp site.** The needle rests on TWO short posts placed
   under the arc, a little either side of the apex -- not under the ends. Both
   endpoints therefore hang in free space, so a gripper can close around an end
   with nothing beneath the pads to stall on. (A single central rail, as in the
   old file, puts geometry exactly where the pads need to go; two narrow posts
   loaded near the apex leave both ends clear.)

3. **Pads sized to the wire.** Each pad's collision half-width across the
   closing direction is set from the needle radius so that a closed gripper
   leaves a face gap slightly smaller than the wire. The wire is then held by
   real face contact instead of rattling between 16 mm-wide plates.

Layouts
-------
Both ``env_configuration`` values are supported and are treated symmetrically:

* ``"opposed"``  -- bases rotated +/-90 deg and facing each other; pads close
  along world **x**, so the needle's chord lies along world **y**.
* ``"parallel"`` -- bases side by side; pads close along world **y**, so the
  chord lies along world **x**.

Only ``prehensile=True`` (the needle starts on its holder, not in a hand) is
supported.

Collision shells
----------------
The palm boxes, wrist (link7) shells and finger *bodies* of both robots are
disabled for collision. All three are simplified kinematic blockers that overlap
geometrically at every pinch point reachable on a 10 cm object held between two
bases ~0.6-1.6 m apart; leaving them on makes the handovers physically
impossible. The actual pinch is unaffected: it is made by the finger **pads**,
which keep their collision (and are the geoms ``_check_grasp`` inspects).
"""

import xml.etree.ElementTree as ET

import numpy as np

import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.environments.manipulation.two_arm_handover import TwoArmHandover
from robosuite.models.arenas import TableArena
from robosuite.models.objects import MujocoObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import find_elements
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler


# --------------------------------------------------------------------------- #
# Needle geometry                                                             #
# --------------------------------------------------------------------------- #
class CurvedNeedleObject(MujocoObject):
    """A curved suture needle: a circular arc of wire built from capsule segments.

    MuJoCo has no native curved primitive, so the arc is approximated by
    ``n_segments`` short capsules laid end to end along the circle with a small
    overlap; taken together they read as a smooth 3/8-circle needle.

    Local frame (the body frame the env places and rotates):
        * the **chord** lies along local +x, running from ``(-chord/2, 0, 0)``
          (tail) to ``(+chord/2, 0, 0)`` (tip);
        * the arc **bulges** toward local +y, so the apex -- the arc's outermost
          point, where its tangent is parallel to the chord -- sits on the +y
          axis at ``(0, apex_offset, 0)``;
        * the body origin is the chord midpoint, which keeps the two endpoints
          symmetric about the origin and makes them easy to address as
          ``(+/-chord/2, 0, 0)``.

    The needle is meant to be placed with its arc plane horizontal (a rotation
    about the world z-axis only), i.e. lying flat, bulging sideways. Then the
    wire's contact surface is level with the arc plane and the endpoints -- the
    grasp sites -- are two free-hanging points at the same height.

    Args:
        name (str): object name.
        radius (float): wire radius in meters (half the needle's diameter).
        chord (float): straight-line tip-to-tail distance in meters.
        n_segments (int): number of capsule segments approximating the arc.
        rgba (4-tuple): display colour.
        friction (3-tuple): MuJoCo friction (sliding, torsional, rolling).
    """

    #: Curvature presets, as a fraction of a full circle. `suture_circle` picks
    #: one; everything else below is derived from it, so changing the curvature
    #: automatically moves the endpoints, apex, holder posts and grasp points.
    #:   0.375 = 3/8 circle (135 deg) -- most common general-purpose needle
    #:   0.25  = 1/4 circle ( 90 deg) -- superficial / ophthalmic
    #:   0.5   = 1/2 circle (180 deg) -- deep cavities; a true semicircle, so its
    #:            arc radius is exactly chord/2 and the apex stands chord/2 off
    #:            the chord (the arc bulges as far as the needle is long)
    #:   0.625 = 5/8 circle (225 deg) -- restricted / pelvic access
    CURVATURE_PRESETS = {"1/4": 0.25, "3/8": 0.375, "1/2": 0.5, "5/8": 0.625}

    def __init__(
        self,
        name="needle",
        radius=0.0035,
        chord=0.10,
        n_segments=20,
        rgba=(0.92, 0.92, 0.96, 1.0),
        friction=(1.0, 0.5, 1e-4),
        curvature=0.375,
        tip_taper_length=0.015,
        tip_radius_factor=0.45,
        contact_solref=None,
    ):
        super().__init__(obj_type="all", duplicate_collision_geoms=True)
        self._name = name
        self.radius = float(radius)
        self.chord = float(chord)
        self.n_segments = int(n_segments)
        self._rgba = rgba
        self._friction = friction
        # Optional contact stiffness (solref) for the needle geoms. A sub-mm
        # wire under a 20 N finger can otherwise sink into the pad by >1 mm;
        # a stiffer reference makes the jaws stop on the wire instead.
        self.contact_solref = contact_solref
        # Sharpened tip: over the last `tip_taper_length` of arc the wire narrows
        # from the full radius down to `tip_radius_factor` x radius, so the needle
        # reads as a needle (a real one tapers to the point). Defaults give a
        # blunt-ish tip that is 15 mm long and narrows to 45% -- enough to look
        # right without weakening the part the grippers touch, which is far
        # further in. Set tip_taper_length=0 for a plain uniform-diameter arc.
        self.tip_taper_length = float(tip_taper_length)
        self.tip_radius_factor = float(tip_radius_factor)
        self.tip_radius = self.radius * self.tip_radius_factor

        # `curvature` is the fraction of a circle the arc spans (see the presets
        # above). theta_max is the half-angle measured from the apex, so the two
        # endpoints sit +/- theta_max either side of it.
        self.curvature = float(curvature)
        self.theta_max = np.pi * self.curvature
        # Circle radius that puts the two endpoints exactly `chord` apart:
        #   chord = 2 * R * sin(theta_max)  =>  R = (chord/2) / sin(theta_max)
        # At 1/2 circle theta_max = 90 deg, so R = chord/2 exactly.
        self.arc_radius = (self.chord / 2.0) / np.sin(self.theta_max)
        self.total_angle = 2.0 * self.theta_max
        self.segment_angle = self.total_angle / self.n_segments
        # Sagitta: how far the apex stands off the chord.
        # At 1/2 circle this is R (1 - cos 90) = R = chord/2.
        self.apex_offset = self.arc_radius * (1.0 - np.cos(self.theta_max))

        self._obj = ET.fromstring(self._build_body_xml())
        self._get_object_properties()

    # -- geometry ---------------------------------------------------------- #
    def _arc_point(self, phi):
        """Point on the arc at angle ``phi`` from the apex, in the local frame.

        ``phi=0`` is the apex; ``phi=+/-theta_max`` are the two endpoints.
        """
        return np.array([self.arc_radius * np.sin(phi),
                         self.arc_radius * np.cos(phi) - self.arc_radius * np.cos(self.theta_max),
                         0.0])

    def _build_body_xml(self):
        r = self.arc_radius
        rad = self.radius
        geoms = []
        # Two geoms per segment:
        #   * group 0 -- the collision geom. This is what MuJoCo uses for contact
        #     AND for the body's mass/inertia, so it must exist or MuJoCo rejects
        #     the free body ("mass and inertia ... must be larger than mjMINVAL").
        #   * group 1 -- a visual copy, at the same pose and with the visible
        #     colour. robosuite's renderer only draws group-1 geoms, so without
        #     this duplicate the needle is physically present but invisible.
        # (This mirrors what duplicate_collision_geoms=True is supposed to do; it
        # does not fire here because the geoms are built by hand rather than
        # imported, leaving _visual_geoms empty.)
        #
        # The two uses want different things from the segmentation, so they are
        # built with different counts:
        #   * collision can stay coarse -- a handful of capsules gives the pads
        #     something to bite on and keeps the contact solver cheap.
        #   * visuals want MANY more, because a capsule's ends are hemispheres and
        #     neighbouring capsules meet at an angle, so every joint shows as a
        #     little bead. At 20 segments the arc looked like a string of pearls;
        #     the beading falls off as roughly 1/N^2 (measured cap protrusion:
        #     13 um at N=20, 0.2 um at N=160), so the visual arc uses many more
        #     segments and a much smaller overlap to read as a smooth wire.
        seg_angle_col = self.segment_angle
        col_half_len = r * np.sin(seg_angle_col / 2.0) + 0.0006
        solref_attr = ""
        if self.contact_solref is not None:
            solref_attr = f' solref="{self.contact_solref[0]:.6f} {self.contact_solref[1]:.6f}"'

        # Visual segmentation: scale with the needle so small and large needles
        # both come out smooth. One 1-degree step around the arc is fine enough
        # that the residual cap ripple is sub-pixel at normal viewing distance.
        vis_n = max(self.n_segments, int(np.ceil(self.total_angle / np.radians(1.0))))
        seg_angle_vis = self.total_angle / vis_n
        vis_half_len = r * np.sin(seg_angle_vis / 2.0) * 1.10

        def capsule_pose(phi, half_len, rad):
            pt = self._arc_point(phi)
            # Capsule axis along the arc tangent. The tangent at angle phi is
            # (cos phi, -sin phi, 0); a capsule is built along local z, so we
            # rotate z onto that tangent -- a rotation about y by (phi - 90deg).
            ang = phi - np.pi / 2.0
            quat = (np.cos(ang / 2.0), 0.0, np.sin(ang / 2.0), 0.0)
            return (
                f'size="{half_len:.6f} {rad:.6f}" '
                f'pos="{pt[0]:.6f} {pt[1]:.6f} 0" '
                f'quat="{quat[0]:.7f} {quat[1]:.7f} {quat[2]:.7f} {quat[3]:.7f}"'
            )

        for i in range(self.n_segments):
            phi = -self.theta_max + (i + 0.5) * seg_angle_col
            geoms.append(
                f'<geom name="seg{i}" type="capsule" '
                f'{capsule_pose(phi, col_half_len, self._segment_radius(phi))} '
                f'rgba="{self._rgba[0]} {self._rgba[1]} {self._rgba[2]} {self._rgba[3]}" '
                f'friction="{self._friction[0]} {self._friction[1]} {self._friction[2]}" '
                f'condim="6" group="0" contype="1" conaffinity="1"{solref_attr}/>'
            )
        for i in range(vis_n):
            phi = -self.theta_max + (i + 0.5) * seg_angle_vis
            geoms.append(
                f'<geom name="seg{i}_vis" type="capsule" '
                f'{capsule_pose(phi, vis_half_len, self._segment_radius(phi))} '
                f'rgba="{self._rgba[0]} {self._rgba[1]} {self._rgba[2]} {self._rgba[3]}" '
                f'group="1" contype="0" conaffinity="0"/>'
            )
        return (
            '<body name="root" pos="0 0 0" quat="1 0 0 0">'
            '<joint name="joint0" type="free"/>' + "".join(geoms) + "</body>"
        )

    def _segment_radius(self, phi):
        """Wire radius at arc angle ``phi`` (0 = apex, +/-theta_max = the tips).

        The needle is UNIFORM except for a taper at the pointed end. Real suture
        needles are not "thin in the middle": the middle/body is the stoutest part
        (that is what a needle holder grips) and only the sharpened tip tapers.
        So the taper here applies to the LAST few millimetres of the tip end.

        The taper is deliberately confined to ``tip_taper_length`` of the tip --
        well inside the reach of the grippers, which bite 26-40 mm in from the
        endpoint. Keeping the grasp zone at full diameter means the tuned grasp
        parameters (inset, z-bias, friction) stay valid.
        """
        if self.tip_taper_length <= 0.0:
            return self.radius
        # Arc distance from the tip (phi = -theta_max is the tail/tip end).
        arc_from_tip = (phi + self.theta_max) * self.arc_radius
        if arc_from_tip >= self.tip_taper_length:
            return self.radius
        # Straight taper from tip_radius at the very end to full radius, then a
        # small blunt cap so the tip is never a zero-radius point (a degenerate
        # capsule would be rejected by MuJoCo).
        t = max(arc_from_tip, 0.0) / self.tip_taper_length
        rad = self.tip_radius + (self.radius - self.tip_radius) * t
        return max(rad, self.tip_radius)

    # -- MujocoObject interface -------------------------------------------- #
    def get_obj(self):
        return self._obj

    def exclude_from_prefixing(self, inp):
        return False

    @property
    def bottom_offset(self):
        # The arc is flat in the local xy-plane, so its lowest point is the wire
        # underside regardless of where the arc sits laterally.
        return np.array([0.0, 0.0, -self.radius])

    @property
    def top_offset(self):
        return np.array([0.0, 0.0, self.radius])

    @property
    def horizontal_radius(self):
        return self.chord / 2.0 + self.radius

    def get_bounding_box_half_size(self):
        return np.array([self.chord / 2.0 + self.radius,
                         self.apex_offset + self.radius,
                         self.radius])

    # -- named points, in the local frame ---------------------------------- #
    @property
    def apex_local(self):
        return np.array([0.0, self.apex_offset, 0.0])

    def endpoint_local(self, sign):
        """Local position of the endpoint at ``sign * chord/2`` along the chord."""
        return np.array([sign * self.chord / 2.0, 0.0, 0.0])


class FixedPostObject(MujocoObject):
    """A fixed (joint-less) box, used as a needle-holder post.

    ``pos`` is the box *centre*; the box is a plain MuJoCo ``box`` geom with
    half-extents ``size``.
    """

    def __init__(self, name, size, pos, rgba=(0.55, 0.58, 0.66, 1.0), friction=(1.0, 0.5, 1e-4)):
        super().__init__(obj_type="all", duplicate_collision_geoms=True)
        self._name = name
        self._size = np.array(size, dtype=float)
        body = (
            f'<body name="root" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}">'
            f'<geom name="geom" type="box" '
            f'size="{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}" '
            f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" '
            f'friction="{friction[0]} {friction[1]} {friction[2]}" condim="6" '
            f'group="0" contype="1" conaffinity="1"/>'
            f'<geom name="geom_vis" type="box" '
            f'size="{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}" '
            f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" '
            f'group="1" contype="0" conaffinity="0"/>'
            "</body>"
        )
        self._obj = ET.fromstring(body)
        self._get_object_properties()

    def get_obj(self):
        return self._obj

    def exclude_from_prefixing(self, inp):
        return False

    @property
    def bottom_offset(self):
        return np.array([0.0, 0.0, -self._size[2]])

    @property
    def top_offset(self):
        return np.array([0.0, 0.0, self._size[2]])

    @property
    def horizontal_radius(self):
        return float(max(self._size[0], self._size[1]))

    def get_bounding_box_half_size(self):
        return np.array(self._size)


# --------------------------------------------------------------------------- #
# Environment                                                                 #
# --------------------------------------------------------------------------- #
class TwoArmCurvedNeedleHandover(TwoArmHandover):
    """Two-arm handover of a curved surgical needle.

    Args:
        robots (str or list of str): same semantics as ``TwoArmHandover``.
        needle_radius (float): wire radius in meters.
        needle_chord (float): chord length in meters.
        n_segments (int): capsule segments approximating the arc.
        needle_rgba (4-tuple): needle colour.
        needle_friction (3-tuple): needle MuJoCo friction.
        pad_half_width_factor (float): each pad's collision half-width across the
            closing direction is this multiple of ``needle_radius``. A closed
            gripper (Panda travel ~0.0375 m per finger from open to closed at
            these widths) leaves a face gap of roughly
            ``2 * pad_half_width_factor * needle_radius``; factor 0.9 makes that
            gap ~1.8x the wire radius, i.e. a genuine pinch that still leaves the
            wire a hair of clearance so it is not crushed out of the pads.
        **kwargs: forwarded to ``TwoArmHandover`` (``env_configuration``,
            ``has_renderer``, ``controller_configs``, ...).
    """

    def __init__(
        self,
        robots,
        needle_radius=0.0050,
        needle_chord=0.14,
        curvature=0.375,
        tip_taper_length=0.015,
        tip_radius_factor=0.45,
        n_segments=20,
        needle_rgba=(0.85, 0.0, 0.85, 1.0),
        needle_friction=(1.0, 0.5, 1e-4),
        pad_half_width_factor=0.9,
        # Optional real-scale contact tuning. contact_solref is applied to the
        # needle AND pad geoms; gripper_force_max overrides the mass-scaled
        # clamp force. Both default to the legacy behaviour.
        contact_solref=None,
        gripper_force_max=None,
        # Visual-only slim jaws (needle-driver style). The stock Panda finger
        # meshes are ~16 mm wide; on a 24 mm needle with the two pinch sites
        # ~9 mm apart they interpenetrate visually by up to 12.7 mm, even though
        # the collision pads (and all collision monitoring) report no contact
        # because the finger-body shells are disabled. Hiding the wide finger
        # meshes and drawing slim shafts removes that visual clipping without
        # changing any physics.
        slim_finger_visuals=False,
        # Needle-holder post geometry. Defaults are the values tuned for the
        # 14-21 cm needles; they must be scaled down for a real-size (2-3 cm)
        # needle or the posts sit outside the arc entirely and the needle drops
        # onto the table. Pass explicit dimensions for a non-default scale.
        post_span=None,
        post_half_x=None,
        post_half_y=None,
        post_half_h=None,
        pad_friction=None,
        parallel_base_dy=0.14,
        parallel_base_xy=((-0.12, -0.10), (0.06, 0.10)),
        parallel_base_yaw=(0.0, 0.0),
        opposed_base_y=0.45,
        # Lift both robot bases by this much [m] (with static pedestals under
        # them) and, optionally, set the half-footprint of those pedestals.
        # Needed by long tool-tip extensions such as the ForceP2 forceps.
        base_lift=0.0,
        pedestal_half_xy=0.12,
        allow_arm_interpenetration=None,
        collide_hands=False,
        needle_y=-0.12,
        table_offset_xy=(0.0, -0.12),
        table_full_size=(0.8, 0.6, 0.05),
        table_true_size=(0.8, 0.6, 0.05),
        suture_pose_weights=None,
        suture_pose_tol=None,
        suture_grasp_fraction_from_tail=1.0 / 3.0,
        placement_initializer=None,
        **kwargs,
    ):
        self.needle_radius = float(needle_radius)
        self.needle_chord = float(needle_chord)
        self.curvature = float(curvature)
        self.tip_taper_length = float(tip_taper_length)
        self.tip_radius_factor = float(tip_radius_factor)
        self.n_segments = int(n_segments)
        self.needle_rgba = needle_rgba
        self.needle_friction = needle_friction
        self.pad_half_width_factor = float(pad_half_width_factor)
        self.contact_solref = contact_solref
        self.gripper_force_max = (None if gripper_force_max is None
                                  else float(gripper_force_max))
        self.slim_finger_visuals = bool(slim_finger_visuals)
        # None => keep the legacy 22 mm / 6 x 8 x 6 mm posts (tuned for the
        # large needles). A real-size needle needs these scaled down.
        self.post_span = None if post_span is None else float(post_span)
        self.post_half_x = None if post_half_x is None else float(post_half_x)
        self.post_half_y = None if post_half_y is None else float(post_half_y)
        self.post_half_h = None if post_half_h is None else float(post_half_h)
        # Base half-spacing per layout. The stock TwoArmHandover puts both bases
        # 0.6 m either side of the table centre, which for a ~0.85 m Panda reach
        # leaves the two workspaces NOT overlapping at all -- there is then no
        # point at which both arms can hold the needle, so a handover is
        # geometrically impossible. These values were found by sweeping each
        # arm's reachable y-range at handover height and picking the spacing
        # where the two ranges actually meet:
        #   opposed  0.60 -> both arms reach the centre line to within 2 mm
        #   parallel 0.14 -> arm0 reaches y in [-0.30, 0.00],
        #                    arm1 reaches y in [ 0.00, 0.30]  (shared point y=0)
        # (parallel at 0.18 leaves a 0.10 m dead band; at 0.10 arm1's workspace
        # collapses, so 0.14 is the usable middle.)
        self.parallel_base_dy = float(parallel_base_dy)
        self.parallel_base_xy = tuple(tuple(float(v) for v in xy) for xy in parallel_base_xy)
        self.parallel_base_yaw = tuple(float(v) for v in parallel_base_yaw)
        # Whether the two robots' arm links may pass through each other. Defaults
        # to on for the parallel layout (where the bases are forced close together
        # and their forearms would otherwise shove each other off target) and off
        # for opposed (where the arms are far apart and never need to overlap).
        if allow_arm_interpenetration is None:
            self.allow_arm_interpenetration = (kwargs.get("env_configuration") == "parallel")
        else:
            self.allow_arm_interpenetration = bool(allow_arm_interpenetration)
        # Keep the wrist/palm collision shells (so the two hands cannot
        # interpenetrate) while still disabling the coarse finger-body shells,
        # which overlap the pads and would block the pinch.  Default is off: the
        # scripted demo needs the extra hand clearance at the 1/3 grasp site.
        self.collide_hands = bool(collide_hands)
        # Pad friction (sliding, torsional, rolling). Higher sliding friction
        # holds the wire better through the release, but in the parallel layout
        # the two grips work much closer together and the extra bite made the
        # approach worse; so each layout gets the value measured best for it
        # (opposed: sliding 10 -> 9/10 vs 8/10 at sliding 3;
        #  parallel: sliding 3 -> 7/10 vs 5/10 at sliding 10).
        if pad_friction is None:
            pad_friction = (3.0, 0.5, 0.05) if self.allow_arm_interpenetration else (10.0, 0.5, 0.2)
        self.pad_friction = tuple(float(v) for v in pad_friction)
        n_robots = len(robots) if isinstance(robots, (list, tuple)) else 1
        # Scalar or one value per robot: a long-tip receiver (ForceP2) needs its
        # base further back so the 0.60 m tool can reach the handover point
        # without folding the wrist into the shoulder.
        if np.isscalar(opposed_base_y):
            self.opposed_base_ys = [float(opposed_base_y)] * n_robots
        else:
            self.opposed_base_ys = [float(v) for v in opposed_base_y]
            if len(self.opposed_base_ys) != n_robots:
                raise ValueError("opposed_base_y must be a scalar or one value per robot")
        # Scalar or one value per robot (a hybrid Panda-giver / ForceP2-receiver
        # run needs different base heights).
        if np.isscalar(base_lift):
            self.base_lifts = [float(base_lift)] * n_robots
        else:
            self.base_lifts = [float(v) for v in base_lift]
            if len(self.base_lifts) != n_robots:
                raise ValueError("base_lift must be a scalar or one value per robot")
        self.pedestal_half_xy = float(pedestal_half_xy)
        self._robot_base_xy = []
        self.pedestals = []
        # ForceP2 grasp lock (see _setup_forcep2_lock)
        self._forcep2_arms = []
        self._forcep2_eq_ids = {}
        self._forcep2_tool_ids = {}
        self._forcep2_site_ids = {}
        self._forcep2_lock = {}
        self._forcep2_blocked = {}
        # ---- suture-scene handover pose constraint (see the constraint block) ----
        # Weights scale each residual into the shaped reward; 0.0 switches a
        # term off. Defaults are modest -- the scripted demo is a baseline, and
        # the pose terms should nudge it, not dominate the grasp/lift stages.
        self.suture_pose_weights = {
            "flat": 0.25,
            "aim": 0.15,
            "grasp": 0.15,
        }
        if suture_pose_weights:
            self.suture_pose_weights.update({k: float(v) for k, v in suture_pose_weights.items()})
        # Tolerances that define a *suture-ready* handover (used by
        # ``suture_ready`` / the demo). Looser than the papers' end-effector
        # tolerances (which are sub-mm for a cable-driven dVRK) because the
        # needle here is a scaled-up 7 mm wire on a stock Panda.
        #   flat  0.10 -> arc plane within ~26 deg of horizontal
        #   aim   0.30 -> tip within ~72 deg of pointing at the receiver
        #   grasp 0.15 -> pinch within ~15% of the needle length of the 1/3 mark
        self.suture_pose_tol = {
            "flat": 0.10,
            "aim": 0.30,
            "grasp": 0.15,
        }
        if suture_pose_tol:
            self.suture_pose_tol.update({k: float(v) for k, v in suture_pose_tol.items()})
        # Target grasp site as a fraction of the TAIL->TIP span: 1/3 of the way
        # up from the blunt thread end, i.e. two thirds from the sharp tip.
        # This is Chiu et al.'s surgeon preset (alpha = 4pi/3, d = 6.5-8 mm):
        # "roughly one third needle length from the suture thread". The end it
        # is measured from is part of the name on purpose -- counting from the
        # tip instead would be a silent half-needle error (see
        # ``needle_grasp_fraction_from_tail``).
        self.suture_grasp_fraction_from_tail = float(suture_grasp_fraction_from_tail)
        # Table position of the needle, in world y. Kept on arm0's side but
        # inside the shared workspace so arm0 can lift it to the handover point.
        self.needle_y = float(needle_y)
        # Tube mass, used to scale the gripper clamp force. MuJoCo's mass is not
        # queryable until the sim is compiled, and _size_gripper_pads runs during
        # model building, so estimate it from the geometry: the arc is a tube of
        # the given wire radius whose length is arc_radius * total_angle, plus
        # the two hemispherical caps. The density constant folds in MuJoCo's
        # default 1000 kg/m^3 and the overlap between neighbouring capsule
        # segments (they are built with a deliberate overlap, which adds mass);
        # it was calibrated so the estimate matches the compiled model for the
        # default needle.
        # NOTE: derived from the SAME curvature formula as CurvedNeedleObject, so
        # a 1/2-circle needle is correctly estimated to be longer (and heavier)
        # than a 3/8-circle one with the same chord.
        theta_max = np.pi * self.curvature
        arc_radius = (self.needle_chord / 2.0) / np.sin(theta_max)
        arc_len = arc_radius * (2.0 * theta_max)
        tube_vol = np.pi * self.needle_radius**2 * arc_len
        cap_vol = (4.0 / 3.0) * np.pi * self.needle_radius**3
        self.needle_mass = 1850.0 * (tube_vol + cap_vol)

        # The parent overwrites self.placement_initializer inside _load_model, so
        # a user-supplied sampler has to be stashed before super().__init__.
        self._user_placement_initializer = placement_initializer
        super().__init__(robots=robots, placement_initializer=placement_initializer, **kwargs)

        # ---- move the table under the arms' shared workspace ----
        # The stock two-arm table is a narrow strip (0.8 x 0.3 m) pushed to
        # y ~ -0.45, i.e. off to one side of where the two Panda bases actually
        # work (around y ~ 0). A needle placed at the arms' handover distance
        # then hangs in mid-air past the table edge -- nothing to pick it up
        # from, and invisible to the default camera. Widen the table in y and
        # centre it on the workspace so the needle genuinely rests on it.
        self.table_offset = [
            float(table_offset_xy[0]),
            float(table_offset_xy[1]),
            self.table_offset[2],
        ]
        self.table_full_size = [float(table_full_size[0]), float(table_full_size[1]), self.table_full_size[2]]
        self.table_true_size = [float(table_true_size[0]), float(table_true_size[1]), self.table_true_size[2]]

    # ------------------------------------------------------------------ #
    # Model                                                               #
    # ------------------------------------------------------------------ #
    def _load_model(self):
        super()._load_model()

        # ---- robot base poses ----
        #
        # The stock TwoArmHandover places both bases 0.6 m either side of the
        # table centre. With a Panda's ~0.85 m reach that leaves each arm unable
        # to get closer than ~0.20 m to the centre line, so the two reachable
        # regions never overlap and no handover point exists between them. A
        # handover needs the arms to be able to *meet*, so the bases are pulled
        # in until their workspaces overlap (verified by sweeping each arm's
        # reachable region; see the module docstring).
        #
        # IMPORTANT -- the two layouts are NOT equally good:
        #
        #   opposed  : bases ~0.9 m apart, facing each other across the table.
        #              Comfortable separation, the arms stay clear of each other,
        #              and both workspaces overlap -- this is the layout to use.
        #
        #   parallel : the arms physically overlap, and no base placement avoids
        #              it. Measured:
        #                * the two workspaces only touch when the bases are within
        #                  ~0.37 m of each other; at 0.44 m+ there is no point
        #                  both arms can reach, so the handover is impossible;
        #                * a Panda forearm (link6) sweeps a 133 mm radius, so two
        #                  of them converging on one needle need ~266 mm of clear
        #                  space between them -- which 0.37 m does not leave once
        #                  both arms angle in toward the same point;
        #                * swept over the whole usable range (0.27 m to 0.51 m),
        #                  the arms stay in contact and the holding arm is shoved
        #                  89-126 mm off its commanded pose. It never reaches 0;
        #                * spreading in y, staggering in x, and mirroring the two
        #                  bases across the workspace were all tried -- mirroring
        #                  breaks arm0's reach (it misses the needle by 0.29 m),
        #                  the other two do not remove the contact.
        #              So the ONLY way to run the parallel handover is to let the
        #              two robots' arm links pass through each other
        #              (allow_arm_interpenetration, on by default here). The
        #              grippers, needle, table and posts all still collide
        #              normally; only robot0-link vs robot1-link pairs are
        #              filtered. That overlap is the visible clipping when the two
        #              arms meet. It is a deliberate trade: the task runs but the
        #              arms overlap. No placement gives both a clean silhouette
        #              and a working handover -- for that, use the opposed layout.
        #
        #   parallel : side-by-side, both facing the table (-x), bases
        #              `parallel_base_xy` plus an optional `parallel_base_yaw`.
        #   opposed  : facing each other, bases `opposed_base_dy` either side of
        #              the centre in y, rotated +/-90 deg so they look inward.
        self._robot_base_xy = []
        if self.env_configuration == "single-robot":
            xpos = np.array(
                self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0]),
                dtype=float,
            )
            xpos[2] = self.base_lifts[0]
            self.robots[0].robot_model.set_base_xpos(xpos)
            self._robot_base_xy.append((float(xpos[0]), float(xpos[1])))
        elif self.env_configuration == "opposed":
            # Facing each other along y, looking inward. x/y place the bases;
            # z is 0 for the stock Panda (the model carries its own mount
            # height) and base_lift for long tip extensions such as ForceP2.
            offsets_y = (-self.opposed_base_ys[0], self.opposed_base_ys[1])
            for i, (robot, rotation, offset_y) in enumerate(zip(
                self.robots, (np.pi / 2, -np.pi / 2), offsets_y
            )):
                rot = np.array((0, 0, rotation))
                base_pos = robot.robot_model.base_xpos_offset["table"](self.table_full_size[0])
                base_pos = np.array(base_pos, dtype=float).copy()
                base_pos[0] = 0.0            # centred over the table in x
                base_pos[1] = offset_y       # pulled in to the shared workspace
                base_pos[2] = self.base_lifts[i]
                robot.robot_model.set_base_xpos(base_pos)
                robot.robot_model.set_base_ori(rot)
                self._robot_base_xy.append((float(base_pos[0]), float(base_pos[1])))
        else:  # "parallel"
            # Side by side on the -x side of the table. `parallel_base_xy` gives
            # each base's (x, y) offset from the default table position, and
            # `parallel_base_yaw` an optional per-arm rotation about z, so the
            # pair can be placed (and aimed) so their workspaces meet.
            for i, (robot, (dx, dy), yaw) in enumerate(
                zip(self.robots, self.parallel_base_xy, self.parallel_base_yaw)
            ):
                base_pos = robot.robot_model.base_xpos_offset["table"](self.table_full_size[0])
                base_pos = np.array(base_pos, dtype=float).copy()
                base_pos[0] += dx
                base_pos[1] += dy
                base_pos[2] = self.base_lifts[i]
                robot.robot_model.set_base_xpos(base_pos)
                if yaw != 0.0:
                    robot.robot_model.set_base_ori(np.array([0.0, 0.0, yaw]))
                self._robot_base_xy.append((float(base_pos[0]), float(base_pos[1])))

        # ---- arena ----
        mujoco_arena = TableArena(
            table_full_size=self.table_true_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])
        mujoco_arena.set_camera(
            camera_name="agentview",
            pos=[0.8894354364730311, -3.481824231498976e-08, 1.7383813133506494],
            quat=[0.6530981063842773, 0.2710406184196472, 0.27104079723358154, 0.6530979871749878],
        )
        # A view that actually shows the needle's ARC. The needle lies flat: its
        # arc is in the horizontal plane (both endpoints and the apex sit at the
        # same height), so the stock side-on agentview looks at it edge-on and the
        # curve reads as a nearly straight line. This camera looks almost straight
        # DOWN, which is the only angle that opens the arc into a visible C.
        # It reuses the orientation of the arena's stock `birdview` (a proven
        # straight-down view), just placed over the needle and much closer. A
        # small fovy keeps the needle large in frame.
        # Close top-down view, framed on the needle while it rests on its posts.
        # This is the angle that shows the arc (from the side it reads as a
        # straight line). Caveat: it looks straight down, so once the arms move in
        # to grasp, their grippers sit over the needle and hide it -- use the
        # stock `agentview` to watch the handover itself, this one to see the
        # needle's shape. Height/fovy are a compromise: too close and a big
        # 1/2-circle needle runs off frame, too high and a robot arm fills it.
        mujoco_arena.set_camera(
            camera_name="needleview",
            pos=[0.0, -0.121, 1.20],
            quat=[0.7071068, 0.0, 0.0, 0.7071068],
            camera_attribs={"fovy": "26"},
        )
        # Close 3/4 view framed on the handover point, for real-size needles:
        # the stock agentview is too far away and needleview looks straight down
        # (the arms hide the needle). Aimed at (0, -0.05, 1.02).
        mujoco_arena.set_camera(
            camera_name="handoverview",
            pos=[0.80, -0.55, 1.45],
            quat=[0.7356227, 0.4731371, 0.2622351, 0.4077172],
            camera_attribs={"fovy": "40"},
        )
        # Tight top-down on the resting needle, for real-size needles: the arc is
        # only ~24 mm, so the stock needleview renders it as a few dozen pixels.
        mujoco_arena.set_camera(
            camera_name="needlegraspview",
            pos=[0.0, -0.121, 0.92],
            quat=[0.7071068, 0.0, 0.0, 0.7071068],
            camera_attribs={"fovy": "20"},
        )
        # ---- the needle ----
        self.needle = CurvedNeedleObject(
            name="needle",
            radius=self.needle_radius,
            chord=self.needle_chord,
            curvature=self.curvature,
            tip_taper_length=self.tip_taper_length,
            tip_radius_factor=self.tip_radius_factor,
            n_segments=self.n_segments,
            rgba=self.needle_rgba,
            friction=self.needle_friction,
            contact_solref=self.contact_solref,
        )

        # ---- needle holder: two posts under the arc, either side of the apex ----
        # The posts are built AROUND the needle's resting pose: they are placed
        # at the needle's local chord offsets, then rotated by the same yaw the
        # needle receives in _reset_internal. So they always sit under the arc
        # whichever layout is active, and both endpoints stay free-hanging.
        table_z = self.table_offset[2]
        post_half_h = 0.006 if self.post_half_h is None else self.post_half_h
        post_half_x = 0.006 if self.post_half_x is None else self.post_half_x  # ALONG chord
        post_half_y = 0.008 if self.post_half_y is None else self.post_half_y  # ACROSS chord
        post_span = 0.022 if self.post_span is None else self.post_span      # +/- along chord
        post_center_z = table_z + post_half_h  # top face at table + 2*half_h
        self._post_center_z = post_center_z
        self._post_arc_underside_z = table_z + 2.0 * post_half_h + self.needle_radius

        yaw = self._needle_yaw()
        # 2D rotation of the local (chord, lateral) axes into world (x, y).
        c, s = np.cos(yaw), np.sin(yaw)
        rot2 = np.array([[c, -s], [s, c]])
        self.supports = []
        for sign, sign_name in ((+1, "a"), (-1, "b")):
            local_xy = np.array([sign * post_span, self._post_top_sagitta(sign * post_span)])
            world_xy = rot2 @ local_xy
            # Shift every post to the needle's table spot (same shift the needle
            # gets in _reset_internal), so holder and needle stay together.
            world_xy[1] += self.needle_y
            # The box's own half-extents rotate with it too: along-chord follows
            # the chord direction, across-chord the lateral direction.
            if abs(np.sin(yaw)) < 0.5:  # chord roughly along world x
                size = (post_half_x, post_half_y, post_half_h)
            else:                        # chord roughly along world y
                size = (post_half_y, post_half_x, post_half_h)
            self.supports.append(
                FixedPostObject(
                    name=f"needle_post{sign_name}",
                    size=size,
                    pos=(world_xy[0], world_xy[1], post_center_z),
                )
            )
        self.support = self.supports[0]

        # ---- placement sampler ----
        # The needle is placed (nearly) deterministically on its posts; the tiny
        # jitter keeps multi-seed runs from being bit-identical without ever
        # walking the wire off a post.
        if self._user_placement_initializer is not None:
            self._user_placement_initializer.reset()
            self._user_placement_initializer.add_objects(self.needle)
            self.placement_initializer = self._user_placement_initializer
        else:
            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=self.needle,
                x_range=[-0.004, 0.004],
                y_range=[0.0, 0.0],
                rotation=0.0,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=np.array([0.0, 0.0, 0.0]),
                rng=self.rng,
            )

        # ---- pedestals for lifted bases ----
        # A long tool tip (ForceP2: ~0.60 m from the Panda flange to the pinch)
        # needs the arm above the table.  Each lifted base gets a static box
        # under it so the robot does not visually float.
        self.pedestals = []
        for i, (bx, by) in enumerate(self._robot_base_xy):
            lift = self.base_lifts[i]
            if lift <= 1e-6:
                continue
            self.pedestals.append(
                FixedPostObject(
                    name=f"robot_pedestal{i}",
                    size=(self.pedestal_half_xy, self.pedestal_half_xy, lift / 2.0),
                    pos=(bx, by, lift / 2.0),
                    rgba=(0.30, 0.32, 0.36, 1.0),
                )
            )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.needle] + self.supports + self.pedestals,
        )

        self._setup_forcep2_lock()

        self._disable_robot_collision_shells()
        self._size_gripper_pads()
        if self.slim_finger_visuals:
            self._slim_finger_visuals()

    # -- helper: the arc's underside height at a given chord offset --------- #
    def _post_top_sagitta(self, chord_offset):
        """Lateral (local +y) offset of the arc's *lower* surface at ``chord_offset``.

        A post is a box whose top face must meet the arc's underside. Because the
        arc bulges in +y, top faces at a chord offset ``c`` have to be displaced
        in +y by the sagitta at that offset; this returns that displacement so
        both posts line up with the wire.
        """
        # Circle centre is at (0, -(arc_radius - apex_offset)) in local coords;
        # solve for y on the circle at x = chord_offset.
        cy = -(self.needle.arc_radius - self.needle.apex_offset)
        dx = chord_offset
        inner = self.needle.arc_radius**2 - dx**2
        y = cy + np.sqrt(max(inner, 0.0))
        return float(y)

    def _needle_yaw(self):
        """World yaw (rotation about z) applied to the needle at reset.

        The needle lies flat with its chord perpendicular to the pad closing
        direction: along world x for the parallel layout (pads close along y)
        and along world y for the opposed one (pads close along x). The posts
        reuse this same yaw so holder and needle always agree.

        This yaw also fixes which arm is offered the sharp TIP. In the opposed
        layout the tip ends up on arm1's side (measured tip_response = +1.0 at
        reset), which is the surgical arrangement the papers want -- and it
        matters that it is set here rather than by the policy, because the
        giving arm cannot roll a thin pinched wire (a full-scale wrist-yaw
        command leaves the needle's heading unchanged).
        """
        return 0.0 if self.env_configuration == "parallel" else -np.pi / 2.0

    # ------------------------------------------------------------------ #
    # ForceP2 grasp lock                                                  #
    # ------------------------------------------------------------------ #
    #
    # A 0.30 mm (4 mg) suture wire is below the reliable contact-model scale:
    # even with 0.15 mm of pad interference and friction 10, the wire can roll
    # or be dragged out of the flat dVRK jaws while the arm moves.  Real needle
    # drivers hold the wire by a serrated, self-locking jaw, which a plane-plane
    # MuJoCo contact does not reproduce.  We therefore add an explicit weld
    # equality (the standard "grasp lock" simplification) that is switched on
    # when the ForceP2 jaws are closed with the wire between them, and off when
    # the jaws open.  Silhouette, jaw motion, contact geoms, and _check_grasp
    # are untouched; only the holding force is made reliable.
    def _setup_forcep2_lock(self):
        self._forcep2_arms = [
            i
            for i, robot in enumerate(self.robots)
            if robot.gripper.get("right") is not None
            and type(robot.gripper["right"]).__name__.startswith("Forcep2")
        ]
        self._forcep2_lock = {i: False for i in self._forcep2_arms}
        self._forcep2_blocked = {i: False for i in self._forcep2_arms}
        if not self._forcep2_arms:
            return
        equality = find_elements(root=self.model.root, tags="equality", return_first=True)
        if equality is None:
            equality = ET.SubElement(self.model.root, "equality")
        for i in self._forcep2_arms:
            gripper = self.robots[i].gripper["right"]
            ET.SubElement(
                equality,
                "weld",
                {
                    "name": f"forcep2_lock{i}",
                    # MuJoCo's weld equality is stable when body1 is the fixed
                    # reference (the tool) and body2 the free body (the needle);
                    # the reverse order does not converge.
                    "body1": gripper.naming_prefix + "wrist_link",
                    "body2": self.needle.root_body,
                    "active": "false",
                    "solref": "0.002 1",
                    "solimp": "0.95 0.99 0.001",
                },
            )

    @staticmethod
    def _quat_mul(a, b):
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ]
        )

    @staticmethod
    def _quat_inv(q):
        return np.array([q[0], -q[1], -q[2], -q[3]])

    @classmethod
    def _quat_rot(cls, q, v):
        return cls._quat_mul(cls._quat_mul(q, np.array([0.0, *v])), cls._quat_inv(q))[1:]

    def _engage_forcep2_lock(self, i):
        # Two rigid welds on the same needle would fight each other.  The
        # instant the receiving tool locks, hand the wire over from the giver.
        for j in list(self._forcep2_arms):
            if j != i and self._forcep2_lock.get(j, False):
                self._release_forcep2_lock(j)
                # Do not let the giving tool re-grab the wire it just handed
                # over until its jaws have actually opened.
                self._forcep2_blocked[j] = True
        eq_id = self._forcep2_eq_ids[i]
        needle_body = self.needle_body_id
        tool_body = self._forcep2_tool_ids[i]
        p_tool = np.array(self.sim.data.body_xpos[tool_body])
        q_tool = np.array(self.sim.data.body_xquat[tool_body])
        p_needle = np.array(self.sim.data.body_xpos[needle_body])
        q_needle = np.array(self.sim.data.body_xquat[needle_body])
        q_tool_inv = self._quat_inv(q_tool)
        # weld relpose = pose of body2 (needle) in body1 (tool) frame.
        rel_pos = self._quat_rot(q_tool_inv, p_needle - p_tool)
        rel_quat = self._quat_mul(q_tool_inv, q_needle)
        # mjNEQDATA layout: [0:3] unused arithmetic anchor, [3:6] relpos,
        # [6:10] relquat (wxyz), [10] torquescale.
        self.sim.model.eq_data[eq_id][3:6] = rel_pos
        self.sim.model.eq_data[eq_id][6:10] = rel_quat
        self.sim.model.eq_data[eq_id][10] = 1.0
        self.sim.data.eq_active[eq_id] = 1
        self._forcep2_lock[i] = True
        if getattr(self, "_forcep2_debug", False):
            print(
                f"  [forcep2] arm{i} lock ON eq={eq_id} active={self.sim.data.eq_active[eq_id]} "
                f"relp={np.round(rel_pos, 5)} needle={np.round(p_needle, 5)} tool={np.round(p_tool, 5)}"
            )

    def _release_forcep2_lock(self, i):
        eq_id = self._forcep2_eq_ids.get(i)
        if eq_id is not None:
            self.sim.data.eq_active[eq_id] = 0
        self._forcep2_lock[i] = False

    def _update_forcep2_locks(self):
        for i in self._forcep2_arms:
            eq_id = self._forcep2_eq_ids.get(i)
            if eq_id is None:
                continue
            gripper = self.robots[i].gripper["right"]
            command = float(gripper.current_action[0])
            if self._forcep2_lock.get(i, False):
                if command < -0.2:
                    self._release_forcep2_lock(i)
                continue
            if self._forcep2_blocked.get(i, False):
                if command < -0.2:
                    self._forcep2_blocked[i] = False
                continue
            # Only lock when the jaws are commanded shut and are actually shut.
            if command < 0.9:
                continue
            jaw_q = self.sim.data.qpos[self.robots[i]._ref_gripper_joint_pos_indexes["right"]]
            if np.max(np.abs(jaw_q)) > 0.05:
                continue
            site = np.array(self.sim.data.site_xpos[self._forcep2_site_ids[i]])
            gap = np.linalg.norm(self.sim.data.geom_xpos[self.needle_geom_ids] - site, axis=1).min()
            if gap > 0.015:
                continue
            self._engage_forcep2_lock(i)

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        if self._forcep2_arms:
            self._update_forcep2_locks()

    # -- helper: strip the kinematic blockers ------------------------------- #
    def _disable_robot_collision_shells(self):
        """Turn off palm, wrist and finger-body collision geoms on both robots.

        These are coarse collision stand-ins for the hand shell. Two arms
        working 10 cm apart on the same object overlap geometrically at every
        reachable pinch, and their shells would block the approach long before
        the pads touch the wire. The pads keep their collision and make the real
        contact, so the pinch physics is unaffected.
        """
        for geom in self.model.root.iter("geom"):
            nm = geom.get("name", "")
            if not nm.endswith("_collision"):
                continue
            is_shell = (
                nm.endswith("hand_collision")
                or ("link7" in nm)
                or ("finger" in nm and "pad" not in nm)
            )
            if self.collide_hands:
                # keep wrist + palm collisions; only the finger-body shells
                # (coarse stand-ins around the pads) are disabled
                disable = ("finger" in nm and "pad" not in nm)
            else:
                disable = is_shell
            if disable:
                geom.set("contype", "0")
                geom.set("conaffinity", "0")

        if self.allow_arm_interpenetration:
            self._separate_arm_collision_groups()

    def _separate_arm_collision_groups(self):
        """Stop the two robots' arm links from colliding with each other.

        In the parallel layout the two Panda bases are only ~0.27 m apart (they
        must be, or their workspaces never overlap -- see the base-placement
        note in _load_model). At that distance the forearms and wrists of the two
        arms physically intersect whenever both reach for the needle, and the
        resulting contact force shoves the holding arm aside: measured, the
        supporting arm is pushed up to ~14 cm off its commanded pose, dragging
        the needle with it, so the receiving arm can never close on it.

        A real pair of arms would plan around this; a scripted policy cannot.
        Since this collision carries no information the task needs -- the needle
        is still held by real pad contact, and both arms still collide normally
        with the table, the posts and the needle -- the two robots' *arm links*
        are put in separate collision groups here so they pass through each
        other. Everything else is untouched.

        Implemented with MuJoCo's contact bitmasks. A pair collides iff
        ``(contype1 & conaffinity2) | (contype2 & conaffinity1)`` is non-zero, so
        both robots' link geoms must (a) still collide with everything that is
        not the other robot, and (b) not collide with each other. Using
        disjoint BIT pairs:
            * common geometry (table, needle, posts): contype 1, conaffinity 1
            * robot0 links: contype 2, conaffinity 1 | 2
            * robot1 links: contype 4, conaffinity 1 | 4
        Cross-checks: r0 vs r1 -> (2 & 5) | (4 & 3) = 0 | 0 = 0  (no collision);
        r0 vs common -> (2 & 1) | (1 & 3) != 0                    (collides);
        r0 vs r0     -> (2 & 3) != 0                              (collides).
        """
        for geom in self.model.root.iter("geom"):
            nm = geom.get("name", "") or ""
            if nm.startswith("robot0_link"):
                geom.set("contype", "2")
                geom.set("conaffinity", "3")      # bit0 (common) | bit1 (robot0)
            elif nm.startswith("robot1_link"):
                geom.set("contype", "4")
                geom.set("conaffinity", "5")      # bit0 (common) | bit2 (robot1)

    # -- helper: shrink the pads to the wire -------------------------------- #
    def _size_gripper_pads(self):
        """Set each pad's collision half-width across the closing direction.

        The stock Panda pad is 16 mm across the closing direction: even fully
        shut its faces are 8 mm apart, so a thin wire rattles between them (and
        the arm's ``forcerange`` is too weak to squeeze them together further).
        Shrinking the pad width closes that gap down to roughly the wire
        diameter, turning the pinch into real face contact that survives
        transport and the post-release swing. Only the collision half-width is
        changed; the pad's length/height and the visual mesh are untouched.
        """
        half_w = self.pad_half_width_factor * self.needle_radius
        for geom in self.model.root.iter("geom"):
            if not geom.get("name", "").endswith("pad_collision"):
                continue
            size = geom.get("size", "").split()
            if len(size) == 3:
                size[0] = f"{half_w:.6f}"
                geom.set("size", " ".join(size))
            # Grippier faces so the wire cannot roll out of the pinch; the stock
            # pad's rolling friction (1e-4) is far too low for a round wire, and
            # a real needle driver is cross-serrated for exactly this reason.
            # The value is chosen per layout in __init__ (see pad_friction).
            geom.set("friction", "{} {} {}".format(*self.pad_friction))
            if self.contact_solref is not None:
                geom.set("solref", f"{self.contact_solref[0]:.6f} "
                                   f"{self.contact_solref[1]:.6f}")

        # Scale the clamp force with the needle's mass. The needle's mass grows
        # with volume, i.e. as radius^2 * chord, so a scaled-up needle can be
        # several times heavier and would otherwise slip out of the pads during
        # the handover and the lift that follows. The stock gripper actuators top
        # out at +/-20 N, which is only just enough for the default needle.
        #
        # Note: the gripper actuators are <position> children *inside* the
        # <actuator> container, not the container itself -- iterating "actuator"
        # yields only the (nameless) container and silently does nothing.
        ref_mass = 0.0269                      # default needle's mass (kg)
        mass = self.needle_mass or ref_mass
        if self.gripper_force_max is not None:
            force = self.gripper_force_max
        else:
            force = float(np.clip(20.0 * max(mass, ref_mass) / ref_mass, 20.0, 120.0))
        for container in self.model.root.iter("actuator"):
            for actuator in container:
                nm = actuator.get("name", "") or ""
                joint = actuator.get("joint", "") or ""
                if "gripper" in nm or "finger_joint" in joint:
                    actuator.set("forcelimited", "true")
                    actuator.set("forcerange", f"-{force:.1f} {force:.1f}")

    # -- helper: needle-driver-style visual jaws ---------------------------- #
    def _slim_finger_visuals(self):
        """Hide the wide stock finger meshes and draw slim visual jaws.

        Physics is untouched: the pinch is still made by the pad collision
        geoms, whose size/pose are not changed (the pads are moved to render
        group 1 so they stay visible). Only the bulky finger-body meshes -- whose
        collision shells are already disabled -- are hidden, and a 3 mm shaft is
        drawn from each fingertip back toward the hand. On a real-size needle
        this removes the visible finger-on-finger interpenetration.
        """
        for geom in self.model.root.iter("geom"):
            nm = geom.get("name", "") or ""
            if ("finger1_visual" in nm or "finger2_visual" in nm or
                    "finger1_collision" in nm or "finger2_collision" in nm):
                geom.set("rgba", "0 0 0 0")       # hide the wide finger mesh
            elif nm.endswith("pad_collision"):
                geom.set("group", "1")            # keep the real jaw visible

        for body in self.model.root.iter("body"):
            nm = body.get("name", "") or ""
            if nm.endswith("_finger_joint1_tip") or nm.endswith("_finger_joint2_tip"):
                base = nm[:-len("_tip")]
                ET.SubElement(body, "geom", {
                    "name": base + "_slim_visual",
                    "type": "box",
                    "size": "0.0010 0.0010 0.0300",
                    "pos": "0 0 -0.0280",          # from fingertip back to the hand
                    "rgba": "0.55 0.55 0.58 1",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                })

    # ------------------------------------------------------------------ #
    # Reset                                                               #
    # ------------------------------------------------------------------ #
    def _reset_internal(self):
        super()._reset_internal()

        # Lay the needle flat on its posts: arc plane horizontal, chord
        # perpendicular to the pad closing direction so a top-down pinch closes
        # across the wire.
        #   parallel : pads close along world y -> chord along world x (no rotation)
        #   opposed  : pads close along world x -> chord along world y (-90 deg z)
        needle = self.needle
        joint_name = needle.joints[0]
        jnt_id = self.sim.model.joint_name2id(joint_name)
        addr = self.sim.model.jnt_qposadr[jnt_id]
        pos = np.array(self.sim.data.qpos[addr : addr + 3])

        jitter = float(self.rng.uniform(-0.003, 0.003))  # along the chord
        yaw = self._needle_yaw()
        if self.env_configuration == "parallel":
            # chord along world x -> the lateral (world y) position is fixed at
            # the needle spot; jitter runs along the chord in x.
            pos[0] = jitter
            pos[1] = self.needle_y
        else:
            # chord along world y -> jitter runs along the chord in y.
            pos[0] = 0.0
            pos[1] = self.needle_y + jitter
        quat = T.convert_quat(
            np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)]), to="wxyz"
        )
        # Drop the arc squarely onto the post tips (a hair above, so it settles
        # onto them instead of being spawned intersecting them).
        pos[2] = self._post_arc_underside_z + 0.0005
        self.sim.data.set_joint_qpos(joint_name, np.concatenate([pos, quat]))
        # A reset must never leave a stale grasp weld on the needle.
        for i in self._forcep2_arms:
            self._release_forcep2_lock(i)
            self._forcep2_blocked[i] = False

    # ------------------------------------------------------------------ #
    # References                                                          #
    # ------------------------------------------------------------------ #
    def _setup_references(self):
        TwoArmEnv._setup_references(self)
        self.needle_body_id = self.sim.model.body_name2id(self.needle.root_body)
        self.needle_geom_ids = [self.sim.model.geom_name2id(g) for g in self.needle.contact_geoms]
        self.table_top_id = self.sim.model.site_name2id("table_top")
        # ForceP2 grasp-lock equalities (added in _load_model)
        import mujoco

        for i in self._forcep2_arms:
            eq_id = mujoco.mj_name2id(
                self.sim.model._model, mujoco.mjtObj.mjOBJ_EQUALITY, f"forcep2_lock{i}"
            )
            if eq_id < 0:
                raise RuntimeError(f"ForceP2 grasp-lock equality for arm {i} was not compiled")
            self._forcep2_eq_ids[i] = eq_id
            gripper = self.robots[i].gripper["right"]
            self._forcep2_tool_ids[i] = self.sim.model.body_name2id(
                gripper.naming_prefix + "wrist_link"
            )
            self._forcep2_site_ids[i] = self.robots[i].eef_site_id["right"]

    # ------------------------------------------------------------------ #
    # Observables                                                         #
    # ------------------------------------------------------------------ #
    def _setup_observables(self):
        observables = TwoArmEnv._setup_observables(self)

        if self.use_object_obs:
            modality = "object"

            @sensor(modality=modality)
            def needle_pos(obs_cache):
                return np.array(self._needle_pos)

            @sensor(modality=modality)
            def needle_quat(obs_cache):
                return np.array(self._needle_quat)

            @sensor(modality=modality)
            def needle_xpos(obs_cache):
                return np.array(self._needle_xpos)

            # Suture-scene pose residuals, so a learned policy can observe how
            # far the presented needle is from the surgeon's pre-throw pose
            # (flat arc plane, tip at the receiver, 1/3-back grasp site).
            @sensor(modality=modality)
            def needle_suture_pose(obs_cache):
                err = self.suture_pose_error()
                return np.array([err["flat"], err["aim"], err["grasp"]])

            sensors = [needle_pos, needle_quat, needle_xpos, needle_suture_pose]
            names = [s.__name__ for s in sensors]

            arm_sensor_fns = []
            if self.env_configuration == "single-robot":
                prefixes = [
                    self.robots[0].robot_model.naming_prefix + "right_",
                    self.robots[0].robot_model.naming_prefix + "left_",
                ]
                arm_sensor_fns = [
                    self._get_obj_eef_sensor(pf, "needle_xpos", f"gripper{i}_to_needle", modality)
                    for i, pf in enumerate(prefixes)
                ]
            else:
                robot_arm_prefixes = [self._get_arm_prefixes(r, include_robot_name=False) for r in self.robots]
                robot_full_prefixes = [self._get_arm_prefixes(r, include_robot_name=True) for r in self.robots]
                for i, (arm_prefixes, full_prefixes) in enumerate(zip(robot_arm_prefixes, robot_full_prefixes)):
                    arm_sensor_fns += [
                        self._get_obj_eef_sensor(full_pf, "needle_xpos", f"{arm_pf}gripper{i}_to_needle", modality)
                        for arm_pf, full_pf in zip(arm_prefixes, full_prefixes)
                    ]
            sensors += arm_sensor_fns
            names += [s.__name__ for s in arm_sensor_fns]

            for name, s in zip(names, sensors):
                observables[name] = Observable(name=name, sensor=s, sampling_rate=self.control_freq)

        return observables

    # ------------------------------------------------------------------ #
    # Task info / success / reward                                        #
    # ------------------------------------------------------------------ #
    def _gripper_by_index(self, i):
        if self.env_configuration == "single-robot":
            return self.robots[0].gripper["right" if i == 0 else "left"]
        return self.robots[i].gripper

    def _arm_is_holding(self, i):
        """Whether arm ``i`` is genuinely pinching the needle.

        Passing the gripper *model* makes ``_check_grasp`` resolve its
        ``left_fingerpad`` / ``right_fingerpad`` geom groups for us and require
        **both** pads to be in contact, which is exactly the "pinched, not just
        touched" test this task needs. (Passing bare geom-name lists instead
        would silently never match, because the real pad geoms are named
        ``gripper0_right_finger{1,2}_pad_collision``.)

        A ForceP2 arm reports holding while its grasp lock is engaged; the
        lock is exactly the reliable version of "both pads pinching the wire"
        for a sub-millimetre needle.
        """
        if self._forcep2_lock.get(i, False):
            return True
        return self._check_grasp(gripper=self._gripper_by_index(i), object_geoms=self.needle)

    def _get_task_info(self):
        """Return ``(arm0_holding, arm1_holding, needle_lowest_z, table_z)``.

        The needle's lowest point is the lowest segment centre minus the wire
        radius, which is exact for a lying-flat arc.
        """
        needle_height = float(
            np.min(self.sim.data.geom_xpos[self.needle_geom_ids][:, 2]) - self.needle_radius
        )
        table_height = float(self.sim.data.site_xpos[self.table_top_id][2])
        return self._arm_is_holding(0), self._arm_is_holding(1), needle_height, table_height

    def _check_success(self):
        """Success: arm1 alone holds the needle, clear of the table.

        This is the bare geometric hand-off. The suture-scene pose constraint is
        checked separately by ``suture_ready`` (and folded into the reward), so
        that callers can distinguish "handed over" from "handed over in a pose
        the receiving arm can take into a stitch".
        """
        arm0_holding, arm1_holding, needle_height, table_height = self._get_task_info()
        lifted = (needle_height - table_height) > self.height_threshold
        return bool(arm1_holding and not arm0_holding and lifted)

    def reward(self, action=None):
        """Six-stage curriculum: reach -> grasp -> lift -> present -> mutual -> release.

        The handover stage additionally carries the suture-scene pose terms
        (flat / tip-aim / grasp-site; see the constraint block), so the shaping
        pulls the *presented* needle toward the surgeon's pre-throw pose rather
        than rewarding any orientation that happens to be handed over.
        """
        reward = 0.0

        if self.reward_shaping:
            arm0_holding, arm1_holding, needle_height, table_height = self._get_task_info()
            if needle_height - table_height > self.height_threshold:
                if arm1_holding:
                    reward = 1.5 if arm0_holding else 2.0
                else:
                    reward = 1.0
                    dist = np.linalg.norm(self._gripper_1_to_needle)
                    reward += 0.25 * (1 - np.tanh(dist))
                # Pose shaping applies as soon as the needle is off the table,
                # i.e. through presentation and the hand-off itself. Reward the
                # *satisfaction* (1 - residual), so a well-posed handover gains
                # up to sum(weights) and a badly-posed one gains ~0.
                pose = self.suture_pose_error()
                w = self.suture_pose_weights
                reward += w["flat"] * (1 - pose["flat"])
                reward += w["aim"] * (1 - pose["aim"])
                reward += w["grasp"] * (1 - pose["grasp"])
            else:
                if arm0_holding:
                    reward = 0.5
                else:
                    dist = np.linalg.norm(self._gripper_0_to_needle)
                    reward = 0.25 * (1 - np.tanh(dist))
        else:
            if self._check_success():
                reward = 2.0

        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.0
        return reward

    # ------------------------------------------------------------------ #
    # Convenience properties and world-space geometry helpers             #
    # ------------------------------------------------------------------ #
    @property
    def _needle_pos(self):
        return np.array(self.sim.data.body_xpos[self.needle_body_id])

    @property
    def _needle_quat(self):
        """Orientation as an (x, y, z, w) quaternion."""
        return T.convert_quat(self.sim.data.body_xquat[self.needle_body_id], to="xyzw")

    @property
    def _needle_xpos(self):
        return np.array(self._needle_pos)

    @property
    def _gripper_0_to_needle(self):
        return self._gripper0_to_target(self.needle, target_type="body")

    @property
    def _gripper_1_to_needle(self):
        return self._gripper1_to_target(self.needle, target_type="body")

    def _needle_rot(self):
        """3x3 world rotation matrix of the needle body."""
        return self.sim.data.body_xmat[self.needle_body_id].reshape(3, 3)

    def needle_point_world(self, local_point):
        """Map a point in the needle's local frame to world coordinates."""
        return self._needle_pos + self._needle_rot() @ np.asarray(local_point, dtype=float)

    @property
    def _needle_apex(self):
        """World position of the arc apex (bulge vertex)."""
        return self.needle_point_world(self.needle.apex_local)

    def _needle_endpoint(self, sign):
        """World position of the endpoint at local x = ``sign * chord/2``."""
        return self.needle_point_world(self.needle.endpoint_local(sign))

    def _nearest_endpoint(self, arm):
        """The endpoint nearer to ``arm``'s gripper, in world coordinates."""
        eef = self._eef0_xpos if arm == 0 else self._eef1_xpos
        ends = [self._needle_endpoint(+1.0), self._needle_endpoint(-1.0)]
        return min(ends, key=lambda p: float(np.linalg.norm(p - eef)))

    def pinch_point_world(self, sign, inset=0.0):
        """A graspable point on the arc, ``inset`` metres in from one endpoint.

        ``sign`` picks the endpoint (+1 = local +x end, -1 = the other);
        ``inset=0`` is the bare endpoint. Grabbing a little inside the endpoint
        (a few mm) seats the pads on a full capsule segment instead of the very
        tip sliver, which is what makes the opposed-layout pinch hold.
        """
        chord_off = sign * (self.needle.chord / 2.0 - inset)
        # Solve the arc's lateral offset at that chord position so the returned
        # point lies ON the wire, not on the chord.
        cy = -(self.needle.arc_radius - self.needle.apex_offset)
        inner = self.needle.arc_radius**2 - chord_off**2
        y = cy + np.sqrt(max(inner, 0.0))
        return self.needle_point_world(np.array([chord_off, y, 0.0]))

    def nearest_pinch_point(self, arm, inset=0.0):
        """The pinch point nearer to ``arm``, ``inset`` in from the endpoint."""
        eef = self._eef0_xpos if arm == 0 else self._eef1_xpos
        pts = [self.pinch_point_world(+1.0, inset), self.pinch_point_world(-1.0, inset)]
        return min(pts, key=lambda p: float(np.linalg.norm(p - eef)))

    def farthest_pinch_point(self, arm, inset=0.0):
        """The pinch point on the *far* end from ``arm`` (the end to hand over)."""
        eef = self._eef0_xpos if arm == 0 else self._eef1_xpos
        pts = [self.pinch_point_world(+1.0, inset), self.pinch_point_world(-1.0, inset)]
        return max(pts, key=lambda p: float(np.linalg.norm(p - eef)))

    # ------------------------------------------------------------------ #
    # Suture-scene handover pose constraint                               #
    # ------------------------------------------------------------------ #
    # The three papers this env follows (HOUSTON / Wilcox et al. 2022,
    # Chiu et al. 2021, SutureBot / Haworth et al. 2025) all agree that a
    # hand-off is only *useful* if the receiving gripper ends up holding the
    # needle the way a surgeon holds it just before a stitch. A geometric
    # "arm1 has the needle" success test ignores that entirely. The block below
    # encodes the shared pose requirement so it can be measured, rewarded and
    # gated on:
    #
    #   1. FLAT (HOUSTON IV-A "this flat configuration is critical for the
    #      grasping step"): the needle's arc plane must be parallel to the
    #      table, i.e. the arc normal cn is orthogonal to the table normal.
    #      A needle presented edge-on tells the receiving arm nothing about
    #      which way the curve faces and cannot be driven into tissue.
    #   2. TIP TOWARD THE RECEIVER (all three): the needle tip must point at
    #      the receiving gripper, so the arm can advance straight into the
    #      throw rather than having to spin the needle first.
    #   3. PRE-THROW GRASP SITE (Chiu III-A, SutureBot 2.1): the receiver must
    #      pinch roughly a third of the needle length back from the tip (Chiu
    #      holds at alpha = 4pi/3, i.e. 2/3 along the arc / 1/3 from the thread
    #      end; SutureBot has the right arm grasp "near the base" while the
    #      left holds "near the tip"). That leaves the pointed end free to
    #      enter the tissue.
    #
    # These are *soft* constraints (weights, not hard gates): the scripted
    # policy is a baseline, and a policy that trips one of them should be
    # penalised and reported rather than have the episode fail outright. The
    # demo can additionally require them for a strict "suture-ready" success.

    # The sharp (tapered) tip end of the needle, as the ``sign`` argument of
    # ``_needle_endpoint`` / ``pinch_point_world``. ``CurvedNeedleObject``
    # tapers the wire toward ``phi = -theta_max``, which is the local -x
    # endpoint, so the tip is the -1 end and the blunt thread end is +1.
    _tip_sign = -1.0

    @property
    def _needle_arc_normal(self):
        """World-space unit normal of the needle's arc plane.

        The arc is built flat in the needle body's local xy-plane (see
        ``CurvedNeedleObject._arc_point``, which always returns z = 0), so the
        arc-plane normal is simply the body's local +z axis in world frame.
        """
        n = self._needle_rot() @ np.array([0.0, 0.0, 1.0])
        return n / max(float(np.linalg.norm(n)), 1e-9)

    @property
    def needle_planarity(self):
        """How parallel the arc plane is to the table: ``|n_z|`` in [0, 1].

        1.0 = lying perfectly flat (arc plane horizontal, the surgical pose);
        0.0 = edge-on. Constraint 1 above.
        """
        return float(abs(self._needle_arc_normal[2]))

    def needle_tip_world(self):
        """World position of the needle's sharp (tapered) tip.

        The tip is the endpoint at local x = -chord/2: ``_segment_radius``
        tapers the wire toward ``phi = -theta_max``, which is the negative-x
        endpoint. ``_tip_sign`` is that endpoint's sign, kept as a name so
        callers address the tip by role rather than by a bare ``-1.0``.
        """
        return self._needle_endpoint(self._tip_sign)

    def needle_tail_world(self):
        """World position of the blunt (thread) end -- the +x endpoint."""
        return self._needle_endpoint(-self._tip_sign)

    def needle_tip_response(self, arm):
        """How well the tip is offered to ``arm``: cosine in [-1, 1].

        ``+1`` means the needle's tip is the end handed AWAY from the giving arm
        -- i.e. the point is what the receiver is offered. ``-1`` means the
        receiver is offered the blunt thread end and the point aims back at the
        giver.

        Measured against the GIVING arm (the other arm), not the receiver,
        because that is the frame the handover geometry is defined in: the giver
        holds the needle and the tip should point out of the giver's grip, across
        to the receiver. Using the receiver's own position instead makes the
        number sensitive to where the receiving gripper happens to be hovering
        mid-approach (measured: it swings by 0.45 with no needle motion at all),
        which is not a property of the handover pose.

        Only the horizontal plane is used: the receiver approaches from above, so
        including the vertical component would swamp the signal.
        """
        giver = 1 - arm
        eef_giver = np.asarray(self._eef0_xpos if giver == 0 else self._eef1_xpos, dtype=float)
        # Direction from the tip toward the giver, in the horizontal plane.
        tip = self.needle_tip_world()
        to_giver = eef_giver - tip
        to_giver_h = np.array([to_giver[0], to_giver[1], 0.0])
        # Needle's tip direction (tip - tail): should point AWAY from the giver.
        axis = tip - self.needle_tail_world()
        axis_h = np.array([axis[0], axis[1], 0.0])
        na = float(np.linalg.norm(axis_h))
        nb = float(np.linalg.norm(to_giver_h))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        # +1 when the tip direction opposes the tip->giver direction, i.e. the
        # point aims away from the giver and so toward the receiver.
        return float(-np.dot(axis_h / na, to_giver_h / nb))

    def needle_grasp_fraction_from_tail(self, arm):
        """Where along tail->tip the gripper of ``arm`` pinches, in [0, 1].

        Projects the gripper position onto the needle's TAIL->TIP axis, so the
        number is directly comparable to Chiu et al.'s prescription ("roughly
        one third needle length from the suture thread"): 0.0 is the blunt
        thread end, 1.0 is the sharp tip, and the paper's target is ~1/3.

        Measuring from the tail (not the tip) is deliberate: the residual below
        compares against ``suture_grasp_fraction_from_tail``, and if the two
        counted from opposite ends the error would be a half-needle -- large in
        reality but invisible in the residual, which would just be comparing a
        number against itself.

        The projection uses the horizontal plane only, because the gripper sits
        well above the needle and its height would otherwise bias the fraction.
        Values are clamped to [0, 1] for reporting: a value outside that range
        means the gripper is off the needle's span.
        """
        eef = np.asarray(self._eef0_xpos if arm == 0 else self._eef1_xpos, dtype=float)
        tip = self.needle_tip_world()
        tail = self.needle_tail_world()
        axis_h = np.array([tip[0] - tail[0], tip[1] - tail[1], 0.0])
        length_sq = float(np.dot(axis_h, axis_h))
        if length_sq < 1e-12:
            return 0.0
        d = np.array([eef[0] - tail[0], eef[1] - tail[1], 0.0])
        return float(np.clip(np.dot(d, axis_h) / length_sq, 0.0, 1.0))

    # Backwards-compatible alias. The fraction is the same number either way;
    # only the direction it is read in differs, so this just documents intent.
    needle_grasp_fraction_from_tip = lambda self, arm: 1.0 - self.needle_grasp_fraction_from_tail(arm)

    def suture_pose_error(self, arm=1):
        """Suture-scene pose residuals for the receiving arm ``arm``.

        Returns a dict of per-constraint residuals, each normalised so 0.0 is
        perfect and larger is worse, plus a combined scalar ``total``:

            flat    : 1 - |n_z|                          (0 = arc plane horizontal)
            aim     : 1 - tip_response                   (0 = tip aimed out to receiver)
            grasp   : |frac_from_tail - target|          (0 = held 1/3 up from the thread)

        The ``grasp`` target is ``suture_grasp_fraction_from_tail``, default 1/3
        of the way from the TAIL, following Chiu et al.'s surgeon preset
        (alpha = 4pi/3, d = 6.5-8 mm) and SutureBot's "receiving arm grasps near
        the base".
        """
        flat = 1.0 - self.needle_planarity
        aim = 1.0 - self.needle_tip_response(arm)
        grasp = abs(self.needle_grasp_fraction_from_tail(arm) - self.suture_grasp_fraction_from_tail)
        total = self.suture_pose_weights["flat"] * flat
        total += self.suture_pose_weights["aim"] * aim
        total += self.suture_pose_weights["grasp"] * grasp
        return {"flat": float(flat), "aim": float(aim), "grasp": float(grasp), "total": float(total)}

    def suture_ready(self, arm=1):
        """Whether the current handover pose satisfies all suture constraints.

        Uses the per-constraint tolerances in ``suture_pose_tol``. Used by the
        demo to distinguish a bare geometric hand-off from a hand-off the
        receiving arm can actually take into a stitch.
        """
        err = self.suture_pose_error(arm)
        return bool(
            err["flat"] <= self.suture_pose_tol["flat"]
            and err["aim"] <= self.suture_pose_tol["aim"]
            and err["grasp"] <= self.suture_pose_tol["grasp"]
        )

    def grip_points_world(self):
        """World positions of the two grippers' ACTUAL pinch sites on the needle.

        Returns ``(giver_point, receiver_point)``: where each arm's gripper
        actually sits on the wire, projected onto the needle's axis. The giving
        arm (index 0) should be near the TIP end and the receiving arm (index 1)
        near the TAIL end, so the two grippers take opposite ends of the needle
        rather than crowding the same part of it.

        These are the live gripper positions projected onto the needle, not the
        nominal endpoints -- measuring the endpoints would always report the full
        chord and hide the very collapse this is meant to catch.
        """
        tip = self.needle_tip_world()
        tail = self.needle_tail_world()
        axis_proj = np.array([tail[0] - tip[0], tail[1] - tip[1], 0.0])
        length_sq = float(np.dot(axis_proj, axis_proj))

        def project(eef):
            if length_sq < 1e-12:
                return np.array(tip, dtype=float)
            s = float(np.dot(np.array([eef[0] - tip[0], eef[1] - tip[1], 0.0]), axis_proj) / length_sq)
            s = float(np.clip(s, 0.0, 1.0))
            return np.array(tip, dtype=float) + s * np.array([axis_proj[0], axis_proj[1], 0.0])

        return project(self._eef0_xpos), project(self._eef1_xpos)

    def grip_separation(self):
        """Distance between the two arms' actual pinch sites, in metres.

        The surgical picture is two grippers at opposite ENDS. Holding the same
        region (e.g. the giving arm at the mid-point) collapses this to a couple
        of centimetres and forces the receiving gripper to close on top of the
        giving one -- which is the geometry behind the arms visibly overlapping.
        Reported in the demo so that regression is visible.
        """
        g0, g1 = self.grip_points_world()
        return float(np.linalg.norm(g1 - g0))

    def grip_separation_fraction(self):
        """``grip_separation`` as a fraction of the needle's chord length."""
        chord = float(getattr(self.needle, "chord", 0.0))
        return self.grip_separation() / chord if chord > 1e-9 else 0.0


# Optional Suite registration, so ``suite.make("TwoArmCurvedNeedleHandover", ...)``
# also works. The demo imports the class directly, so this is just a convenience.
def register_env():
    import robosuite as suite

    try:
        suite.ALL_ENVIRONMENTS["TwoArmCurvedNeedleHandover"] = TwoArmCurvedNeedleHandover
    except Exception:
        pass


if __name__ == "__main__":
    # This file defines the environment; it does not run a task by itself.
    # Running it directly is a common mix-up, so say so rather than exiting
    # silently with no output at all.
    print(
        "This module defines the TwoArmCurvedNeedleHandover environment only -- "
        "running it on its own just defines classes and exits.\n\n"
        "To actually run the handover, use one of the demo scripts:\n\n"
        "    python3 demo_curved_needle_handover.py --config opposed       "
        "(default-size needle)\n"
        "    python3 demo_curved_needle_handover_big.py --config opposed   "
        "(enlarged, clearly visible needle)\n\n"
        "Add --headless to run without a window, or --video to record frames."
    )

