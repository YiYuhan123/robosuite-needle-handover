#!/usr/bin/env python3
"""Convert the TacEx ForceP2 forceps USD into a robosuite / MuJoCo gripper.

The ForceP2 asset is a dVRK-style surgical forceps:

    base_link -> rod_link -> wrist_link -> claw1_link / claw2_link

``rod_link`` and ``wrist_link`` are welded for this conversion (rigid needle
driver); only the two jaws remain articulated.  The generated MJCF keeps the
Panda gripper contract used by the robosuite demos:

* one top-level body, a child body named ``eef`` with ``grip_site`` and
  ``grip_site_cylinder``, and ``ft_frame`` + force/torque sensors;
* two jaw joints with one command (``dof == 1``), action -1 = open, +1 = closed;
* eef local +z is the shaft/approach axis and local +y is the jaw-closing axis.

Two modes:

    # 1) generate meshes + XML (needs pxr from Isaac Sim)
    PYTHONPATH=<isaacsim>/extscache/omni.usd.libs-... \
    LD_LIBRARY_PATH=<isaacsim>/extscache/omni.usd.libs-.../bin \
      <isaacsim>/kit/python/bin/python3 scripts/build_forcep2_gripper.py

    # 2) compile + smoke-test the generated XML (robosuite venv)
    .venv/bin/python scripts/build_forcep2_gripper.py --selftest
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "robosuite-master" / "robosuite" / "models" / "assets" / "grippers"
MESH_RELDIR = Path("meshes") / "forcep2"
XML_PATH = ASSETS_DIR / "forcep2_gripper.xml"

DEFAULT_USD = (
    "/home/tiger/SharedFolder/TacEx/source/tacex_assets/tacex_assets/data/"
    "Robots/FR3/forcep_usd2/forcep2.usd"
)

LINKS = ["base_link", "rod_link", "wrist_link", "claw1_link", "claw2_link"]
LINK_COLORS = {
    "base_link": (0.55, 0.57, 0.60, 1.0),
    "rod_link": (0.72, 0.74, 0.78, 1.0),
    "wrist_link": (0.50, 0.52, 0.56, 1.0),
    "claw1_link": (0.38, 0.40, 0.44, 1.0),
    "claw2_link": (0.38, 0.40, 0.44, 1.0),
}

# ---------------------------------------------------------------------------
# small rigid-transform helpers
# ---------------------------------------------------------------------------


def _quat_to_array(q) -> np.ndarray:
    """Return a pxr Gf.Quat[fd] as (w, x, y, z)."""
    if hasattr(q, "GetReal"):
        return np.array([q.GetReal(), *q.GetImaginary()], dtype=float)
    return np.asarray(q, dtype=float)


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = _quat_to_array(q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a unit quaternion (w, x, y, z)."""
    r = m[:3, :3]
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    n = np.linalg.norm(q)
    if q[0] < 0.0:  # canonical sign, keeps the generated XML readable
        q = -q
    return q / n


def _make_t(p, q) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _quat_to_mat(q)
    m[:3, 3] = np.asarray(p, dtype=float)
    return m


def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


# ---------------------------------------------------------------------------
# USD reading
# ---------------------------------------------------------------------------


def _attr(prim, name):
    attr = prim.GetAttribute(name)
    return attr.Get() if attr else None


def _joint_rest(prim) -> tuple[np.ndarray, np.ndarray]:
    """Return (T_parent_child at qpos=0, joint axis in the child frame)."""
    t0 = _make_t(_attr(prim, "physics:localPos0"), _attr(prim, "physics:localRot0"))
    r1 = _quat_to_mat(_attr(prim, "physics:localRot1"))
    t1 = _make_t(_attr(prim, "physics:localPos1"), _attr(prim, "physics:localRot1"))
    axis_token = str(_attr(prim, "physics:axis") or "Z")
    axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[axis_token]
    axis = np.asarray(axis, dtype=float)
    return t0 @ np.linalg.inv(t1), r1.T @ axis


def _mesh_arrays(mesh_prim):
    """Return (points, triangles) for a UsdGeom.Mesh."""
    mesh = __import__("pxr").UsdGeom.Mesh(mesh_prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if points.size == 0 or not counts or not indices:
        return None, None
    triangles = []
    cursor = 0
    for count in counts:
        face = list(indices[cursor : cursor + count])
        cursor += count
        for i in range(1, count - 1):
            triangles.append((face[0], face[i], face[i + 1]))
    flipped = str(mesh.GetOrientationAttr().Get()) == "leftHanded"
    if flipped:
        triangles = [(a, c, b) for a, b, c in triangles]
    return points, np.asarray(triangles, dtype=np.int64)


def _link_mesh_points(stage, link_prim, xform_cache) -> np.ndarray:
    """All visual mesh vertices expressed in the link frame."""
    from pxr import Usd, UsdGeom

    visuals = stage.GetPrimAtPath(str(link_prim.GetPath()) + "/visuals")
    link_world = np.asarray(xform_cache.GetLocalToWorldTransform(link_prim)).T
    inv_link = np.linalg.inv(link_world)
    chunks = []
    for prim in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.GetTypeName() != "Mesh":
            continue
        points, _ = _mesh_arrays(prim)
        if points is None:
            continue
        world = np.asarray(xform_cache.GetLocalToWorldTransform(prim)).T
        pts = (inv_link @ world @ np.c_[points, np.ones(len(points))].T).T[:, :3]
        chunks.append(pts)
    if not chunks:
        raise RuntimeError(f"No visual meshes found under {visuals.GetPath()}")
    return np.vstack(chunks)


def _write_link_obj(stage, link_prim, out_path: Path, xform_cache) -> np.ndarray:
    """Write one merged OBJ (link frame) and return its vertices."""
    from pxr import Usd, UsdGeom

    visuals = stage.GetPrimAtPath(str(link_prim.GetPath()) + "/visuals")
    link_world = np.asarray(xform_cache.GetLocalToWorldTransform(link_prim)).T
    inv_link = np.linalg.inv(link_world)
    vertices_all = []
    faces_all = []
    offset = 0
    for prim in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.GetTypeName() != "Mesh":
            continue
        points, triangles = _mesh_arrays(prim)
        if points is None:
            continue
        world = np.asarray(xform_cache.GetLocalToWorldTransform(prim)).T
        pts = (inv_link @ world @ np.c_[points, np.ones(len(points))].T).T[:, :3]
        vertices_all.append(pts)
        faces_all.append(triangles + offset)
        offset += len(pts)

    vertices = np.vstack(vertices_all)
    faces = np.vstack(faces_all)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as handle:
        handle.write(f"# Generated from {stage.GetRootLayer().identifier}\n")
        handle.write(f"o {link_prim.GetName()}\n")
        for v in vertices:
            handle.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for f in faces:
            handle.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")
    return vertices


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


def generate(usd_path: str, mount_gap: float, grip_inset: float, jaw_limit: float) -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"Could not open {usd_path}")
    xform_cache = UsdGeom.XformCache()

    base = stage.GetPrimAtPath("/forcep2/base_link")
    rod = stage.GetPrimAtPath("/forcep2/rod_link")
    wrist = stage.GetPrimAtPath("/forcep2/wrist_link")
    claw1 = stage.GetPrimAtPath("/forcep2/claw1_link")
    claw2 = stage.GetPrimAtPath("/forcep2/claw2_link")
    prims = {name: stage.GetPrimAtPath(f"/forcep2/{name}") for name in LINKS}
    for name, prim in prims.items():
        if not prim:
            raise RuntimeError(f"Missing /forcep2/{name} in {usd_path}")

    # --- joint rest transforms (qpos = 0) ---------------------------------
    joints = {
        name: stage.GetPrimAtPath(f"/forcep2/joints/{name}")
        for name in ("rod_joint", "wrist_joint", "claw1_joint", "claw2_joint")
    }
    t_base_rod, _ = _joint_rest(joints["rod_joint"])
    t_rod_wrist, _ = _joint_rest(joints["wrist_joint"])
    t_wrist_claw1, axis_claw1_child = _joint_rest(joints["claw1_joint"])
    t_wrist_claw2, axis_claw2_child = _joint_rest(joints["claw2_joint"])

    # sanity: the joint-derived rest pose must agree with the authored prims
    t_base_wrist = t_base_rod @ t_rod_wrist
    t_base_claw1 = t_base_wrist @ t_wrist_claw1
    t_base_claw2 = t_base_wrist @ t_wrist_claw2
    for prim, expected in (
        (rod, t_base_rod),
        (wrist, t_base_wrist),
        (claw1, t_base_claw1),
        (claw2, t_base_claw2),
    ):
        actual = np.linalg.inv(
            np.asarray(xform_cache.GetLocalToWorldTransform(base)).T
        ) @ np.asarray(xform_cache.GetLocalToWorldTransform(prim)).T
        err = float(np.abs(actual - expected).max())
        if err > 1e-5:
            raise RuntimeError(f"Joint rest pose mismatch for {prim.GetPath()}: max err {err:.3g}")

    # --- geometry ---------------------------------------------------------
    mesh_dir = ASSETS_DIR / MESH_RELDIR
    vertices = {}
    for name, prim in prims.items():
        vertices[name] = _write_link_obj(stage, prim, mesh_dir / f"{name}.obj", xform_cache)

    # --- mount / eef frames ----------------------------------------------
    p_rod = t_base_rod[:3, 3]
    p_wrist = t_base_wrist[:3, 3]
    shaft = p_wrist - p_rod
    shaft /= np.linalg.norm(shaft)

    r_base_wrist = t_base_wrist[:3, :3]
    jaw_axis = r_base_wrist @ _quat_to_mat(_attr(joints["claw1_joint"], "physics:localRot0")) @ np.array(
        {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[
            str(_attr(joints["claw1_joint"], "physics:axis") or "Z")
        ]
    )
    jaw_axis /= np.linalg.norm(jaw_axis)

    # jaw tips at the closed pose, in the base frame
    tip_centroids = []
    for name, t_base_claw in (("claw1_link", t_base_claw1), ("claw2_link", t_base_claw2)):
        pts = vertices[name]
        pts_base = (t_base_claw[:3, :3] @ pts.T).T + t_base_claw[:3, 3]
        z = pts_base[:, 2]
        tip_centroids.append(pts_base[z <= np.percentile(z, 2.0)].mean(axis=0))
    tip_centroids = np.asarray(tip_centroids)
    p_grip = tip_centroids.mean(axis=0) + shaft * (-grip_inset)  # inset toward the wrist

    closing = tip_centroids[1] - tip_centroids[0]
    separation = np.cross(jaw_axis, shaft)
    separation /= np.linalg.norm(separation)
    if np.dot(closing, separation) < 0.0:
        separation = -separation

    # eef frame, expressed in the tool frame (columns = eef axes):
    #   +z = shaft (approach)
    #   +x = jaw-closing axis.  The needle-handover demos align the gripper's
    #        local x with the horizontal normal of the wire (``giver_frame`` and
    #        ``recv_frame``), which is exactly the direction the jaws must close
    #        along.  (Panda's fingers also close along its local x.)
    #   +y = z x x = across the jaws
    z_eef = shaft
    x_eef = separation
    y_eef = np.cross(z_eef, x_eef)
    r_eef = np.column_stack([x_eef, y_eef, z_eef])
    if np.linalg.det(r_eef) < 0.0:
        x_eef = -x_eef
        y_eef = np.cross(z_eef, x_eef)
        r_eef = np.column_stack([x_eef, y_eef, z_eef])

    # Keep the *net* eef frame in the hand equal to the stock Panda gripper
    # frame (R_z(-90 deg)) so every scripted arm pose in the demos is unchanged.
    # Rotate the physical tool mount instead: R_root = R_stock @ R_eef^T.
    rot_stock = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r_root = rot_stock @ r_eef.T
    q_root = _mat_to_quat(r_root)
    q_eef = _mat_to_quat(r_eef)
    z_max = float(vertices["base_link"][:, 2].max())
    # Put the *shaft axis* through the hand origin, not the bracket origin:
    # the grip point then sits exactly on the hand's +z axis at
    # ``shaft_length`` from the flange, and the bracket (which is offset from
    # the shaft on the real tool) is free to sit to the side.  This also keeps
    # the eef's lateral position identical for any jaw roll about the shaft.
    shaft_length = z_max + mount_gap - float(p_grip[2])
    root_pos = np.array([0.0, 0.0, shaft_length]) - r_root @ p_grip

    # --- XML --------------------------------------------------------------
    lines = []
    add = lines.append
    add('<mujoco model="forcep2">')
    add('  <compiler angle="radian"/>')
    add("  <asset>")
    for name in LINKS:
        add(f'    <mesh name="forcep2_{name}" file="meshes/forcep2/{name}.obj"/>')
    add("  </asset>")
    add("  <worldbody>")
    add(
        f'    <body name="forcep2_base" pos="{_fmt(root_pos)}" quat="{_fmt(q_root)}">'
    )
    add(_inertial_xml(prims["base_link"], "      "))
    add(
        "      <geom name=\"base_link_visual\" type=\"mesh\" mesh=\"forcep2_base_link\" "
        f"group=\"1\" contype=\"0\" conaffinity=\"0\" rgba=\"{_fmt(LINK_COLORS['base_link'])}\"/>"
    )
    add('      <site name="ft_frame" pos="0 0 0" size="0.005" group="2" rgba="1 0 0 1"/>')

    _append_link_xml(add, "rod_link", t_base_rod, prims["rod_link"], indent="      ")
    _append_link_xml(
        add, "wrist_link", t_rod_wrist, prims["wrist_link"], indent="        "
    )
    # The wrist body was opened by _append_link_xml; claws are its children.
    def _to_local(transform, point):
        return (np.linalg.inv(transform) @ np.r_[point, 1.0])[:3]

    local_grip1 = _to_local(t_base_claw1, p_grip)
    local_grip2 = _to_local(t_base_claw2, p_grip)
    _append_claw_xml(
        add, "claw1_link", t_wrist_claw1, axis_claw1_child, prims["claw1_link"],
        joint="jaw1_joint", low=-jaw_limit, high=0.0, indent="          ",
        collision_contype=8, pad_name="jaw1_pad",
        pad_pos=(local_grip1[0], local_grip1[1] + 2.1e-4, local_grip1[2]),
    )
    _append_claw_xml(
        add, "claw2_link", t_wrist_claw2, axis_claw2_child, prims["claw2_link"],
        joint="jaw2_joint", low=0.0, high=jaw_limit, indent="          ",
        collision_contype=16, pad_name="jaw2_pad",
        pad_pos=(local_grip2[0], local_grip2[1] - 2.1e-4, local_grip2[2]),
    )
    add("        </body>")  # wrist_link
    add("      </body>")  # rod_link
    # eef frame: direct child of the tool base, at the jaw pinch point
    add(f'      <body name="eef" pos="{_fmt(p_grip)}" quat="{_fmt(q_eef)}">')
    add('        <site name="grip_site" pos="0 0 0" size="0.004" group="2" rgba="1 0 0 1"/>')
    add(
        '        <site name="grip_site_cylinder" pos="0 0 0" size="0.004 0.02" '
        'group="2" rgba="1 0 0 0.5"/>'
    )
    add('        <site name="ee_x" pos="0.02 0 0" size="0.003" group="2" rgba="1 0 0 1"/>')
    add('        <site name="ee_y" pos="0 0.02 0" size="0.003" group="2" rgba="0 1 0 1"/>')
    add('        <site name="ee_z" pos="0 0 0.02" size="0.003" group="2" rgba="0 0 1 1"/>')
    add("      </body>")
    add("    </body>")
    add("  </worldbody>")
    add("  <actuator>")
    add(
        f'    <position name="gripper_jaw1" joint="jaw1_joint" kp="200" '
        f'ctrlrange="-{jaw_limit:.6f} 0" forcerange="-100 100"/>'
    )
    add(
        f'    <position name="gripper_jaw2" joint="jaw2_joint" kp="200" '
        f'ctrlrange="0 {jaw_limit:.6f}" forcerange="-100 100"/>'
    )
    add("  </actuator>")
    add("  <sensor>")
    add('    <force name="force_ee" site="ft_frame"/>')
    add('    <torque name="torque_ee" site="ft_frame"/>')
    add("  </sensor>")
    add("</mujoco>")

    XML_PATH.write_text("\n".join(lines) + "\n", encoding="ascii")

    print(f"USD             : {usd_path}")
    print(f"meshes          : {mesh_dir}")
    print(f"XML             : {XML_PATH}")
    print(f"shaft direction : {np.round(shaft, 6)} (base frame)")
    print(f"jaw axis        : {np.round(jaw_axis, 6)} (base frame)")
    print(f"jaw tips        : {np.round(tip_centroids, 6)}")
    print(f"grip point      : {np.round(p_grip, 6)} (tool frame)")
    print(f"base z-max      : {z_max:.6f}  root pos {np.round(root_pos, 6)}")
    print(f"tip from hand   : {shaft_length:.6f} m")
    print(f"root quat       : {np.round(q_root, 9)}")
    print(f"eef  quat       : {np.round(q_eef, 9)}")


def _inertial_xml(prim, indent: str) -> str:
    mass = _attr(prim, "physics:mass")
    com = _attr(prim, "physics:centerOfMass")
    diag = _attr(prim, "physics:diagonalInertia")
    pa = _attr(prim, "physics:principalAxes")
    if mass is None or com is None or diag is None:
        raise RuntimeError(f"Missing mass properties on {prim.GetPath()}")
    quat = _quat_to_array(pa) if pa is not None else np.array([1.0, 0.0, 0.0, 0.0])
    return (
        f'{indent}<inertial pos="{_fmt(com)}" mass="{float(mass):.9g}" '
        f'diaginertia="{_fmt(diag)}" quat="{_fmt(quat)}"/>'
    )


def _append_link_xml(add, name, transform, prim, indent):
    t = transform
    q = _mat_to_quat(t)
    add(f'{indent}<body name="{name}" pos="{_fmt(t[:3, 3])}" quat="{_fmt(q)}">')
    add(_inertial_xml(prim, indent + "  "))
    add(
        f'{indent}  <geom name="{name}_visual" type="mesh" mesh="forcep2_{name}" '
        f'group="1" contype="0" conaffinity="0" rgba="{_fmt(LINK_COLORS[name])}"/>'
    )
    # The long tool shell is deliberately visual-only: colliding a 0.6 m shaft
    # and bracket with the other arm blocks the side handover.  The jaws carry
    # the only collision geometry (the two pinch pads).


def _append_claw_xml(add, name, transform, axis, prim, joint, low, high, indent,
                     collision_contype, pad_name, pad_pos):
    t = transform
    q = _mat_to_quat(t)
    add(f'{indent}<body name="{name}" pos="{_fmt(t[:3, 3])}" quat="{_fmt(q)}">')
    add(
        f'{indent}  <joint name="{joint}" type="hinge" pos="0 0 0" axis="{_fmt(axis)}" '
        f'range="{low:.6f} {high:.6f}" damping="1.0" armature="0.001" frictionloss="0.001"/>'
    )
    add(_inertial_xml(prim, indent + "  "))
    add(
        f'{indent}  <geom name="{name}_visual" type="mesh" mesh="forcep2_{name}" '
        f'group="1" contype="0" conaffinity="0" rgba="{_fmt(LINK_COLORS[name])}"/>'
    )
    # The convex hull of a whole jaw is a poor model for a 0.3 mm wire: the two
    # jaw hulls overlap at the closed pose and the wire is only ever caught on
    # the outer hull.  Use a small dedicated pad at the pinch point instead
    # (visual mesh stays full-size).  The two pads face each other along the
    # jaw-closing axis with a 0.2 mm cold gap; each jaw gets its own contype so
    # the pads never collide with each other, only with the needle/table
    # (contype 1).  High friction and a hidden render group complete the pinch.
    add(
        f'{indent}  <geom name="{pad_name}" type="box" size="0.005 0.000135 0.006" '
        f'pos="{_fmt(pad_pos)}" group="3" contype="{collision_contype}" '
        'conaffinity="1" condim="4" solref="0.002 1" friction="10 0.5 0.05"/>'
    )
    add(f"{indent}</body>")


# ---------------------------------------------------------------------------
# selftest (robosuite venv, no pxr needed)
# ---------------------------------------------------------------------------


def selftest() -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    print(f"nq={model.nq} nu={model.nu} nbody={model.nbody} ngeom={model.ngeom}")
    print("joints   :", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)])
    print("actuators:", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)])
    print("geoms    :", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)])
    sensors = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(model.nsensor)]
    print("sensors  :", sensors)

    jaw_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in ("jaw1_joint", "jaw2_joint")
    ]
    qadr = [model.jnt_qposadr[i] for i in jaw_ids]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
    # The actuators are position servos in radians: open = (-limit, +limit),
    # closed = (0, 0), matching the ctrl ranges in the generated XML.
    limit = float(model.actuator_ctrlrange[1, 1])  # jaw2 opens to +limit
    for label, target in (("open", (-limit, limit)), ("closed", (0.0, 0.0))):
        data.qpos[:] = 0.0
        data.ctrl[:] = target
        for _ in range(600):
            mujoco.mj_step(model, data)
        print(
            f"{label:6s}: jaw qpos=({data.qpos[qadr[0]]:+.4f}, {data.qpos[qadr[1]]:+.4f}) "
            f"grip_site={np.round(data.site_xpos[site_id], 6)}"
        )
    print("SELFTEST_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", default=DEFAULT_USD, help="ForceP2 USD component")
    parser.add_argument("--selftest", action="store_true", help="compile the generated XML with MuJoCo")
    parser.add_argument("--mount-gap", type=float, default=0.010, help="gap between hand flange and tool base [m]")
    parser.add_argument("--grip-inset", type=float, default=0.002, help="pinch point inset from jaw tips [m]")
    parser.add_argument("--jaw-limit", type=float, default=0.5, help="jaw opening [rad]")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    generate(args.usd, args.mount_gap, args.grip_inset, args.jaw_limit)


if __name__ == "__main__":
    main()
