"""Bidirectional RRT-Connect in the 6-DoF regrasping-EE pose space.

The paper generates expert demonstrations with BIT* *in reverse* (from the goal
grasp outward), because the collision-free space is a funnel that narrows to the
goal (their Fig. 4).  We keep the reverse/bidirectional idea but use RRT-Connect,
which is simpler and fast enough for a few-thousand-episode reproduction.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# OMPL is optional: the paper's expert is reverse BIT*; if the Python bindings
# are missing, the module falls back to the in-file RRT-Connect below.
try:
    from ompl import base as _ob
    from ompl import geometric as _og
    from ompl import util as _ou
    _ou.setLogLevel(_ou.LOG_ERROR)
    _OMPL = True
except Exception:  # pragma: no cover - depends on the machine
    _OMPL = False

OMPL_TIME_LIMIT = float(os.environ.get("NEEDLE_OMPL_TIME_LIMIT", "0.5"))

STEP_P = 0.0015        # 1.5 mm per tree edge
STEP_R = np.deg2rad(3.0)
CONNECT_P = 0.0004
CONNECT_R = np.deg2rad(1.0)


@dataclass
class _Node:
    p: np.ndarray
    q: Rot


def _dist(p, q: Rot, p2, q2: Rot) -> float:
    return (np.linalg.norm(p - p2) / STEP_P
            + (q * q2.inv()).magnitude() / STEP_R)


def _steer(p, q: Rot, tp, tq: Rot):
    dp = tp - p
    dn = float(np.linalg.norm(dp))
    rv = (tq * q.inv()).as_rotvec()
    da = float(np.linalg.norm(rv))
    frac = 1.0
    if dn > 0.0:
        frac = min(frac, STEP_P / dn)
    if da > 0.0:
        frac = min(frac, STEP_R / da)
    return p + frac * dp, Rot.from_rotvec(frac * rv) * q


def _edge_ok(p, q: Rot, p2, q2: Rot, collision_fn, n: int = 5) -> bool:
    rv = (q2 * q.inv()).as_rotvec()
    for i in range(n + 1):
        f = i / n
        pp = p + f * (p2 - p)
        qq = Rot.from_rotvec(f * rv) * q
        if collision_fn(pp, qq.as_quat()):
            return False
    return True


def _nearest(nodes, p, q: Rot) -> int:
    d = [_dist(n.p, n.q, p, q) for n in nodes]
    return int(np.argmin(d))


def _add(nodes, parents, p, q: Rot, parent: int) -> int:
    nodes.append(_Node(p.copy(), q))
    parents.append(parent)
    return len(nodes) - 1


def _extend(nodes, parents, tp, tq: Rot, collision_fn):
    i = _nearest(nodes, tp, tq)
    p, q = _steer(nodes[i].p, nodes[i].q, tp, tq)
    if not _edge_ok(nodes[i].p, nodes[i].q, p, q, collision_fn):
        return None
    return _add(nodes, parents, p, q, i)


def _connect(nodes, parents, tp, tq: Rot, collision_fn, max_edges: int = 40):
    last = None
    for _ in range(max_edges):
        last = _extend(nodes, parents, tp, tq, collision_fn)
        if last is None:
            return None
        if _dist(nodes[last].p, nodes[last].q, tp, tq) < 1.0:
            return last
    return None


def _ancestry(nodes, parents, idx: int):
    out = []
    while idx >= 0:
        out.append(nodes[idx])
        idx = parents[idx]
    return out


def plan_regrasp_path_rrt(start_p, start_q, goal_p, goal_q, collision_fn, rng,
                          max_iter: int = 2500):
    """Return a list of ``(p, q)`` from start to goal, or ``None``."""
    start_q_raw = np.asarray(start_q, dtype=float)
    goal_q_raw = np.asarray(goal_q, dtype=float)
    start_q = Rot.from_quat(start_q_raw)
    goal_q = Rot.from_quat(goal_q_raw)
    if collision_fn(np.asarray(start_p, dtype=float), start_q_raw):
        return None
    if collision_fn(np.asarray(goal_p, dtype=float), goal_q_raw):
        return None

    # tree A grows from the start, tree B from the goal (the reverse-planning end)
    a_nodes = [_Node(np.array(start_p, dtype=float), start_q)]
    a_parent = [-1]
    b_nodes = [_Node(np.array(goal_p, dtype=float), goal_q)]
    b_parent = [-1]

    for _ in range(max_iter):
        # sample: mostly around the goal (the narrow funnel), sometimes at the
        # other tree's root to close the loop
        if rng.random() < 0.08:
            tp, tq = (goal_p, goal_q) if rng.random() < 0.5 else (start_p, start_q)
            tq = Rot.from_quat(tq) if not isinstance(tq, Rot) else tq
        else:
            tp = np.asarray(goal_p) + rng.uniform(-0.010, 0.010, 3)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            tq = (Rot.from_rotvec(axis * np.deg2rad(rng.uniform(0.0, 25.0)))
                  * goal_q)

        new_a = _extend(a_nodes, a_parent, tp, tq, collision_fn)
        if new_a is None:
            continue
        n = a_nodes[new_a]
        b_idx = _connect(b_nodes, b_parent, n.p, n.q, collision_fn)
        if b_idx is None:
            continue
        # the final A-B bridge is not produced by _extend, so check it explicitly
        m = b_nodes[b_idx]
        if not _edge_ok(n.p, n.q, m.p, m.q, collision_fn):
            continue

        path_a = _ancestry(a_nodes, a_parent, new_a)          # new_a -> start
        path_b = _ancestry(b_nodes, b_parent, b_idx)          # new_b -> goal
        path = [(nd.p.copy(), nd.q.as_quat()) for nd in reversed(path_a)]
        path += [(nd.p.copy(), nd.q.as_quat()) for nd in path_b]
        return path
    return None


# --------------------------------------------------------------------------- #
# OMPL expert: reverse BIT*                                                   #
# --------------------------------------------------------------------------- #
def _ompl_pose(state):
    r = state.rotation()
    return (np.array([state.getX(), state.getY(), state.getZ()], dtype=float),
            np.array([r.x, r.y, r.z, r.w], dtype=float))


def plan_regrasp_path_ompl(start_p, start_q, goal_p, goal_q, collision_fn,
                           rng=None, max_iter: int = 2500,
                           time_limit: float | None = None):
    """Reverse BIT* in the 6-DoF regrasping-EE pose space (OMPL).

    The paper plans *from the goal grasp outward* (reverse BIT*) because the
    free space narrows toward the goal. We do the same: the OMPL problem is
    solved with start=goal_grasp and goal=initial_grasp, then the path is
    reversed to the start->goal order the demo replay expects.
    """
    if not _OMPL:
        raise RuntimeError("OMPL Python bindings are not available")
    start_p = np.asarray(start_p, dtype=float)
    goal_p = np.asarray(goal_p, dtype=float)
    start_q = np.asarray(start_q, dtype=float)
    goal_q = np.asarray(goal_q, dtype=float)

    space = _ob.SE3StateSpace()
    bounds = _ob.RealVectorBounds(3)
    lo = np.minimum(start_p, goal_p) - 0.015
    hi = np.maximum(start_p, goal_p) + 0.015
    for i in range(3):
        bounds.setLow(i, float(lo[i]))
        bounds.setHigh(i, float(hi[i]))
    space.setBounds(bounds)

    si = _ob.SpaceInformation(space)
    si.setStateValidityChecker(
        lambda s: not collision_fn(*_ompl_pose(s)))
    si.setStateValidityCheckingResolution(0.005)
    si.setup()

    s_start = si.allocState()
    space.copyFromReals(s_start, [*start_p, *start_q])
    s_goal = si.allocState()
    space.copyFromReals(s_goal, [*goal_p, *goal_q])

    pdef = _ob.ProblemDefinition(si)
    # reverse planning: grow from the goal grasp out to the initial grasp
    pdef.setStartAndGoalStates(s_goal, s_start)
    planner = _og.BITstar(si)
    planner.setProblemDefinition(pdef)
    planner.setup()
    planner.solve(OMPL_TIME_LIMIT if time_limit is None else float(time_limit))
    if not pdef.hasSolution():
        return None

    path = pdef.getSolutionPath()
    # BIT* is asymptotically optimal but a 0.5 s query stops early and can leave
    # a long, feasible detour (measured ~34 mm vs ~12 mm for RRT-Connect).
    # OMPL's path simplifier shortcuts it while re-checking collisions.
    try:
        _og.PathSimplifier(si).simplifyMax(path)
    except Exception:
        pass
    poses = [_ompl_pose(path.getState(i)) for i in range(path.getStateCount())]
    poses = poses[::-1]  # reverse -> initial grasp to goal

    # A turned-in approximate solution is only useful if its end already meets
    # the paper's success tolerance.
    p_end, q_end = poses[-1]
    if np.linalg.norm(np.asarray(p_end) - goal_p) > 0.001:
        return None
    if (Rot.from_quat(goal_q) * Rot.from_quat(q_end).inv()).magnitude() > np.deg2rad(5.0):
        return None

    # Resample to <=1.5 mm / 3 deg edges, so the replay fits MAX_STEPS=100.
    step_p = 0.0015
    step_r = np.deg2rad(3.0)
    out = [poses[0]]
    for (p0, q0), (p1, q1) in zip(poses[:-1], poses[1:]):
        dp = np.asarray(p1) - np.asarray(p0)
        rv = (Rot.from_quat(q1) * Rot.from_quat(q0).inv()).as_rotvec()
        n = max(1, int(np.ceil(max(np.linalg.norm(dp) / step_p,
                                   np.linalg.norm(rv) / step_r))))
        n = min(n, 40)
        for k in range(1, n + 1):
            f = k / n
            out.append((np.asarray(p0) + f * dp,
                        (Rot.from_rotvec(f * rv) * Rot.from_quat(q0)).as_quat()))
    if len(out) > 90:
        idx = np.linspace(0, len(out) - 1, 90).round().astype(int)
        out = [out[i] for i in idx]
        out[-1] = poses[-1]
    return out


def plan_regrasp_path(start_p, start_q, goal_p, goal_q, collision_fn, rng,
                      max_iter: int = 2500):
    """Plan with OMPL reverse BIT* (paper) or the RRT-Connect fallback.

    Set ``NEEDLE_PLANNER=rrt`` to force the fallback.
    """
    which = os.environ.get("NEEDLE_PLANNER", "ompl").lower()
    if which == "ompl" and _OMPL:
        out = plan_regrasp_path_ompl(
            start_p, start_q, goal_p, goal_q, collision_fn,
            rng=rng, max_iter=max_iter)
        if out is not None:
            return out
        # A failed BIT* demo is a failed demo; do not silently mix in RRT.
        return None
    return plan_regrasp_path_rrt(
        start_p, start_q, goal_p, goal_q, collision_fn, rng, max_iter)
