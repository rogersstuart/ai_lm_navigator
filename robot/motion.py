"""Paths for the arm: OMPL's RRT-Connect (the planner MoveIt uses by default), through the 3D map.

`path(...)` finds a collision-free way between two arm poses, shortens it, and `timed(...)` turns it into
a smooth motion within the servos' speed limits. `straight(...)` is the last bit: the hand moves in a
straight line, by exact inverse kinematics.
"""

from __future__ import annotations

import numpy as np

from robot import arm
from robot.stand import MARGIN, room, to_robot

_WEIGHT = np.array([2.5, 1.0, 0.8, 0.5, 0.5, 0.3])    # how much of a "distance" each joint's motion is


def path(space, start, goal, at, gap=0.0, seconds=1.5, margins=(0.035, 0.018, MARGIN)):
    """Collision-free joint path (n, 6) from `start` to `goal`, the robot standing at `at`; None if there
    is none (or none found in `seconds`). It keeps the first of `margins` to everything if that can be
    done, else the next: a wide berth is worth a detour, the map is only good to a centimetre or two."""
    for k, margin in enumerate(margins):
        way = _path(space, start, goal, at, gap, seconds if k == len(margins) - 1 else 0.5 * seconds, margin)
        if way is not None:
            return way
    return None


def _path(space, start, goal, at, gap, seconds, margin):
    from ompl import base as ob, geometric as og, util as ou
    ou.setLogLevel(ou.LOG_ERROR)
    start, goal = np.clip(start, arm.LOW, arm.HIGH), np.clip(goal, arm.LOW, arm.HIGH)
    # If it starts out closer to something than the margin, it may stay that close -- not go closer.
    there = float(room(space, goal, at, gap))
    if there < -0.015:
        return None                                   # the goal itself is in something
    need = min(margin, float(room(space, start, at, gap)) - 0.003, there - 0.003)

    def free(qs):
        return room(space, qs, at, gap) > need
    direct = np.linspace(start, goal, max(2, int(np.max(np.abs(goal - start) / 0.04))))
    if free(direct).all():
        return np.array([start, goal])
    space6 = ob.RealVectorStateSpace(6)
    bounds = ob.RealVectorBounds(6)
    for k in range(6):
        bounds.setLow(k, float(arm.LOW[k] * _WEIGHT[k]))
        bounds.setHigh(k, float(arm.HIGH[k] * _WEIGHT[k]))
    space6.setBounds(bounds)
    setup = og.SimpleSetup(space6)

    def q_of(state):
        return np.array([state[k] for k in range(6)]) / _WEIGHT
    setup.setStateValidityChecker(lambda s: bool(free(q_of(s))))
    setup.getSpaceInformation().setStateValidityCheckingResolution(0.008)
    a, b = setup.getSpaceInformation().allocState(), setup.getSpaceInformation().allocState()
    for k in range(6):
        a[k], b[k] = float(start[k] * _WEIGHT[k]), float(goal[k] * _WEIGHT[k])
    setup.setStartAndGoalStates(a, b)
    planner = og.RRTConnect(setup.getSpaceInformation())
    planner.setRange(0.6)
    setup.setPlanner(planner)
    if not setup.solve(seconds) or not setup.haveExactSolutionPath():
        return None
    setup.simplifySolution(0.5)
    return np.array([q_of(s) for s in setup.getSolutionPath().getStates()])


def straight(grip, out, close, at, q, steps=10):
    """Joint path (n, 6) that moves the hand in a straight line through the map points `grip` (2, 3) without
    turning it, starting at joints `q`. None if the arm can't."""
    line = np.linspace(grip[0], grip[1], steps)
    s = arm.inverse(to_robot(line, at), np.tile(to_robot(out, at, False), (steps, 1)),
                    np.tile(to_robot(close, at, False), (steps, 1)))
    way = [np.asarray(q, float)]
    for options in s:
        options = options[~np.isnan(options[:, 0])]
        if not len(options):
            return None
        best = options[np.argmin(np.abs(options - way[-1]).max(1))]
        if np.abs(best - way[-1])[1:].max() > 0.6 and len(way) > 1:
            return None                               # it would have to flip its elbow on the way
        way.append(best)
    return np.array(way)


def timed(way, speed=1.0, blend=0.50):
    """(path, times): the same path within the servos' speed limits, starting and stopping gently and with its
    corners rounded (over `blend` seconds). A joint cannot change its speed at once: at a sharp corner it
    would fall behind, and that feels just like running into something."""
    way = np.atleast_2d(way)
    legs = (np.abs(np.diff(way, axis=0)) / (arm.SPEED * speed)).max(1) if len(way) > 1 else np.zeros(0)
    at = np.r_[0.0, np.cumsum(legs)]
    if at[-1] < 1e-3:
        return way[-1:], np.zeros(1)
    dt = 0.02
    n = max(3, int(round(blend / dt)) | 1)
    t = np.arange(0, at[-1] + dt, dt)
    fine = np.array([np.interp(t, at, way[:, k]) for k in range(6)]).T
    fine = np.vstack([np.repeat(way[:1], n, 0), fine, np.repeat(way[-1:], n, 0)])
    kernel = np.hanning(n + 2)[1:-1]
    kernel /= kernel.sum()
    smooth = np.array([np.convolve(fine[:, k], kernel, "valid") for k in range(6)]).T
    smooth[0], smooth[-1] = way[0], way[-1]
    return smooth, np.arange(len(smooth)) * dt
