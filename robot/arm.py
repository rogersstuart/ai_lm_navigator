"""The arm: a SCARA on a lift, with a three-axis wrist and a two-finger hand with a camera in its palm.

    lift -> shoulder -> elbow      swing sideways only, so bearings carry the weight, not the motors:
    -> wrist yaw -> pitch -> roll  that is how six $14 bus servos (Feetech STS3215) reach 70 cm
    -> hand                        fingers open 12 cm (one servo, rack and pinion)

Parts: 6 servos + controller board, about $94, not counting the lift and 3D printing. The same layout as
AhaRobot and other open low-cost mobile manipulators. Folded, it lies across the robot's front, inside
its 0.2 m radius. Comfortable load ~0.3 kg (the pitch servo is the limit), 0.5 kg for a moment.

`add_arm` adds it to a MuJoCo scene; simulator and renderer must both call it. `Pose`/`inverse`/`forward`
are its exact kinematics (closed form, no search), in the ROBOT's frame: x = right, y = forward, z = up,
origin on the floor under the robot's centre. Grasping is real contact physics.
"""

from __future__ import annotations

import math
import os

import numpy as np

# --- geometry (m) ------------------------------------------------------------------------------
SHOULDER = (-0.14, 0.035)                             # shoulder axis in the robot's frame
UPPER, FORE = 0.30, 0.30
STEP = 0.036                                          # each link hangs this much under the one before
WRIST_OUT, WRIST_DOWN = 0.030, 0.020                  # from the yaw axis to the pitch axis
TO_PALM, TO_GRIP = 0.075, 0.145                       # from the pitch axis to the palm / the grip centre
FINGER, OPENING = 0.090, 0.120                        # finger length beyond the palm, widest gap
CAMERA_UP = 0.060                                     # gripper camera: above the palm
GROUP = 2                                             # geom group of the robot's visible parts

JOINTS = ("lift", "shoulder", "elbow", "yaw", "pitch", "roll")
# The lift's lowest point: 0.25 m since 2026-12-16 (was 0.40; the rails always reached down to 0.16 m). The grip then
# gets down to 1.3 cm instead of 16 cm: 12 of 18 things on the floor picked up instead of none, exam grabs unchanged
# (25 of 27, --real). NAV_LIFT_LOW tries another (read by every process, so simulator and renderers agree).
LOW = np.array([float(os.getenv("NAV_LIFT_LOW", "0.25")), -1.95, -3.05, -3.00, -0.35, -1.65])
HIGH = np.array([1.50, 1.95, 3.05, 3.00, 1.75, 1.65])
SPEED = np.array([0.25, 1.1, 1.5, 2.2, 1.8, 2.2])     # m/s, rad/s: what an STS3215 can also stop again
# Folded for driving: upper arm across the front, forearm back under it, hand hanging down at the side.
# High enough to swing out over any counter at once, low enough to be out of the main camera's picture.
STOWED = np.array([1.26, -math.pi / 2, 3.05, -3.00, math.pi / 2, 0.0])

# Angles: shoulder, elbow and yaw turn counter-clockwise seen from above, from straight ahead.
# pitch = how far the hand points down (0 = level, pi/2 = straight down). roll = about its own axis.


def heading(angle):
    """Unit vector(s) in the robot's frame, `angle` counter-clockwise from straight ahead."""
    return np.stack([-np.sin(angle), np.cos(angle)], -1)


def forward(q):
    """Joint values (..., 6) -> dict of points and directions (..., 3) in the robot's frame."""
    q = np.asarray(q, float)
    lift, s, e, w, p, r = np.moveaxis(q, -1, 0)

    def at(xy, z):
        return np.concatenate([xy, np.broadcast_to(z, xy.shape[:-1])[..., None]], -1)
    h1, h2, h3 = heading(s), heading(s + e), heading(s + e + w)
    shoulder = np.broadcast_to(np.array(SHOULDER), h1.shape)
    elbow, wrist = shoulder + UPPER * h1, shoulder + UPPER * h1 + FORE * h2
    level, up = at(h3, 0.0), np.array([0, 0, 1.0])
    c, n = np.cos(p)[..., None], np.sin(p)[..., None]
    out = c * level - n * up                          # where the hand points
    above = n * level + c * up                        # the hand's own "up" without roll
    right = np.cross(out, above)
    cr, sr = np.cos(r)[..., None], np.sin(r)[..., None]
    pivot = at(wrist + WRIST_OUT * h3, lift - 2 * STEP - WRIST_DOWN)
    return {"shoulder": at(shoulder, lift), "elbow": at(elbow, lift), "elbow2": at(elbow, lift - STEP),
            "wrist": at(wrist, lift - STEP), "wrist2": at(wrist, lift - 2 * STEP), "pivot": pivot,
            "palm": pivot + TO_PALM * out, "grip": pivot + TO_GRIP * out, "out": out,
            "close": cr * right - sr * above, "above": sr * right + cr * above}


def inverse(grip, out, close):
    """Every joint solution (n, 6) that puts the grip centre at `grip`, pointing along `out`, with the
    fingers closing along `close`. Arrays of shape (n, 3) give (n, 4, 6): two elbows x hand turned over
    or not; impossible ones are NaN."""
    grip, out, close = (np.atleast_2d(np.asarray(v, float)) for v in (grip, out, close))
    n = len(grip)
    result = np.full((n, 4, 6), np.nan)
    flat = np.hypot(out[:, 0], out[:, 1])
    down = flat < 0.12                                # pointing (nearly) straight down: turn by yaw alone
    pitch = np.where(down, math.pi / 2, np.arctan2(-out[:, 2], flat))
    for k, flip in enumerate((1.0, -1.0)):
        side = close * flip
        # `right` of the hand without roll is heading turned clockwise: heading = up x right
        turn = np.where(down, np.arctan2(-side[:, 1], -side[:, 0]) + math.pi, np.arctan2(-out[:, 0], out[:, 1]))
        h = heading(turn)
        level = np.concatenate([h, np.zeros((n, 1))], 1)
        c, s = np.cos(pitch)[:, None], np.sin(pitch)[:, None]
        axis = c * level - s * np.array([0, 0, 1.0])
        above = s * level + c * np.array([0, 0, 1.0])
        right = np.cross(axis, above)
        roll = np.arctan2(-(side * above).sum(1), (side * right).sum(1))
        wrist = grip[:, :2] - (TO_GRIP * np.cos(pitch) + WRIST_OUT)[:, None] * h
        lift = grip[:, 2] + TO_GRIP * np.sin(pitch) + WRIST_DOWN + 2 * STEP
        v = wrist - np.array(SHOULDER)
        d2 = (v ** 2).sum(1)
        cos_e = (d2 - UPPER ** 2 - FORE ** 2) / (2 * UPPER * FORE)
        ok = np.abs(cos_e) <= 1
        bend = np.arccos(np.clip(cos_e, -1, 1))
        toward = np.arctan2(-v[:, 0], v[:, 1])
        for m, e in enumerate((bend, -bend)):
            s1 = _wrap(toward - np.arctan2(FORE * np.sin(e), UPPER + FORE * np.cos(e)))
            q = np.stack([lift, s1, e, _wrap(turn - s1 - e), pitch, roll], 1)
            good = ok & ((q >= LOW - 1e-9) & (q <= HIGH + 1e-9)).all(1)
            result[good, 2 * k + m] = q[good]
    return result


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def camera(q, pitch=0.0):
    """(position, viewing direction, up) of the gripper camera: in the palm, looking where the hand
    points, over the fingers."""
    f = forward(q)
    return f["palm"] + CAMERA_UP * f["above"] + 0.012 * f["out"], f["out"], f["above"]


# Balls that together cover the arm: the standard way to test an arm for collisions quickly.
def balls(q, gap=OPENING):
    """(centres (..., n, 3), radii (n,)) of the moving parts; `gap` = how far the fingers are apart."""
    f = forward(q)
    parts, radii = [], []

    def line(a, b, count, r):
        for t in np.linspace(0, 1, count):
            parts.append(a + t * (b - a))
            radii.append(r)
    line(f["shoulder"], f["elbow"], 7, 0.028)
    line(f["elbow2"], f["wrist"], 7, 0.028)
    line(f["wrist2"], f["pivot"], 2, 0.026)
    line(f["pivot"], f["palm"], 3, 0.026)
    half = OPENING / 2 + 0.012
    line(f["palm"] - half * f["close"], f["palm"] + half * f["close"], 5, 0.020)
    parts.append(f["palm"] + CAMERA_UP * f["above"])
    radii.append(0.020)
    for side in (-1, 1):
        root = f["palm"] + side * (gap / 2 + 0.006) * f["close"]
        line(root + 0.02 * f["out"], root + FINGER * f["out"], 4, 0.010)
    return np.stack(parts, -2), np.array(radii)


def self_clearance(q):
    """Smallest gap (...,) between the moving parts and the robot's own column, mast and head, and between
    the hand and the two arm links it can fold against."""
    c, r = balls(q, gap=OPENING)
    x, y, z = np.moveaxis(c, -1, 0)
    column = np.hypot(np.maximum(np.abs(x) - 0.075, 0), np.maximum(np.abs(y + 0.135) - 0.030, 0))
    head = np.sqrt(np.maximum(np.abs(x) - .055, 0) ** 2 + np.maximum(np.abs(y + .09) - .055, 0) ** 2
                   + np.maximum(np.abs(z - 1.545) - .022, 0) ** 2)
    disc = np.maximum(z - 0.16, np.hypot(x, y) - 0.19)
    own = (np.minimum(np.minimum(column, head), disc) - r)[..., 3:]    # (the shoulder end is beside the column)
    f, hand = forward(q), c[..., 18:, :]              # palm, camera and fingers against both links
    gaps = [own.min(-1)]
    for a, b in (("shoulder", "elbow"), ("elbow2", "wrist")):
        a, b = f[a][..., None, :], f[b][..., None, :]
        t = np.clip(((hand - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)[..., None]
        gaps.append((np.linalg.norm(hand - a - t * (b - a), axis=-1) - r[18:] - 0.018).min(-1))
    return np.minimum.reduce(gaps)


# servo stiffness, damping and strongest push (N m; N for lift and fingers)
GAINS = {"lift": (5000, 300, 60), "shoulder": (60, 8, 1.6), "elbow": (50, 6, 1.6), "yaw": (30, 2, 1.6),
         "pitch": (40, 2, 1.6), "roll": (20, 1, 1.6), "left": (600, 0, 12), "right": (600, 0, 12)}
DAMPING = {"lift": 40, "shoulder": .6, "elbow": .5, "yaw": .25, "pitch": .2, "roll": .12}
# A moving joint trails its command by this many seconds; commanding that much ahead cancels it.
TRAIL = np.array([(GAINS[j][1] + DAMPING[j]) / GAINS[j][0] for j in JOINTS])


def add_arm(spec):
    """Robot body + arm. Root body "base" is moved by the simulator (mocap); actuators: JOINTS, left, right."""
    import mujoco
    G, J = mujoco.mjtGeom, mujoco.mjtJoint
    dark, light, accent, metal = [.13, .14, .16, 1], [.90, .91, .93, 1], [.98, .45, .05, 1], [.55, .57, .60, 1]
    base = spec.worldbody.add_body(name="base", mocap=True)

    def geom(body, name, kind, pos, size, rgba, solid=False, **kw):
        body.add_geom(name=name, type=kind, pos=pos, size=size, rgba=rgba, group=GROUP,
                      contype=1 if solid else 0, conaffinity=1 if solid else 0, **kw)

    def box(body, name, pos, size, rgba, **kw):
        geom(body, name, G.mjGEOM_BOX, pos, size, rgba, **kw)

    def hub(body, name, pos, r, half, rgba, **kw):
        geom(body, name, G.mjGEOM_CYLINDER, pos, [r, half, 0], rgba, **kw)
    # Solid: things that roll or are knocked against the robot stop at it (it reaches down to 2 cm).
    hub(base, "base_disc", [0, 0, .09], .19, .07, dark, solid=True, friction=[.5, .01, .001])
    hub(base, "base_ring", [0, 0, .045], .193, .008, accent)           # the bumper ring (robot/mujoco_sim.py)
    for k, (x, y, yaw) in enumerate(((0, .19, 0), (.022, .188, 45), (-.022, .188, -45))):     # floor distance sensors
        a = math.radians(yaw) / 2
        box(base, f"floor_tof{k}", [x, y + .004, .06], [.009, .003, .007], dark, quat=[math.cos(a), 0, 0, math.sin(a)])
    for k, x in enumerate((-.045, .045)):             # two rails of the lift
        hub(base, f"rail{k}", [x, -.13, .84], .011, .68, metal)
    box(base, "mast", [0, -.15, .84], [.07, .010, .69], light)
    box(base, "head", [0, -.09, 1.545], [.055, .055, .022], dark)

    lift = base.add_body(name="lift", pos=[0, 0, 0])
    lift.add_joint(name="lift", type=J.mjJNT_SLIDE, axis=[0, 0, 1], range=[LOW[0], HIGH[0]], damping=DAMPING["lift"], armature=1)
    box(lift, "carriage", [0, -.11, .012], [.075, .030, .032], dark, mass=.5)
    sx, sy = SHOULDER
    box(lift, "bracket", [sx / 2 - .01, (sy - .10) / 2, .036], [.055, .095, .008], light, mass=.15)
    hub(lift, "shoulder_hub", [sx, sy, .028], .030, .014, accent, mass=.08)

    def joint(body, name, axis, armature):
        k = JOINTS.index(name)
        body.add_joint(name=name, type=J.mjJNT_HINGE, axis=axis, range=[LOW[k], HIGH[k]], damping=DAMPING[name],
                       armature=armature)
    solid = dict(solid=True, friction=[.5, .01, .001])
    upper = lift.add_body(name="upper", pos=[sx, sy, 0])
    joint(upper, "shoulder", [0, 0, 1], .03)
    box(upper, "upper", [0, UPPER / 2, 0], [.019, UPPER / 2, .013], light, mass=.14, **solid)
    hub(upper, "elbow_hub", [0, UPPER, 0], .027, .016, accent, mass=.07, **solid)
    fore = upper.add_body(name="fore", pos=[0, UPPER, -STEP])
    joint(fore, "elbow", [0, 0, 1], .025)
    box(fore, "fore", [0, FORE / 2, 0], [.017, FORE / 2, .012], light, mass=.12, **solid)
    hub(fore, "wrist_hub", [0, FORE, 0], .025, .015, accent, mass=.07, **solid)
    yaw = fore.add_body(name="wrist", pos=[0, FORE, -STEP])
    joint(yaw, "yaw", [0, 0, 1], .012)
    box(yaw, "wrist", [0, .010, -.004], [.016, .030, .018], dark, mass=.07, **solid)
    pitch = yaw.add_body(name="pitch", pos=[0, WRIST_OUT, -WRIST_DOWN])
    joint(pitch, "pitch", [-1, 0, 0], .010)       # positive = down
    geom(pitch, "pitch_hub", G.mjGEOM_CAPSULE, [0, 0, 0], [.014, .016, 0], accent, mass=.03, quat=[.7071, 0, .7071, 0])
    box(pitch, "pitch", [0, .028, 0], [.013, .022, .014], dark, mass=.06, **solid)
    roll = pitch.add_body(name="roll", pos=[0, .050, 0])
    joint(roll, "roll", [0, 1, 0], .006)
    palm = TO_PALM - .050
    box(roll, "palm", [0, palm - .012, 0], [OPENING / 2 + .016, .012, .015], light, mass=.08, **solid)
    box(roll, "eye", [0, palm - .004, CAMERA_UP], [.015, .012, .011], accent, mass=.015)
    box(roll, "eye_post", [0, palm - .012, CAMERA_UP / 2], [.006, .005, CAMERA_UP / 2], dark, mass=.01)
    for name, s in (("left", -1), ("right", 1)):
        f = roll.add_body(name=name, pos=[s * .004, palm, 0])
        f.add_joint(name=name, type=J.mjJNT_SLIDE, axis=[s, 0, 0], range=[0, OPENING / 2], damping=20, armature=.05)
        box(f, name, [0, FINGER / 2, 0], [.004, FINGER / 2, .010], dark, solid=True, mass=.02,
            friction=[1.2, .02, .002], condim=4, solref=[.01, 1])           # rubber-faced pads
    for name, (kp, kv, force) in GAINS.items():
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        a.forcerange, a.forcelimited = [-force, force], True
    # The servos are told their own arm's weight (feed-forward); what the hand HOLDS they must carry.
    for b in spec.bodies:
        if b.name in ("lift", "upper", "fore", "wrist", "pitch", "roll", "left", "right"):
            b.gravcomp = 1.0
    return base
