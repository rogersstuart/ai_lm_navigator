"""The arm: a lift, a straight telescoping slide, and a two-finger gripper with a camera in its palm.

Sized from measurements in 11 simulated kitchens (reach 0.8 m from the robot's centre, hand height
0.35-1.45 m, 12 cm opening). Only three movements -- up/down, out/in, open/close; the robot's body
does the aiming. Everything folds inside the robot's 0.2 m radius for driving.

`add_arm` adds it to a MuJoCo scene; both the simulator and the renderer must call it, so that their
models match. Grasping is real contact physics: the mug is held by friction or not at all.
"""

from __future__ import annotations

STAGES, STROKE = 3, 0.25                              # telescope: 3 moving stages of 0.25 m
LIFT = (0.35, 1.45)                                   # hand height above the floor (m)
STOWED = 0.70                                         # hand height for driving: out of the main camera's view
OPENING = 0.12                                        # widest gap between the fingers (m)
PALM_AT_REST = 0.07                                   # palm, forward of the robot's centre, folded
GRIP_AHEAD = 0.065                                    # middle of the finger pads, ahead of the palm
CAMERA_UP = 0.075                                     # gripper camera: above the palm, looking ahead
REACH = PALM_AT_REST + STAGES * STROKE + GRIP_AHEAD   # grip centre, fully extended
GROUP = 2                                             # geom group of the robot's visible parts


def add_arm(spec):
    """Robot body + arm. Root body "base" is moved by the simulator (mocap); the arm has actuators
    lift, slide1..3, left, right."""
    import mujoco
    G, J = mujoco.mjtGeom, mujoco.mjtJoint
    dark, light, accent = [.16, .17, .19, 1], [.82, .83, .85, 1], [.95, .55, .1, 1]
    base = spec.worldbody.add_body(name="base", mocap=True)

    def box(body, name, pos, size, rgba, solid=False, **kw):
        body.add_geom(name=name, type=G.mjGEOM_BOX, pos=pos, size=size, rgba=rgba, group=GROUP,
                      contype=1 if solid else 0, conaffinity=1 if solid else 0, **kw)
    base.add_geom(name="base_disc", type=G.mjGEOM_CYLINDER, pos=[0, 0, .09], size=[.19, .07, 0],
                  rgba=dark, group=GROUP, contype=0, conaffinity=0)
    box(base, "mast", [0, -.15, .8], [.035, .025, .72], light)
    box(base, "head", [0, -.09, 1.5], [.05, .05, .03], dark)

    # x = right, y = forward (the robot's nose), z = up
    lift = base.add_body(name="lift", pos=[0, 0, 0])
    lift.add_joint(name="lift", type=J.mjJNT_SLIDE, axis=[0, 0, 1], range=LIFT, damping=200, armature=1)
    box(lift, "carriage", [0, -.06, 0], [.04, .12, .035], dark, mass=.8)
    part = lift
    for k in range(STAGES):
        w = .028 - .006 * k
        part = part.add_body(name=f"stage{k + 1}")
        part.add_joint(name=f"slide{k + 1}", type=J.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, STROKE],
                       damping=80, armature=.5)
        box(part, f"stage{k + 1}", [0, -.06, 0], [w, .125, w], light, mass=.25)
    palm = part.add_body(name="palm", pos=[0, PALM_AT_REST, 0])
    box(palm, "palm", [0, -.012, 0], [.075, .012, .022], dark, mass=.15)
    box(palm, "eye", [0, -.005, CAMERA_UP], [.016, .012, .012], accent, mass=.03)
    box(palm, "eye_post", [0, -.014, CAMERA_UP / 2], [.006, .005, CAMERA_UP / 2], dark, mass=.02)
    for side, s in (("left", -1), ("right", 1)):
        f = palm.add_body(name=side, pos=[s * .008, 0, 0])
        f.add_joint(name=side, type=J.mjJNT_SLIDE, axis=[s, 0, 0], range=[0, OPENING / 2], damping=20,
                    armature=.05)
        box(f, side, [s * .004, .05, 0], [.004, .05, .014], dark, solid=True, mass=.04,
            friction=[1.2, .01, .001], condim=4, solref=[.01, 1])           # rubber-faced pads
    for name, kp, force in [("lift", 4000, 150)] + [(f"slide{k + 1}", 1500, 60) for k in range(STAGES)] \
            + [("left", 600, 12), ("right", 600, 12)]:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp)
        a.forcerange, a.forcelimited = [-force, force], True
    # the arm carries its own weight through the lift, not the physics of a real gearbox
    for b in spec.bodies:
        if b.name in ("lift", "palm", "left", "right") or b.name.startswith("stage"):
            b.gravcomp = 1.0
    return base
