"""Small offline MuJoCo grasp exercise, projected with the CPU practice camera."""
import numpy as np
import mujoco

from robot import arm
from robot.mujoco_sim import MujocoController
from .practice import PracticeRoom
from .manipulator import Manipulator, READY
from .observer import Observer
from .quality import SIZE
from .server import serve
from .simulator import Simulator, DepthPreview


class TableCamera(PracticeRoom):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.floor.difference_update((i, j) for i in range(-6, 7) for j in range(3, 9))
        self.faces = []
        for k in range(3):
            for sign in (-1, 1):
                local = np.roll([[sign, a, b] for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]], k, axis=1)
                self.faces.append((local, k, sign))

    def update(self):
        m,d = self.controller.m,self.controller.d
        faces = []
        for i in range(m.ngeom):
            pos, axes = d.geom_xpos[i], d.geom_xmat[i].reshape(3,3)
            size = m.geom_size[i]
            if m.geom_type[i] != mujoco.mjtGeom.mjGEOM_BOX:
                size = np.array([size[0], size[0], size[1]])
            for corners, k, sign in self.faces:
                normal = sign * axes[:,k]
                shade = .74 + .22*normal[2] - .11*normal[1] + .09*normal[0]
                colour = tuple(int(x) for x in np.clip(255*shade*m.geom_rgba[i,:3], 0, 255))
                faces.append((pos + (corners*size) @ axes.T, normal, colour))
        self.mesh = self._pack(faces)

    def _body(self):
        return self.mesh

    def rgb_part(self, pos, forward, up, window):
        return self.rgb(pos, forward, up, window[2]-window[0])


class TableRobot(MujocoController):
    def __init__(self):
        x, y, _ = arm.forward(READY)["grip"]
        spec = mujoco.MjSpec.from_string(f"""
        <mujoco>
          <compiler angle="radian"/>
          <option timestep=".002" cone="elliptic"/>
          <worldbody>
            <geom type="box" pos="0 0 -.035" size="2 2 .035" rgba=".65 .56 .46 1"/>
            <geom type="box" pos="0 .51 .875" size=".52 .24 .025" rgba=".21 .39 .45 1"/>
            <body name="block" pos="{x} {y} .925">
              <freejoint/>
              <geom name="block" type="box" size=".025 .025 .025" mass=".055"
                    friction="1.3 .02 .002" rgba="1 .57 .08 1"/>
            </body>
          </worldbody>
        </mujoco>""")
        arm.add_arm(spec)
        self.m = spec.compile()
        self._mj, self.d = mujoco, mujoco.MjData(self.m)
        self.x = self.z = self.yaw = 0.
        self.horizon = 48.
        self.objects = []
        self._play = np.zeros(6)
        self._fold_arm()
        self.camera = TableCamera(self)
        self._show()

    def _show(self):
        self._place_base()
        mujoco.mj_forward(self.m, self.d)
        self.camera.update()

    def _free_cells(self):
        return self.camera.floor

    def outside_view(self):
        pos = np.array([.78, .08, 1.42])
        forward = np.array([0, .41, 1.])-pos
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0,0,1])
        return pos, forward, np.cross(right / np.linalg.norm(right), forward)

    def stop(self):
        pass


class Bench(Simulator):
    def __init__(self):
        self.scene, self.size = "Grasp lab", SIZE
        self.robot = TableRobot()
        self.manipulator = Manipulator(self.robot)
        self.preview, self._cache = DepthPreview(), {}

    def advance(self, drive, turn, tilt, dt):
        super().advance(0, 0, tilt, dt)
        return bool(drive or turn)

    def observe(self, command, dt, entering):
        if entering:
            self.viewer = Observer(self.robot)
        self.viewer.update(self.robot, command, dt)
        self._cache.pop("god", None)
        return "Fixed base"


if __name__ == "__main__":
    serve(Bench, 8773)
