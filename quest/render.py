"""Quest-only Filament worker. Submit all cameras together and encode before IPC."""
import multiprocessing as mp
import os
import traceback

import cv2
import numpy as np

from robot.mujoco_render import SceneCamera, _Filament, _device_name
from robot.mujoco_sim import MujocoController
from .quality import jpeg, encoders, PROFILE


class Renderer(_Filament):
    def batch(self, shots, sample_depth):
        """Each shot is (position, forward, up, window). Last two are auxiliary if requested."""
        if not hasattr(self, "_targets"):
            self._targets = {}
        jobs, pixels = [], []
        for i, (pos, fwd, up, window) in enumerate(shots):
            auxiliary = sample_depth == "extra" and i >= len(shots) - 2
            name = ("depth_eye" if auxiliary else "eye") + str(i)
            if name not in self._targets:
                buf = np.empty((256, 256, 3), np.uint8) if auxiliary else np.empty_like(self._rgb)
                self._r.target(name, buf)
                self._targets[name] = buf
            pixels.append(self._targets[name])
            # This Filament build only permits one read target per submission.
            # Encode in parallel with the next capture. Each has a separate buffer.
            self._render(name, pos, fwd, up, window,
                         shadows=PROFILE != "smooth", reflections=PROFILE == "detail")
            if not auxiliary:
                jobs.append(encoders.submit(jpeg, pixels[-1]))
        encoded = [job.result() for job in jobs]
        if any(p.max() < 8 for p in pixels):
            return None
        pair = None
        if sample_depth:
            pair = [cv2.resize(pic, (256, 256), interpolation=cv2.INTER_AREA) for pic in pixels[-2:]]
        return encoded, pair


def _worker(pipe, xml, size):
    try:
        if os.path.exists("/dev/dxg"):
            os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        name = _device_name()
        cam = Renderer(str(xml), *size)
        cam.rgb([0, 0, 1.5], [0, 1, 0], [0, 0, 1])
        pipe.send(name)
        while True:
            method, *args = pipe.recv()
            pipe.send(getattr(cam, method)(*args))
    except EOFError:
        pass
    except Exception:
        pipe.send(RuntimeError(traceback.format_exc()))
    finally:
        os._exit(0)  # Filament owns process-local graphics resources


class BatchCamera(SceneCamera):
    collecting = False

    def load(self, xml):
        self.close()
        self._xml, self._state = xml, None
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, xml, self._size), daemon=True)
        self._proc.start()
        child.close()
        self.gpu = self._receive()

    def _receive(self):
        reply = self.pipe.recv()
        if isinstance(reply, Exception):
            self.close()
            raise reply
        return reply

    def _ask(self, msg):
        self.pipe.send(msg)
        return self._receive()

    def close(self):
        if self._proc is not None:
            self.pipe.close()
            self._proc.kill()
            self._proc.join()
            self._proc = None

    def rgb(self, pos, forward, up):
        if self.collecting:
            return pos, forward, up, (0, 0, 1, 1)
        return super().rgb(pos, forward, up)

    def rgb_part(self, pos, forward, up, window):
        if self.collecting:
            return pos, forward, up, window
        return super().rgb_part(pos, forward, up, window)

    def batch(self, shots, sample_depth):
        msg = ("batch", shots, sample_depth)
        result = self._ask(msg)
        if result is None:
            # Retain SceneCamera's recovery from black frames.
            state = self._state
            self.load(self._xml)
            if state is not None:
                self.set_state(*state)
            result = self._ask(msg)
            if result is None:
                raise RuntimeError("Black image after renderer restart")
        return result


class QuestController(MujocoController):
    def reset(self, *args, **kwargs):
        # The parent constructor calls reset before loading the first room.
        if not isinstance(self.camera, BatchCamera):
            self.camera = BatchCamera(*self.camera._size)
        return super().reset(*args, **kwargs)
