"""Launch the normal desktop app with a loopback-only spectator snapshot."""
import time

import app


def snapshot(session):
    # The same timeline drives the desktop renderer. Read its interpolated state
    # under the playback lock, never invoke the robot or advance physics.
    live = session.live
    with live._cond:
        state = session.snapshot()
        if not state["room"] or live._at is None:
            return {"room": None}
        if not state["live_on"] or live.error:
            return {"room": state["room"], "paused": True}
        frame = live._state_at(time.monotonic())
        return dict(room=state["room"], phase=state["phase"],
                    robot=[frame[k] for k in ("x", "z", "yaw")],
                    pitch=session.c.horizon, qpos=frame["qpos"].tolist())


class SpectatorHandler(app.Handler):
    def do_GET(self):
        if self.path == "/api/quest" and self._local():
            return self._json(snapshot(self.session))
        return super().do_GET()


if __name__ == "__main__":
    # Scoped to this launcher process. Reuse the desktop CLI and shutdown handling.
    app.Handler = SpectatorHandler
    app.main()
