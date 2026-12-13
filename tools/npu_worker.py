"""Runs the depth model on the Snapdragon NPU. Started by robot/npu.py with a WINDOWS Python, because
WSL has no access to the NPU; they talk through stdin/stdout: an 8-bit RGB picture in, 16-bit depth out.

    python.exe npu_worker.py <folder>             serve depth518.ctx.onnx (made by --compile)
    python.exe npu_worker.py <folder> --compile   prepare the model for this NPU, once (~20 s)
"""

import os
import sys
from pathlib import Path

import numpy as np

SIDE = 518
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255                  # what the model expects
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def options(ort, qnn):
    ort.set_default_logger_severity(3)
    ort.register_execution_provider_library("QNNExecutionProvider", qnn.get_library_path())
    npu = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"
           and d.device.type == ort.OrtHardwareDeviceType.NPU]
    if not npu:
        sys.exit("no NPU found")
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")      # all on the NPU, or fail
    so.add_provider_for_devices(npu, {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1",
                                       "htp_graph_finalization_optimization_mode": "3"})
    return so


def main() -> None:
    home = Path(sys.argv[1])
    out = os.fdopen(os.dup(1), "wb")                  # keep the pipe for replies ...
    os.dup2(2, 1)                                     # ... the driver prints to stdout
    import onnxruntime as ort
    import onnxruntime_qnn as qnn
    so = options(ort, qnn)
    if "--compile" in sys.argv:
        # Saved by a live session, not by ort.ModelCompiler: that one's file runs 3x slower here.
        for key, value in (("enable", "1"), ("file_path", str(home / "depth518.ctx.onnx")), ("embed_mode", "1")):
            so.add_session_config_entry(f"ep.context_{key}", value)
        ort.InferenceSession(str(home / "depth518.onnx"), so)
        return
    session = ort.InferenceSession(str(home / "depth518.ctx.onnx"), so)

    def depth(rgb):
        x = ((rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        return session.run(None, {"x": np.ascontiguousarray(x)})[0]

    depth(np.zeros((SIDE, SIDE, 3), np.uint8))
    out.write(b"ready\n")
    out.flush()
    size = SIDE * SIDE * 3
    while len(data := sys.stdin.buffer.read(size)) == size:
        out.write(depth(np.frombuffer(data, np.uint8).reshape(SIDE, SIDE, 3)).astype(np.float16).tobytes())
        out.flush()


if __name__ == "__main__":
    main()
