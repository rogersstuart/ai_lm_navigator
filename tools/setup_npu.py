"""Set up the Snapdragon NPU for the depth model (Windows on ARM + WSL). Once, about 2 minutes:

    ~/.venvs/ai_lm_navigator/bin/python tools/setup_npu.py

WSL cannot reach the NPU, so this puts a small private Windows Python (nothing is installed
system-wide) with ONNX Runtime and the converted model into %LOCALAPPDATA%\\ai_lm_navigator\\npu
(~450 MB; delete the folder to undo). robot/npu.py then uses it automatically.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot import npu

PYTHON = "https://www.python.org/ftp/python/3.13.1/python-3.13.1-embed-arm64.zip"
# Versions this was tested with; the checksums come from PyPI.
WHEELS = {"onnxruntime": "1.32.0", "onnxruntime-qnn": "2.9.0", "numpy": "2.5.5"}


def _get(url) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def install(home: Path) -> None:
    if not (home / "py" / "python.exe").exists():
        print("Python for Windows on ARM ...", flush=True)
        zipfile.ZipFile(io.BytesIO(_get(PYTHON))).extractall(home / "py")
    (home / "py" / "python313._pth").write_text("python313.zip\n.\n..\\site\n")
    for name, version in WHEELS.items():
        if (home / "site" / f"{name.replace('-', '_')}-{version}.dist-info").exists():
            continue
        print(f"{name} {version} ...", flush=True)
        files = json.loads(_get(f"https://pypi.org/pypi/{name}/{version}/json"))["urls"]
        f = next(f for f in files if "cp313-cp313-win_arm64" in f["filename"])
        data = _get(f["url"])
        if hashlib.sha256(data).hexdigest() != f["digests"]["sha256"]:
            raise SystemExit(f"{name}: damaged download")
        zipfile.ZipFile(io.BytesIO(data)).extractall(home / "site")


def convert(path: Path) -> None:
    """The depth model as an ONNX file. Its attention layers guard against NaN, which the NPU cannot do
    and valid pictures never need: those guards are taken out."""
    print("converting the depth model ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", tmp, "onnx",
                        "onnxscript", "onnx_ir", "ml_dtypes", "protobuf", "typing_extensions"], check=True)
        sys.path.append(tmp)
        import onnx
        import torch
        from transformers import AutoModelForDepthEstimation
        net = AutoModelForDepthEstimation.from_pretrained(npu.MODEL).eval()

        class Depth(torch.nn.Module):
            def forward(self, x):
                return net(x).predicted_depth
        raw = str(Path(tmp) / "raw.onnx")
        torch.onnx.export(Depth().eval(), (torch.zeros(1, 3, npu.SIDE, npu.SIDE),), raw, input_names=["x"],
                          output_names=["depth"], opset_version=18, dynamo=True, external_data=False)
        g = onnx.load(raw)
        tests = {n.output[0]: n.input[0] for n in g.graph.node if n.op_type == "IsNaN"}
        same, keep = {}, []
        for n in g.graph.node:
            if n.op_type == "Where" and n.input[0] in tests and n.input[2] == tests[n.input[0]]:
                same[n.output[0]] = n.input[2]
            elif n.op_type != "IsNaN":
                keep.append(n)
        for n in keep:
            for i, name in enumerate(n.input):
                while name in same:
                    name = same[name]
                n.input[i] = name
        del g.graph.node[:]
        g.graph.node.extend(keep)
        onnx.checker.check_model(g)
        onnx.save(g, str(path))
        sys.path.remove(tmp)


def main() -> None:
    local = subprocess.run(["cmd.exe", "/c", "echo %LOCALAPPDATA%"], capture_output=True, text=True, cwd="/mnt/c",
                           check=True).stdout.strip()
    home = Path(subprocess.run(["wslpath", local], capture_output=True, text=True, check=True).stdout.strip()
                ) / "ai_lm_navigator" / "npu"
    home.mkdir(parents=True, exist_ok=True)
    install(home)
    model, ready = home / "depth518.onnx", home / "depth518.ctx.onnx"
    if not ready.exists():
        if not model.exists():
            convert(model)
        print("preparing it for this NPU ...", flush=True)
        worker = Path(__file__).with_name("npu_worker.py")
        r = subprocess.run([str(home / "py" / "python.exe"), npu.windows_path(worker), npu.windows_path(home),
                            "--compile"], capture_output=True)
        if r.returncode or not ready.exists():
            raise SystemExit("The NPU did not accept the model:\n" + r.stderr.decode(errors="replace")[-1500:])
        model.unlink()
    link = npu.home()
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    link.symlink_to(home)
    npu.shared()
    print("Ready: the depth model now runs on the NPU.")


if __name__ == "__main__":
    main()
