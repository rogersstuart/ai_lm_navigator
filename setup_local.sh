#!/usr/bin/env bash
# One-time local setup (WSL/Linux, x86 or ARM):  ./setup_local.sh [FloorPlan10 FloorPlan1 ...]
set -euo pipefail
cd "$(dirname "$0")"
VENV="${NAV_VENV:-$HOME/.venvs/ai_lm_navigator}"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# Without an NVIDIA GPU, get the CPU build of torch: the default one drags in ~4 GB of CUDA libraries.
command -v nvidia-smi >/dev/null || "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q -r requirements-local.txt
"$VENV/bin/python" tools/get_mujoco_scenes.py "${@:-FloorPlan10}"
echo
echo "Ready. Next:"
echo "  export OPENAI_API_KEY=...        # your key"
echo "  $VENV/bin/python agent.py --scene FloorPlan10 --target Mug --debug --video run.mp4 --trace run.jsonl"
