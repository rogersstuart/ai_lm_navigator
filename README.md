# ai_lm_navigator

LLM-driven object-goal navigation in **AI2-THOR** (photorealistic, interactive homes),
designed to run cheaply on a **free Colab GPU**. This is the v2 branch of the PyBullet
project (`ai_lm_simulator`): same core idea — an **LLM as the deliberative navigation
policy** — moved to a simulator built for embodied AI, where LLM navigation actually shines
(commonsense about where objects are, language reasoning), instead of a grid maze.

## Why this setup

- **AI2-THOR / ProcTHOR**: free, photorealistic, *interactive* houses; the de facto platform
  for LLM-agent navigation research. No API keys, no scene-license friction.
- **Free Colab GPU**: AI2-THOR renders headlessly via `CloudRendering` (Vulkan) on Colab's
  free tier — the cheapest way to get real rendering without owning a GPU.
- **GPT sees what the robot sees**: each decision sends the camera frames plus a top-down map
  built from depth, and GPT picks the next action (`robot/brain.py`). Planning, driving and
  localization stay classical. (`navigator.py` is the original text-only v0.)

## Ported IP from v1

- LLM as the policy emitting **high-level actions**
- **perception → plain language** layer (`format_observation`)
- self-managed **NOTES scratchpad** memory
- the prompt/role design

## How to run locally (no Colab, no GPU box)

The same iTHOR rooms run in MuJoCo, including on ARM laptops, lit and rendered with a physically
based renderer. In WSL or Linux:

```bash
./setup_local.sh FloorPlan10          # once: Python env + room (~0.5 GB of shared objects)
export OPENAI_API_KEY=...
~/.venvs/ai_lm_navigator/bin/python agent.py --scene FloorPlan10 --target Mug \
    --debug --video run.mp4 --trace run.jsonl
```

Add `--goal grab` to have it pick the target up with its arm.

More rooms: `python tools/get_mujoco_scenes.py kitchens`. Depth always comes from a depth model
(Depth-Anything V2) looking at the camera image, never from the simulator.

## How to run (Colab)

1. Open `run_colab.ipynb` in Google Colab. **Runtime → Change runtime type → GPU.**
2. Run the install cell.
3. `git clone` this repo (the notebook has a cell for it).
4. Set `OPENAI_API_KEY`.
5. Run: `!python agent.py --scene FloorPlan10 --target Mug --debug --video run.mp4`

Kitchen scenes `FloorPlan1`–`FloorPlan30` contain `Mug`, `Apple`, `Bread`, etc. The agent
explores until the target is in view and within ~1.5 m (ObjectNav-style success).

## Status

**v0 — first Colab run is the integration test.** The code was authored without a local GPU
(AI2-THOR can't render on a CPU box), so the AI2-THOR API specifics may need small fixes from
the first run's logs. Paste errors back and we iterate.

## Roadmap

- Swap iTHOR scenes for **ProcTHOR-10k** (10k procedural houses) for generalization.
- Add success/SPL metrics over many episodes.
- Natural-language **instruction following** (VLN-style) to push where the LLM shines.
