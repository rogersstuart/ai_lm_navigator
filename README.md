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
- **Semantic-text observations**: the LLM reads a plain-language description built from
  AI2-THOR's object metadata (not per-step images), so episodes cost pennies and the model
  reasons over *meaning*, which is where it shines. (Vision can be added later as an ablation.)

## Ported IP from v1

- LLM as the policy emitting **high-level actions**
- **perception → plain language** layer (`format_observation`)
- self-managed **NOTES scratchpad** memory
- the prompt/role design

## How to run (Colab)

1. Open `run_colab.ipynb` in Google Colab. **Runtime → Change runtime type → GPU.**
2. Run the install cell.
3. Upload `navigator.py` (or `git clone` this repo).
4. Set `OPENAI_API_KEY`.
5. Run: `!python navigator.py --scene FloorPlan10 --target Mug`

Kitchen scenes `FloorPlan1`–`FloorPlan30` contain `Mug`, `Apple`, `Bread`, etc. The agent
explores until the target is in view and within ~1.5 m (ObjectNav-style success).

## Status

**v0 — first Colab run is the integration test.** The code was authored without a local GPU
(AI2-THOR can't render on a CPU box), so the AI2-THOR API specifics may need small fixes from
the first run's logs. Paste errors back and we iterate.

## Roadmap

- Swap iTHOR scenes for **ProcTHOR-10k** (10k procedural houses) for generalization.
- Add success/SPL metrics over many episodes.
- Optional **vision** ablation (send the RGB frame) to compare against semantic-text.
- Natural-language **instruction following** (VLN-style) to push where the LLM shines.
