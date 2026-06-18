# CLAUDE.md — ai_lm_navigator (handoff)

Read this first. It briefs a fresh Claude instance (likely now running **on a GPU machine**)
to continue work without the prior conversation.

## What this project is

LLM-driven **object-goal navigation in AI2-THOR** (photorealistic, interactive homes). The
**north star** the user stated: *"a project where LLM navigation can really shine."* That means
the environment should reward **semantic/language/commonsense reasoning** (find & approach an
object, follow instructions) — where an LLM beats classical planners — not pure geometric
pathfinding.

This is **v2** of a PyBullet project at `../ai_lm_simulator` (see "Lineage" below). We pivoted
to AI2-THOR because it's built for embodied-AI/LLM navigation and is where the LLM shines.

## ⚠️ Where we left off — DO THIS FIRST

State: **v0 code is written but has never run end-to-end successfully.** We were blocked by a
hardware limitation and just got access to a real GPU box (this machine, most likely).

**The blocker (do not repeat):** *free Google Colab cannot render AI2-THOR* — its GPU has a
**compute-only** driver (no Vulkan/OpenGL graphics), so Vulkan only exposes `llvmpipe` (CPU)
and Unity segfaults (`returncode=-11`). Installing `libvulkan1`/`vulkan-tools`/an NVIDIA ICD
does **not** fix a compute-only GPU.

**Immediate task — verify this box has GPU *graphics*, then run it:**
```bash
# 1. Is a GPU present, and does it expose GRAPHICS (not just CUDA compute)?
nvidia-smi -L
sudo apt-get update && sudo apt-get install -y libvulkan1 vulkan-tools
vulkaninfo --summary 2>/dev/null | grep -iE "deviceName"   # MUST list the real GPU, not only llvmpipe
#    If it only shows llvmpipe -> this box is also compute-only; see "If no GPU graphics" below.

# 2. Install deps
pip install ai2thor openai

# 3. Sanity check (headless-friendly via CloudRendering; first run downloads ~800MB Unity build)
export OPENAI_API_KEY=sk-...            # the user must provide their key
python -c "from ai2thor.controller import Controller; from ai2thor.platform import CloudRendering; \
c=Controller(agentMode='default', scene='FloorPlan10', gridSize=0.25, rotateStepDegrees=30, \
width=300, height=300, platform=CloudRendering); e=c.step(action='Pass'); \
print('frame', e.frame.shape, 'objects', len(e.metadata['objects'])); c.stop()"

# 4. Run an episode (the real payoff)
python navigator.py --scene FloorPlan10 --target Mug --max-steps 60
```
If the sanity check prints a frame shape and object count, **CloudRendering works** — proceed to
the episode and watch the per-step `step | target | action | reasoning` log to see the LLM
reason toward the target. Report results to the user.

**If no GPU graphics** (only llvmpipe) or rendering still segfaults: try an X-server path
(`apt-get install -y xserver-xorg; Xorg`/`xvfb` + Controller without `platform=CloudRendering`),
or tell the user this box is also compute-only. The free-but-text fallback discussed was
**ALFWorld** (CPU, no rendering) — only pivot there if a working GPU truly isn't available.

## The code

- **`navigator.py`** — the whole agent + runner (~200 lines, no local deps beyond `ai2thor`,
  `openai`). Key pieces:
  - `SYSTEM_PROMPT` / `LLMAgent` — the LLM is the policy. It receives a **plain-language
    observation** + its own **NOTES scratchpad** (its only memory, carried forward each step),
    and returns strict JSON `{reasoning, action, notes}`. Uses OpenAI `chat.completions` with
    `response_format={"type":"json_object"}`, model from `OPENAI_MODEL` (default `gpt-5.4-mini`).
  - `format_observation(event, target, last_ok)` — builds the language brief **from AI2-THOR
    semantic metadata** (`event.metadata['objects']`: visible objects, their bearing
    ahead/left/right and distance buckets, blocked-move feedback). **We deliberately do NOT send
    images** — text-semantic input is cheap and is where LLM reasoning shines.
  - `ACTIONS` — high-level: `move_ahead/move_back/turn_left/turn_right/look_up/look_down/done`,
    mapped to AI2-THOR `MoveAhead`/`RotateLeft`(rotateStepDegrees=30)/etc.
  - `run_episode(...)` — loop: observe → LLM decides → step → success check. Success =
    target objectType `visible` and `distance < 1.5 m` (ObjectNav-style), or LLM says `done`.
  - `build_controller(...)` — uses `CloudRendering` if importable; small default resolution
    (300×300) since we don't consume pixels.
  - `main()` — argparse: `--scene` (FloorPlan1–30 are kitchens with Mug/Apple/Bread/…),
    `--target`, `--model`, `--max-steps`, `--width/--height`.

- **`run_colab.ipynb`** — the Colab notebook (now known not to work on *free* Colab; keep for a
  paid cloud-GPU Colab or reference). Cells: pip+apt install, NVIDIA Vulkan ICD setup, upload
  `navigator.py`, set key, sanity check, run episode.

- **`README.md`**, `requirements.txt`, `.gitignore`. Git-initialized; commit as you go.

## Key decisions & constraints (already settled — don't relitigate)

- **Simulator: AI2-THOR / ProcTHOR** (free, interactive, the de-facto LLM-agent nav platform).
- **Observations: semantic text, not pixels** (cost + where LLM shines). Vision is a *later*
  ablation, not the default.
- **Cost-sensitive ("cheap"):** prefer free/low-cost; text-only LLM calls keep episodes to pennies.
- **LLM:** OpenAI, default `gpt-5.4-mini`, via `OPENAI_API_KEY`.

## Roadmap (after v0 runs)

1. Swap iTHOR `FloorPlanN` for **ProcTHOR-10k** (`pip install prior`; `prior.load_dataset(
   "procthor-10k")`) for generalization across 10k houses.
2. **Metrics**: success rate + SPL over many episodes/targets.
3. **Vision ablation**: optionally send the RGB frame to compare against semantic-text.
4. **Instruction-following (VLN)**: natural-language goals ("go to the kitchen and find a mug")
   — the setting where the LLM shines hardest. This is the most exciting direction.

## Lineage — v1 at `../ai_lm_simulator` (PyBullet)

Mature, working PyBullet sim with a full **realistic-robot autonomy stack**: a 3-state **EKF**
(wheel+gyro odometry, lidar wall-snap), a **log-odds occupancy grid**, BFS navigation, a
**regulated-unicycle controller**, recovery behaviors, and an OSM-derived world. We **ported**
its IP here: LLM-as-policy, perception→language, the notes scratchpad, the prompt design. We
left it because its OSM integration rasterized real streets onto a **grid maze** — the user
wanted genuine real-world 3D, not a reskinned maze, which led to this AI2-THOR pivot.

## Working with this user

- **Clarify before big moves**; they refine direction conversationally and dislike long
  multiple-choice menus — engage substantively, recommend, then confirm.
- They value **genuine realism over reuse shortcuts** — don't quietly approximate; flag tradeoffs.
- **Be honest about feasibility** up front (this whole pivot came from surfacing what the
  environment/tools can't do). Verify before promising.
