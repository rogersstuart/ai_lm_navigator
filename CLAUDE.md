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

## Where we left off — rendering is SOLVED; run an episode

State: **the rendering blocker is resolved.** We run on **paid Colab with an A100** (a real
graphics GPU). CloudRendering (Vulkan) initializes and produces frames + metadata. Last
confirmed step: the Controller reached AI2-THOR's own parameter validation (i.e. Unity was
fully rendering); the LLM episode is the next thing to confirm end-to-end.

**What the blocker was (history, do not repeat the dead ends):** *free* Colab's T4 is
**compute-only** (no graphics driver), so Vulkan only exposes `llvmpipe` (CPU) and Unity
segfaults (`returncode=-11`). That is a hardware limit — `libvulkan1`/`vulkan-tools`/an ICD
cannot fix a compute-only GPU. A **paid A100/L4/V100 runtime** has a full graphics driver and
works. The X-server (GLX) path also renders on the A100 but throws Xlib `BadIDChoice` (opcode
148) hangs — **prefer CloudRendering/Vulkan**, not X.

**Two fixes that make it work (both already applied in the repo):**
1. **Register the NVIDIA Vulkan ICD** — Colab ships the driver but not the manifest. Write
   `/usr/share/vulkan/icd.d/nvidia_icd.json` → `{"file_format_version":"1.0.0","ICD":
   {"library_path":"libGLX_nvidia.so.0","api_version":"1.3.277"}}`. Then
   `vulkaninfo --summary | grep deviceName` MUST list `NVIDIA A100` (not just llvmpipe).
2. **`snapToGrid=False`** in the Controller — required because `rotateStepDegrees=30` is not a
   90° grid step. Without it AI2-THOR raises a RuntimeError. Already set in `build_controller`.

**⚠️ Colab setup does NOT persist:** a fresh runtime wipes the pip installs *and* the ICD file,
so CloudRendering segfaults again until you re-run setup. Use **`run_colab.ipynb`** (cells 1–2
do the install + ICD + assert the real GPU); always run those first on a new runtime.

**Immediate task — run it (in `run_colab.ipynb` on a paid A100 runtime):**
```bash
# After notebook cells 1-2 confirm "NVIDIA A100" under Vulkan, and key is set:
python agent.py --scene FloorPlan10 --target Mug --max-steps 30 --debug --video run.mp4 --trace run.jsonl
```
Watch the per-step `step | target | action | reasoning` log to see the LLM reason toward the
target. Report results to the user.

**If rendering ever regresses to segfault:** check `~/.config/unity3d/.../Player.log`; the
usual cause is a fresh runtime that lost the ICD (re-run notebook cell 2). The free-but-text
fallback discussed was **ALFWorld** (CPU, no rendering) — only relevant if a paid GPU isn't
available.

## The code

**Current agent: `agent.py` with `--brain vision` (default), in `robot/brain.py`.** Every decision
sends GPT the camera frame(s) AND a top-down map built from depth (`robot/topdown.py`), and GPT picks
the action (go_to an image point, explore a numbered edge, turn, ...). The stack below drives.
The user decided this explicitly: **the deciding model must see frames** (the older text-only
deciders worked poorly). `--brain ranker` is the older detector + text ranker, kept for comparison.
`success` is confirmed by the simulator; `claimed` is only the robot's belief. Tests:
`python tests/test_brain.py` runs the whole loop in a fake room, no GPU or API key.

**Default brain: `--brain poi` (`robot/poi.py`), the user's idea.** GPT only looks and judges: it
pins points of interest in the photos with a chance for each; geometry (camera ray + model depth) puts
them on the map and the robot zooms in, walks and revisits nothing by itself. `--goal identify`
(default) ends when a zoomed-in second look confirms the target; the referee then checks which object
the robot is really pointing at. `--brain vision` (GPT picks every move) is kept for comparison.

**Grabbing (`--goal grab`, MuJoCo only): GPT says WHAT, with one box; a subsystem decides HOW** (user
decision -- asking GPT again in the gripper pictures made it switch to a different mug). `robot/arm.py`:
the arm (lift + straight telescope + two fingers + gripper camera; real contact physics).
`robot/track.py`: the box fixes the line of sight; plane-sweep over known gripper-camera heights finds how
far along it the thing is (1-3 cm). Always compared with the ORIGINAL picture and all earlier ones, so it
can't slide over to an identical twin. `robot/clutter.py`: height map of the table around the target
(depth-model picture scaled so that the target comes out at its measured distance), used to choose the
side from which the arm has a clear strip, BEFORE walking; ~90% right per standing spot from one look.
`robot/grasp.py` ties it together and goes round the table if a side is blocked. Lessons: check the arm's
own encoders (it once hit a statue and closed on air), and partly hidden targets are the hard case. Stow the
arm while driving: raised, it blocks the main camera and the map gets a phantom obstacle. Known gaps: the
table map misses thin things (that statue); light things in the way get pushed over, not noticed; long things lying crosswise (ladles) mostly fail.
Old vs new grabber on 115 fresh starts in 11 kitchens: 78% -> 85% (before the stowing fix).

**Drills (`robot/drills.py`, also "Test gripper" / "Test driving" in the app)**: one subsystem at a time,
no GPT, the simulator hands over the box and referees. `python -m robot.drills grab FloorPlan10 --starts 2`.
Use these to judge any change to grabbing or driving; single runs mislead.

**The app (`app.py`, `gui/`, `Robot Navigator.bat`)**: the user's graphical front end -- choose map, start
and target, watch live, read the prompt log. Plain standard-library web server on localhost + one HTML
page, no build step. `gui/session.py`: one thread owns the simulator; `agent.run_episode(c, args, watch)`
streams to it. `gui/runlog.py`: `LoggedClient` wraps the OpenAI client, so the log is exactly what was
sent. Floor plan, target markers and verdicts are for the person only and must never reach robot or GPT.
The API key is remembered (user request) in
`~/.config/ai_lm_navigator/openai_key`, mode 600: never in the repo, a log or an answer of the server. `tests/test_app.py` runs it all with a scripted GPT. All model-view panels
must show the same moment.

**Live view (`gui/live.py`), user rules: at least 24 fps in motion, highest render quality (never turn
quality down for speed), and the robot must not look faster than it could be.** A second renderer plays
each step as sub-steps at SPEED/TURN on a fixed clock, a few frames ahead; the simulator waits for it.
It is for people only; "What the model sees" shows the pictures the robot and GPT work from.

**NPU (`robot/npu.py`, `tools/setup_npu.py`, `tools/npu_worker.py`)**: the same depth model on the
Snapdragon NPU, ~60 ms instead of ~430 ms, <1% different. WSL can't reach the NPU, so a private Windows
Python runs it, talking through a pipe; falls back to the CPU (`NAV_NPU=0` forces that). Save the model
from a live session, not with `ort.ModelCompiler`: that file runs 3x slower.

**Camera: fixed, zoom only (user decision).** Pan/tilt was tried and dropped as too complicated: to
look elsewhere the robot turns its body. GPT's `zoom` points at something in a picture and gets a sharp
close-up of it (a crop from a high-resolution camera). Synonyms count (`robot/targets.py`: a cup is a
mug). To debug driving, compare exact vs model depth offline: the planner is fine, the map is what breaks.

**Hard rule from the user: no fake depth.** Any depth that reaches GPT (map, distances, remembered
objects) comes from the depth model. `--brain vision` refuses `--depth thor`; simulator depth exists
only for `eval/depth_eval.py`. Scale comes from the camera height (`robot/scale.py`): find the lowest
level surface, over several frames. (Treating the lower image half as floor made kitchens ~2.3x too
big.)

**Runs locally, no Colab:** the user's laptop is ARM (Snapdragon X Elite, WSL2), which AI2-THOR does
not support, so `robot/mujoco_sim.py` runs the same FloorPlan rooms in MuJoCo behind THOR's Controller
interface (`--sim`, automatic on ARM). Setup: `./setup_local.sh`; Python env `~/.venvs/ai_lm_navigator`.
`robot/mujoco_render.py` relights the rooms and renders with Filament on the Adreno GPU (Mesa d3d12)
in a worker process, because Filament crashes on teardown/reload. More than ~24 shadow maps makes it
drop every light silently. MuJoCo's classic renderer hangs on this GPU.

`navigator.py` below is the original v0: text-only, never sends an image. Reference only.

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
- **Observations: camera frames + top-down depth map to the deciding model** (user decision,
  Dec 2026; replaces the original "semantic text, not pixels").
- **Cost-sensitive ("cheap"):** prefer free/low-cost; one multi-image LLM call per decision, not per motor step.
- **LLM:** OpenAI, default `gpt-6-luna` (user's choice; `gpt-5.4-mini` mistook a vase and a pot for a mug), via `OPENAI_API_KEY`.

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
