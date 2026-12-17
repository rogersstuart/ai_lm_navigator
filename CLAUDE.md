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

**`--brain vision`, in `robot/brain.py`.** Every decision sends GPT the camera frame(s), and in words what the
robot's map knows (numbered unexplored edges, remembered objects); GPT picks the action (go_to an image point, explore
a numbered edge, turn, ...). No picture of the map since 2026-12-17 (user decision, see "Search" below). The stack below drives.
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
decision). The user wants industry-standard algorithms and open source here, never an LLM in the loop, and
all approach sides known up front ("observe; if there are things in the way try the other side").
- `robot/arm.py`: the arm, a SCARA on a lift with a 3-axis wrist and a 12 cm hand, ~$94 of parts (budget:
  < $100; simulation only so far). Chosen on evidence: it can grasp 91% of the visible objects in 4 kitchens,
  against 74% for a $1,200 Seeed reBot, 39% for the old straight arm, 29% for an SO-101. Closed-form inverse
  kinematics. Moves: velocity feed-forward and rounded corners, or the servos lag and that feels like a touch.
- `robot/track.py`: exact place of the target: the box fixes the line of sight, plane-sweep over several
  known camera places finds how far along it.
- `robot/stereo.py`: the arm moves its camera sideways, two pictures give true distances (~1 cm); the depth
  model only fills in between (alone it squashes a scene: 17 cm off). Textureless black things stay hard.
- `robot/space.py`: TSDF map + distance field around the target. Unseen is not free; nor is what is hidden
  behind a surface. The robot's BODY is checked in this map too -- that one fix took 4 kitchens from 65% to 88%.
- `robot/stand.py`: every floor spot x every grasp at once (~0.1 s) = all sides it can be taken from.
- `robot/motion.py`: OMPL RRT-Connect, wide berth first. `robot/grasp.py` ties it together.
- `grasp.pick_up`: if a grab fails, step back, look from another side (one more box from GPT), start afresh once.
- Just before the hand closes in, GPT boxes the target once more in a close-up from the hand camera (`look_close`,
  `brain.find_close`; the user's idea). Box off from where the hand aims: correct the aim (known height + new line of
  sight) and look again; do NOT measure anew from several places, that failed 19 of 25 times. Not in the picture: step
  back, second try. Real gpt-6-luna on 150 saved close-ups (2026-12-15): finds the target in 95%, boxes are tight. It
  cannot tell salt from pepper shakers.
  Full exams (2026-12-15, of 135): 122 with the simulator answering, 113 with the real GPT asked "is there a <target> in
  it?" (from that close it won't call a ladle's handle a ladle), 115 with the real GPT given the picture it chose the
  target in as well and asked for that same thing, 120 WITHOUT the close look (drills `--no-close-look`). So it gains
  nothing in simulation, even with perfect answers; the user has yet to decide whether the app keeps it.
- Asking GPT after lifting what the hand holds (`brain.in_hand`, drills `--check-held`) is OFF: with the real GPT it
  rejected 14 of 114 right grabs and caught 0 of 2 wrong ones. Held things are too close and cut off.
- In the drills the simulator plays GPT, always right. `--gpt` lets the real one look at the close-ups (a few cents).
  The renderer's near plane is 1 cm: at 5 cm it cut away the near side of what the hand held (an apple was a shell).
- Why grabs miss (2026-12-16, 25 hardest cases): (1) the map left the target out as an obstacle for EVERY arm move, so the
  arm swept light things over on the way there: now only the last straight move ignores it (`Space.guard`). (2) It grabbed
  although the look from above showed nothing there: 4 of 14 held, against 21 of 30 after a clear look; now it looks from
  another side first. (3) Needless turning, up to 10 full circles per grab, and with it heading errors: going past the
  spot in fixed 25 cm steps, and swinging back and forth in `_settle`. All three changed. Measured on those 25, two runs each,
  without the close look: the hand closes on nothing 2 and 3 times instead of 12 and 11, but picked up 17 and 17 (was 15 and 17),
  because it now takes hold of a neighbour instead (4 and 2 wrongly sure, 5 of 6 for a shaker, aim 11-23 cm off). That is what the
  close look is there to catch; not yet measured together. Driving towards the counter (`_approach`) still turns ~340 degrees.
- After a miss (`_look_for_it`): things tip over and ROLL (user), so wait until it lies still, look down from above, one
  new box, measure it anew as it lies. The real GPT has not been tried on that question. The simulator used to treat what
  had tipped over as still upright; runs before 2026-12-16 have that flaw.
Measured and dropped, don't retry without a new idea: a distance (ToF) sensor in the hand, the target as a landmark
against drift, outlines from above by height instead of colour.
Lessons: fold the arm before the body turns or moves; never trust one lucky run, use the drills; when stuck,
let the referee say which HALF of the plan is wrong (`chosen spot: the robot CAN/CANNOT stand there ...`).

**Drills (`robot/drills.py`, also "Test gripper" / "Test driving" in the app)**: one subsystem at a time,
no GPT, the simulator hands over the box and referees. `python -m robot.drills grab FloorPlan10 --starts 2`. `floor` puts small things on open floor first.
Use these to judge any change to grabbing or driving; single runs mislead. The exam is a fixed list of 135 grabs,
`--cases eval/grab_cases.json` (~2.5 h in two processes; the same version varies by 5-8 cases). `--real` = like real
hardware: position from wheel encoders + gyro (`odometry.WheelsAndImu`), play in the arm's joints
(`MujocoController.loosen`). Always report that score too: 87% with perfect hardware, 81% with `--real` (2026-12-14); 90-92% with `--real`
since the head cameras and the close look (2026-12-15: 124 and 122 of 135, 0 grabs wrongly sure, was 5; simulator in GPT's place).
Play turns the camera between two pictures; `stereo.level` works that out from the pictures themselves.

**The app (`app.py`, `gui/`, `Robot Navigator.bat`)**: the user's graphical front end -- choose map, start
and target, watch live, read the prompt log. Plain standard-library web server on localhost + one HTML
page, no build step. `gui/session.py`: one thread owns the simulator; `agent.run_episode(c, args, watch)`
streams to it. `gui/runlog.py`: `LoggedClient` wraps the OpenAI client, so the log is exactly what was
sent. Floor plan, target markers and verdicts are for the person only and must never reach robot or GPT.
The API key is remembered (user request) in
`~/.config/ai_lm_navigator/openai_key`, mode 600: never in the repo, a log or an answer of the server. `tests/test_app.py` runs it all with a scripted GPT. All model-view panels
must show the same moment.

**Quest 3 (`quest/`, read `quest/README.md`)**: the headset joins the app's ONE robot and room (`Headset.frame`, with
`session.sim` as the lock on who moves the robot). Pointing + trigger = `session.ask_grab`: the person says WHAT, like GPT's box;
`drills.grab(c, oid)` without a start does the rest from where the robot is. The box then comes from the simulator. `native/hands.h`
draws the controllers with finger positions on the headset (user request). While somebody looks, the app's live view shows what they
see (`LiveView.guest`) instead of drawing its own: three renderers were too much. Shadow maps cost most, pixels next to nothing:
22-24 pictures/s on "smooth". Windows' Python runs the Wi-Fi bridge (`quest/lan.py`), as nothing from Wi-Fi reaches WSL.
Taking over (`session.take_over`, left stick / "Take over"): driving and the arm together (`robot/manual.py`, real contacts,
stops at furniture); handing back resumes the interrupted job from where the robot is (`ask_run(..., here=True)`, `ask_grab`).
Rearranging (`MujocoController.rearrange`/`movables`): move chairs and loose things, open doors and drawers, also mid-run
(applied between steps); the layout survives resets until another room loads; `_clear` follows moved furniture.
Video: H.264 on the processor (PyAV/libx264, ~15 ms), 1536 per eye, drawing overlapped with packing (two requests in
flight, `X-Order` keeps H.264 in sequence). The laptop's Qualcomm HEVC encoder held 5-7 pictures back (~320 ms): not
usable as is. On battery the rate halves. Glow (bloom) and "ssct" are off everywhere: they spoiled pictures on this GPU.
Turning with the arm out (no fold when the 3D map shows room, `_arm_may_stay_out`): 39 of 50 hard grabs vs 34, 0 knocks.
X-ray (B, `gui/belief.py`): the job's depth pictures fused into a volume (hits add, looking through fades), marching
cubes -> one mesh with the planner's floor (`Planner._layers`), its path and believed pose; handed over in
`agent.show_live`, people only. `quest/render.py: _Xray` draws it with a SECOND Filament engine (this binding renders
only one scene per engine: a second scene throws) and lays it over the dimmed room. Costs ~70 ms a picture so far. Controller fit: settings, B (`hands.h:
controller`, fitted to the user's fingertips on the buttons; WebXR's grip is not OpenXR's).
Still to come: menus in the headset, recording takeovers as test cases. Old separate modes: commit 78af0af.

**Live view (`gui/live.py`), user rules: at least 24 fps in motion, highest render quality (never turn
quality down for speed), and the robot must not look faster than it could be.** A second renderer plays
each step as sub-steps at SPEED/TURN on a fixed clock, a few frames ahead; the simulator waits for it.
It is for people only; "What the model sees" shows the pictures the robot and GPT work from.

**NPU (`robot/npu.py`, `tools/setup_npu.py`, `tools/npu_worker.py`)**: the same depth model on the
Snapdragon NPU, ~60 ms instead of ~430 ms, <1% different. WSL can't reach the NPU, so a private Windows
Python runs it, talking through a pipe; falls back to the CPU (`NAV_NPU=0` forces that). Save the model
from a live session, not with `ort.ModelCompiler`: that file runs 3x slower.

**Camera: tilt servo on the head, no pan (user decision 2026-12-16; was "fixed, zoom only").** Level, the head
camera (1.58 m up, 90 degrees) sees no floor nearer than 1.6 m: things dropped near the robot were invisible. Both head
cameras sit on one bar that tilts (`MujocoController.HEAD_TILT`, `LookDown`/`LookUp`, -30..60 degrees); the robot reads
the angle like an arm joint (`ThorSensorSource.tilt`). To look sideways it still turns its body. It DRIVES level
(`Follower.goto` levels it): tilted 20 degrees, the map got twice the phantom obstacles (floor seen steeply, a small depth
error lifts it into the obstacle band) and 4 of 8 drives past a moved chair arrived instead of 8. It tilts to LOOK at a
target (`Grabber.LOOK_AT`, `tilt_towards`; drills `--level` turns it off): a mug on the floor 0.9 m ahead is seen at once
instead of never; 27 exam grabs: 26 with it, 25 level. The lift goes down to 0.25 m (was 0.40; user approved, the rails
already reached), exam unchanged. Things on the floor: 16 of 18 (`python -m robot.drills floor FloorPlan1 FloorPlan2 FloorPlan4
FloorPlan5 FloorPlan10 FloorPlan11`, 3 per room; was 12 with the potatoes and an egg failing). From 2-2.5 m the head cameras put
small low things 2-5 cm too far along the line of sight, i.e. partly UNDER the floor, out of the hand's reach: "no side",
and it gave up without going nearer. Now `Grabber._know` slides it back along the line until it rests on the floor (whose
height the robot knows exactly), and a measured table is never below the floor. Left: lettuce (21 cm, wider than the hand).
**The robot keeps its map** (`robot/keeper.py`, user request): from the moment a room is loaded, between jobs too (a
picture whenever it is moved, turned or the room changes); jobs start from it (`args.grid`, `drills.grab(grid=)`), the
look-around before a grab is skipped where the map knows the area (`_knows_around`), the X-ray keeps growing. Search
falls back to "parts of the room not looked at in THIS search" when the map has no unexplored edges left. GPT's `zoom` points at something in a picture and gets a sharp
close-up of it (a crop from a high-resolution camera). Synonyms count (`robot/targets.py`: a cup is a
mug). To debug driving, compare exact vs model depth offline: the planner is fine, the map is what breaks.
**Floor sensors and a bumper (user decision 2026-12-17, ~$50-60):** the robot drove over a soap bottle the user put on
the floor. The cameras' map ignores everything under 20 cm (depth too noisy there), the level head sees no floor nearer
than 1.6 m, and the simulated body only collided from 8 cm up. Now:
- The body reaches down to 2 cm (`mujoco_sim.BOTTOM`). The bumper ring stops a move AT the contact, not all or nothing,
  and says which of its three switches was pressed (`metadata["bumper"]`: left/front/right). `Follower` marks the bump
  there (it used to mark straight ahead, and pushed 6 times against an apple touched at 45 degrees), and backs off 8 cm
  before going on (touching an egg beside it, the next plan went the same way and grazed it six times).
- Three VL53L5CX (8x8 zones, 45 degrees each) on ONE bracket at the front, 6 cm up, fans crossed, tilted up half a zone
  (`MujocoController.floor_ranges`, `FLOOR_TOF`). Spread round the rim they left a gap 20 degrees off ahead where nothing
  was ever seen. A zone reports its CLOSEST echo: level, the floor 0.6 m ahead hid an egg behind it.
- `OccupancyGrid.low`: a second layer filled only from them, combined as "an obstacle in either layer"; it can never clear
  what the cameras saw. Floor or obstacle is judged per zone: is the echo about where the zone's lowest edge meets the floor?
  Cleared only where a ray ran under 4.5 cm. Obstacles only within 1.5 m (farther, one in six cells was 20 cm off).
  Found within 1.2 m: potatoes 19 of 20, eggs 23 of 24, mugs 18 of 23, soap bottles 13 of 19.
- `Follower._in_the_way`: before each step, if the map shows something in the strip the body will sweep, replan now (not
  4 steps later), or turn to face the path exactly (it drove up to 20 degrees off it, and clipped what the plan went round).
- Drill: `python -m robot.drills drive FloorPlan1 FloorPlan2 FloorPlan5 FloorPlan10 FloorPlan11 --starts 5 --clutter 3
  --seed 11` (small things put on the way; `--no-floor-sensors` to compare): 25 of 25 arrived and 27 bumps with the
  sensors, 24 of 25 and 70 bumps without. Moved-chair drives: 8+8 of 16, 25 bumps (39 the day before). Grab exam (27,
  --real) unchanged: 25. The headset test waits for a frame in which it had the robot (none while the map keeper takes a
  picture).
They tell the robot THAT something is there, not WHAT: finding a dropped thing in a search still needs the head to look
down (offered, not yet approved).
The base disc is solid in the physics too (things rolling or knocked against the robot stop at it). Headset tests
`test_arm_and_driving_at_once` (robot found inside something) and `test_rearranging` (beam never reaches the chair) fail
now and then in the full suite, with and without the camera model, and pass alone: they depend on where earlier tests leave
the robot.
**Real cameras (`robot/camera_model.py`, user request 2026-12-17):** the robot's pictures (both head cameras, the zoom, the
hand camera) go through a lens, a sensor and a camera's processing: softer corners, colour fringes, darker corners,
photon + read noise per colour (cleaner when many sensor pixels are binned into one), a Bayer mosaic when a picture pixel is
about one sensor pixel, clipping, auto exposure and white balance each a little off, muted colours, sharpening. A zoom past
the sensor's pixels (12 MP head, 2592 px across the 90 degrees) is soft and grainy like digital zoom; the fixed-focus hand
camera (5 MP, focus 25 cm) blurs what is very near (thin-lens circle of confusion from the simulator's depth: used for
that only). Left out on purpose: lens distortion (a real robot straightens its pictures from a calibration) and motion
blur (it takes pictures standing still). Never on what people see (live view, headset: `mirror.camera_effects = False`).
~21 ms a head picture, ~56 ms a hand picture. Off: `NAV_CAMERA_FX=0`, drills `--clean-cameras`. Measured with it: grab exam
(27, --real) 25 (same two misses as without), floor drill 15 of 18 (16 without; a 12 cm tomato at the hand's limit),
clutter drives 24 of 25 and 26 bumps (25 and 27 without; the miss is the egg-beside-the-robot case, which fails without
it too with other clutter). Depth model error on single pictures unchanged (39-76% either way). Searching with the real
GPT on these pictures is not measured yet (costs money).

**Search: looking down, and the map (user requests 2026-12-17).** When GPT does not see the target in the level
look-around, the robot looks around once more with its head tilted down 40 degrees (`PoiAgent.LOOK_DOWN`; the level
head sees no floor nearer than 1.6 m) and asks again; seen there, the head stays down for the close look. Those pictures
stay out of the map (tilted, phantom obstacles). Pins remember their height (`Pin.height`): one on the floor is visited
looking down at it. Test: `test_search_looks_down_when_not_seen_at_eye_height`.
**GPT gets no map (user decision 2026-12-17):** only photos, and in words the pinned places, unexplored edges and
remembered objects (distance and direction). `robot/topdown.py` is gone. Trial before that, with the real GPT (`eval/metrics.py --sim mujoco
--scenes FloorPlan1,FloorPlan2,FloorPlan5,FloorPlan10 --targets Mug,Apple,Bread --max-steps 10`, same starts, look-down
on in both): with the map 8 of 11 found, 2 wrong claims, 62 questions, 114k tokens in / 42k out, 31 m driven; without
it 9 of 11, 1 wrong claim, 65 questions, 104k in / 46k out, 20 m. The map is ~340 input tokens a survey (~12%); output
tokens (GPT's reasoning) are the larger cost either way. 11 searches each: no sign the map helps. `eval/metrics.py`
prints GPT questions and tokens per search (`VisionBrain.used`).
The app's live-view test stalled once per run (~235 ms, limit 150) in 3 of 8 runs with the look-down, never without it and
not in the last 5; not pinned down (the search takes 3 more pictures with 9 high-resolution tiles each).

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
- **Observations: camera frames to the deciding model, plus what the map knows in words** (user decision,
  Dec 2026; replaces the original "semantic text, not pixels"). The top-down map picture was dropped 2026-12-17
  (user decision, after a trial: it did not help).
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
