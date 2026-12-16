# Robot Navigator for Quest 3

**Robot Navigator** is an installable Android OpenXR app for Quest 3 and Quest 3S. The headset handles stereo presentation, tracking, Touch input and overlays. The PC renders a separate MuJoCo simulation and computes depth. The native app needs a running PC host. It has no browser or WebView dependency and never commands physical hardware.

## Install the headset app once

Use [RobotNavigator.apk](native/RobotNavigator.apk) with the Quest sideloading tool of your choice. On this Windows PC, enable developer mode and USB debugging, connect the headset with a data cable, authorize the computer inside the headset and double-click **Install Quest 3.bat**. The installer checks the connected device model and uses Android Platform Tools. Disconnect USB after installation.

## Control the arm and gripper

Use the native 1.3 app and the matching PC host. In **Quest 3.bat**, select **G** for the CPU Grasp Lab, or **S** then **L** for the MuJoCo kitchen. The lab has a fixed base, a table and a small orange block. The kitchen has a mobile base. The test card (**C**) and desktop spectator (**W**) have no gripper control.

Click the **left thumbstick (L3)** to cycle Drive → Hand → Joints → Drive. The headset shows the current mode, six joint readings, the gap in millimetres and how many fingers are touching something. Contact alone does not confirm a secure grasp. Use **A** with the grip released to change cameras. Outside is useful for checking reach and wrist angle. The gripper camera moves with the palm.

| While in Hand or Joints | Touch Plus input |
| --- | --- |
| Enable movement | Hold the right side grip. Release to hold the current targets and reposition your controller. |
| Open / close fingers | Left / right index trigger while holding the right grip. Squeeze further to move faster. Release both to maintain the gap target. |
| Reach forward, palm down | Hold right grip, then hold **A** until the display says **At ready**. |
| Fold the arm | Hold right grip, then hold **B** until **At fold**. Let go of objects first. |
| Hand mode | Move and rotate your right controller relative to where you first squeezed the grip. Also hold left grip for quarter-speed adjustments. |
| Joints mode | Left stick sideways turns the shoulder and vertical bends the elbow. Right stick controls wrist yaw and pitch. |
| Joints mode with left grip | Left stick sideways rolls the wrist and vertical raises or lowers the lift. |

Release the grip and triggers before switching modes. Tracking loss, stale video or a settings change requires a fresh grip. Hand mode maps the direction you face when engaging to the robot's forward axis. For longer reaches, release the grip, reposition, then squeeze again. Use Joints for fine alignment near a joint limit. Driving and autonomous patrol wait until the arm is folded. Presets are direct joint movements and can encounter obstacles.

### First pickup in Grasp Lab

1. Press **A** twice to view the robot from outside. Click **L3** once for Hand mode.
2. Hold the right side grip, then hold **A** to reach Ready. Release **A**. Open the fingers with the left trigger.
3. While holding the right grip, slowly lower your hand about 10 cm. The lift should read about 1160 mm.
4. Squeeze the right trigger until both fingers touch the block. The gap should be around 50 mm. Release the trigger and raise your hand slowly.
5. Lower the block onto the table and open with the left trigger. Hold right grip and **B** to fold. Restart **G** to reset the exercise.

## Watch a desktop simulation

1. Open **Robot Navigator Live.bat** in this folder. This starts the desktop app with a local read-only state endpoint on port 8766. Load a room and keep live playback enabled.
2. Open **Quest 3.bat**, choose **W** and select a quality profile. W goes straight to LAN mode. The Quest renderer uses additional GPU capacity. Choose **F** if the desktop app is busy.
3. Open Robot Navigator on Quest. If prompted, enter the six-character code on the PC. Start or continue a job in the desktop app. Press **A** four times from the eyes to walk around in God mode. Press **X** to see telemetry and a thumbnail when the PC camera is streaming.

**W** follows the desktop's robot, arm joints and movable objects. A separate renderer uses the desktop playback state and your tracked pose for both eyes. The viewer never drives, pauses or starts a patrol in that session. When the desktop goes offline, the last scene remains visible with an offline label.

The standard desktop launcher on port 8765 also works in a limited **Base only** mode if the enhanced app is absent. That server only publishes position, heading and video. The stereo replica keeps the initial arm and object positions and omits unavailable telemetry. Use **Robot Navigator Live.bat** for manipulation tasks. If both apps are open, W prefers port 8766.

## Connect over Wi-Fi

1. Put the PC and Quest on the same trusted local network. The PC can use Ethernet. Avoid guest networks with client isolation.
2. Double-click **Quest 3.bat**. Choose **C** for the CPU-only test card and practice room or **S** for the simulated kitchen. Choose **L** for LAN, then a streaming profile below. The simulator option starts another GPU renderer.
3. Open **Robot Navigator** in the Quest app library under **Unknown Sources**. It broadcasts a discovery query. On first pairing, type the six characters displayed in the headset into the PC console and press Enter. No IP address or browser is required.
4. Press **A** to cycle views. From Stereo eyes, four presses enter God mode. Press **B** for head depth and **X** for telemetry. See the control tables below.

Use the 1.3 APK and updated host together. Version 1.1 pairings carry over. The headset remembers one PC across launches and IP changes. Start only the intended host during pairing. After that, just start the LAN host and open the app.

- To forget the PC, hold **X + Y** together on the left controller for two seconds with the app active. Do this if the PC identity changes or to switch computers.
- To forget the headset, stop the host with **Ctrl+C**, run **Forget Quest.bat**, then start the host again. Do this before pairing a different headset or after clearing Quest app data.

## Streaming profiles

| Key | Image size per eye | JPEG quality | Kitchen rendering |
| --- | --- | --- | --- |
| **B** Balanced (default) | 1152 × 1152 | 92 | Shadows |
| **F** Faster | 896 × 896 | 90 | Shadows and reflections disabled |
| **H** High detail | 1536 × 1536 | 95 | Shadows and reflections |

Press **X** for performance and telemetry. FPS counts streamed frames accepted by the OpenXR loop. Host measures the time to process a request and prepare JPEGs on the PC. Ready measures from the Quest request through network transfer and JPEG decoding, before display. The headset refresh rate and motion-to-photon latency are separate measurements. If Host is high or Ready lags far behind it, try **F**. Try **H** when there is bandwidth and rendering time to spare. Restart the launcher to change profiles.

**If discovery stalls**, check the Windows private network firewall for inbound UDP and TCP port 8774 for Windows Python and verify that the router allows broadcast between devices. The launcher does not change firewall settings. Keep the headset awake during pairing. If the PC is busy, close any other active console for the same simulator and retry.

## How the LAN connection works

The Windows relay answers UDP discovery on port 8774. The app checks each discovery nonce, filters for the saved certificate fingerprint and verifies the TLS certificate before sending a headset token. For a new pairing, the PC operator enters the headset code. Both ends verify the exchange before saving the pairing. The PC keeps its TLS key, certificate and paired token digest under `%LOCALAPPDATA%\RobotNavigator\Quest`. Keep that directory private. Video and control requests use a persistent TLS socket on TCP 8774. Only the simulator's frame endpoint is forwarded. Use a trusted LAN since initial discovery is unauthenticated.

The Windows launcher uses Windows Python 3.10+, the existing project WSL environment and OpenSSL from Git for Windows or WSL. From the repository root, `python -B -m quest.lan --check` starts practice mode. Omit `--check` to load FloorPlan10.

## Optional browser preview

1. Use the project's existing WSL environment. For a headset, enable developer mode and USB debugging, connect the Quest 3 with a data cable and authorize the computer in the headset. Use only one USB debugging device. The launcher looks for Android SDK Platform Tools under `%LOCALAPPDATA%\Android\Sdk\platform-tools` or on PATH.
2. Double-click **Quest 3.bat** here. Choose **C** for a CPU-only stereo test, or **S** for a fresh FloorPlan10 simulation. The latter loads another renderer and shares GPU capacity with any simulations already running.
3. Choose **U** to forward port 8773 over USB or **D** for a desktop preview. Wait for “Quest console ready”. Open [localhost:8773](http://localhost:8773/) in the chosen browser. In Quest Browser, select **Enter VR** and allow the immersive session. Use both Touch controllers.
4. On the test card, close one eye at a time to check the left and right labels. The orange panel should appear closest. Enable depth and look for progressively cooler colors across the three panels. The card stays still while the controls change test readings. Stop with Ctrl+C and relaunch with **S** when ready for a room.

Only one browser can pilot at once. Close the desktop preview before opening the headset page, then allow two seconds to reconnect. The app binds only to loopback. The USB option runs `adb -d reverse tcp:8773 tcp:8773` on the Windows host. Disconnect the cable when done or run `adb -d reverse --remove tcp:8773`. See [Android's local server guide](https://developer.android.com/develop/ui/views/layout/webapps/access-local-server) for port forwarding.

## God mode display settings

Click the **right thumbstick** to open or close Settings. Flick it left or right for HUD distance (1.2–4.0 m), or down and up for HUD size (70–130%). Return the stick to center between adjustments. Press **A** in Settings to restore 2.4 m and 100%. Changes save on the headset and apply to God mode in practice, patrol and live viewing.

The native app requests a square field of view derived from both eyes with a small rotation margin. It submits the two rendered images as an OpenXR projection layer with the capture orientation. The HUD and settings menu are separate layers.

## God mode

Select **God mode** in the camera panel or press **A** until you reach it. With **W**, you observe the running desktop job. With launcher option **S**, the robot starts an inspection patrol in your separate MuJoCo kitchen. With **C**, you can try the same controls in a simple CPU-rendered practice room.

| Action | Quest 3 | Desktop |
| --- | --- | --- |
| Walk and strafe | Move physically or use the left stick | W A S D |
| Look around | Turn your head, lean or crouch | Arrow keys |
| Snap turn 30° | Flick the right stick left or right | — |
| Pause or resume the robot | Squeeze the left grip | Space or Pause patrol |
| Return to a viewpoint facing the robot | Y | R or Find robot |
| Return to manual control | A | Select another camera |

You can move while the robot is paused. Depth and telemetry still describe the robot. The observer stays on walkable floor. In VR the server renders a wide stereo pair using your tracked pose and eye spacing. The headset adjusts the last frame as you turn. Translational movement waits for the next frame, so rapid turns or a slow stream can expose dark edges.

The separate **S** patrol uses the simulator's floor grid to plan routes, faces visible kitchen objects and takes a head-camera image at inspection stops. It runs only while the console requests God mode frames. It does not join another running simulation or start a GPT or picking task. Leaving God mode ends the patrol and keeps the robot at its current location in MuJoCo. The practice room is independent of the calibration card.

## Manual controls

| Action | Quest Touch | Desktop |
| --- | --- | --- |
| Enable motion | Hold right index trigger | Hold Space |
| Forward / reverse | Left stick up / down | W / S |
| Turn | Left stick left / right | A / D |
| Tilt head camera | Right stick up / down | ↑ / ↓ |
| Cycle eyes, gripper, outside, overhead, God mode | A | Camera buttons |
| Toggle head depth | B | Head depth map switch |
| Toggle telemetry | X | Telemetry switch |
| Recenter the screen | Y | — |

Release the trigger to stop. Release and squeeze again after a tracking or connection interruption. The camera screen stays in the room as you look around. Head motion itself does not steer the robot. The head pair supplies separate left and right images with a 12 cm baseline. The desktop preview shows the left image. The simulator renders separate left and right perspectives for gripper, outside and overhead using virtual cameras spaced 18 mm apart for the gripper and 64 mm for the other two. The gripper camera looks along the fingers. For arm control, use the native app and switch modes with L3.

Depth always comes from the **head stereo pair**, even while looking through another camera. It uses the project's stereo matcher at 256 × 256. Warm colors are near, blue is far, and black indicates missing estimates. After the first measurement, depth updates run in the background at up to 8 Hz. Other camera angles need two additional small head captures. An unchanged robot pose can reuse the previous depth estimate. Telemetry shows X/Z position in metres, clockwise yaw, downward tilt, arm lift and finger gap. Positions are simulator readings.

## Local browser server from WSL

Run from the repository root with the WSL Python environment from `setup_local.sh`. The test card only needs NumPy, OpenCV and the project's Python modules.

```bash
source ~/.venvs/ai_lm_navigator/bin/activate
python -B -m quest.check
# Or start a downloaded room at a lower per-eye resolution
python -B -m quest.server --scene FloorPlan10 --size 512 --port 8773
```

For the optional browser version, keep the localhost URL with USB forwarding. If changing ports, match the port in the forwarding command and URL. If Enter VR stays disabled, check the connection, the browser's immersive VR support and site permissions.

## Stream and hardware boundary

The LAN relay and browser request synchronized JPEGs via `POST /frame`. Each reply contains a four-byte big-endian JSON length, UTF-8 metadata and the JPEGs in the order described by `sizes` (main, right if stereo, depth if enabled). The native client overlaps transfer, stereo decoding and OpenXR uploads. In God mode it can request the next pose after receiving the current frame header. Slow decoders skip older queued frames. Manual drive commands require a fresh stream. A command can move the simulator by at most 100 ms, needs a single-use ticket from the previous frame and expires 350 ms after the server prepared that frame. No background velocity persists.

A future hardware adapter would implement `Source` in `server.py`. The current adapter assumes immutable RGB arrays and bounded motion increments. Real deployment still needs camera calibration and synchronization, a robot-specific control interface, independent motor stop and timeout handling, and measured latency. The current protocol and motion limits are for simulation only.

## Rebuild and test

The APK is a sideloadable development build. From the repository root on Windows, run `powershell -File quest/native/build.ps1` with JDK 17, Android platform 34, Build Tools 35.0.0 and NDK 28.2.13676358. The script fetches a checksum-pinned Khronos OpenXR loader from Maven Central and packages its license. Keep the local signing key in `native/build/navigator.keystore` for in-place updates. It uses a development password and is unsuitable for distribution.

Run `python -B -m unittest -v quest.test_lan` on Windows with ports 8773 and 8774 free. This compiles the same Java link class used on Quest and tests UDP, TLS, initial pairing, reconnection across host restarts, forgetting the PC, pipelined stereo all five views and gripper commands over loopback against CPU sources in WSL.

Additional checks from the project root in the simulator environment and Node 24 follow.

```bash
python -B -m unittest -v quest.test_quest quest.test_watch quest.test_arm
python -B -m unittest -v quest.test_render   # tiny Filament scene on llvmpipe, requires X11
node --test quest/test_controls.mjs   # Node 24
```

These use synthetic frames and controller inputs. For headset validation use the test card above. The [Touch Plus input profile](https://github.com/immersive-web/webxr-input-profiles/blob/main/packages/registry/profiles/meta/meta-quest-touch-plus-v2.json) documents button and stick indices.
