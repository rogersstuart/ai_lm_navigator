# The Quest 3 in Robot Navigator

Put on the headset and you stand in the kitchen that is open in the app, next to the robot. It is the same robot and the
same room: what you do shows on the PC (its live view shows what you see), and what the PC starts you see happen around you.

## Once: install the headset app

Switch on developer mode and USB debugging on the Quest, connect it with a data cable, allow the computer inside the
headset, and double-click **Install Quest 3.bat**. Then unplug it. (Windows also needs Python, from python.org.)

## Every time

1. Double-click **Robot Navigator.bat**, choose a map and press **Quest 3**, **Switch on**.
2. Open **Robot Navigator** in the headset, under Unknown Sources. Both must be on the same Wi-Fi.
3. The first time, the headset shows six characters. Type them into the app. After that they know each other.

## In the room

You see your controllers and where your fingers are on them: mint where one rests, orange where it presses. **Look at a
controller and each button says what it does right now.**

| Do | With |
| --- | --- |
| **Pick that up** | point with the right controller, pull the right trigger. Again: it puts it back |
| **Open or shut** a door, drawer, the fridge | point at it, pull the right trigger. Also while the robot works |
| **Move** a chair or anything loose | point at it, hold the right grip, swing it where it should go, let go |
| **Stop** the robot | squeeze the left grip |
| Walk | really walk, or the left stick |
| Turn | the right stick, left or right |
| Back to where you see the robot | Y |
| See through the robot's cameras | A (again for the next one) |
| **X-ray: what the robot believes** / its numbers | B / X |
| Size and distance of the text; how the controllers sit in your hands (then B) | click the right stick |

Green ring: it can pick that up. Blue: you can move it, or open it. Pink ring: the robot is after that. Dots on the floor:
where it could stand to do it (solid: it has seen that floor; a thin ring: a guess).

**X-ray (B)**: the room goes dark and over it, see-through to all of it, stands what the robot believes, in its own
coordinates (`gui/belief.py`): every depth picture of the job merged into one solid surface (red near the robot, blue
far, scan lines every 8 cm), its floor as the planner sees it (cyan: its body fits; amber: too close; red blocks:
something stands there; unsure is left out), the path it means to drive (pink) and a white ring where it thinks it is.
Where that and the room disagree, the robot is wrong: a squashed depth estimate, chair legs missing from the map, a
position that has drifted. The panel on the right shows its own depth picture. Before its first job in a room there is
nothing to show.

## Taking over

**Click the left stick** to steer the robot yourself, at any time and from any view; click again to hand it back. If it was
doing a job, it goes on with it from where you leave it (if you picked the thing up yourself, the job is done).

| Do | With |
| --- | --- |
| Drive | left stick (slower with the arm out) |
| **The robot's hand follows yours** | hold the right grip and move your hand. Left grip as well: slowly |
| Close / open the fingers | right / left trigger |
| Reach out / fold the arm | with the right grip held, A / B |
| Walk (in the room) or tilt its head (through its cameras) | right stick |

Standing next to it, its hand moves the way yours does in the room. It stops at furniture, and the arm gives way when it
touches something. On the PC: **Take over** in the app, then the keys shown there.

## If it does not connect

- The PC must let Windows Python receive on port 8774 (UDP and TCP) in private networks, and the router must let
  devices see each other (guest networks often don't).
- To forget the PC: hold X and Y for two seconds in the headset. To forget the headset: **Forget headset** in the app.
- Slow or jerky: choose **Smooth** under Picture (the default). Keep the laptop plugged in: on battery Windows slows the
  graphics chip down. Turning your head stays smooth in any case; the headset sees to that.

## How it works

`headset.py` joins the app's session: it draws the room for both eyes (`render.py`) and sends them as one H.264 picture
(1536 x 1536 per eye; the next one is drawn while the last one is packed), knows where you stand and point
(`observer.py`); steering by hand is `robot/manual.py`, rearranging `MujocoController.rearrange`. `link.py` is the switch in the app. It starts `lan.py` in
Windows' own Python, because nothing from Wi-Fi reaches WSL; that bridge answers the headset's search, checks the pairing
over an encrypted connection and passes on only the headset's own requests. `native/` is the headset app: `hands.h` draws
the controllers and fingers, on the headset itself so that they follow without delay: the controller and hand models are
from the WebXR Input Profiles (MIT license, `native/assets/`, made by `native/models.py`); the fingers come from the
headset's own hand tracking. `Film.java` unpacks the H.264 pictures in the headset's video chip.

Picking up by pointing uses the robot's own cameras and map; in place of GPT's box it gets the outline of what you
pointed at, from the simulator, as in the app's gripper test. GPT is not asked, so it costs nothing.

Build the headset app: `powershell -File quest/native/build.ps1` (JDK 17, Android platform 34, build tools 35.0.0, NDK
28.2.13676358). Keep `native/build/navigator.keystore`: without it an update can't be installed over the old one.
Tests: `python tests/test_quest.py` plays the headset.
