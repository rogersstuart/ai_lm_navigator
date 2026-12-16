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

You see your controllers and where your fingers are on them: mint where one rests, orange where it presses.

| Do | With |
| --- | --- |
| **Pick that up** | point with the right controller, pull the right trigger. Again: it puts it back |
| **Stop** the robot | squeeze the left grip |
| Walk | really walk, or the left stick |
| Turn | the right stick, left or right |
| Back to where you see the robot | Y |
| See through the robot's cameras | A (again for the next one) |
| What its head cameras measure / its numbers | B / X |
| Size and distance of the text | click the right stick |

Green ring: it can pick that up. Pink ring: it is after that. Dots on the floor: everywhere it could stand to do it.
During a search with GPT you also see the places GPT wants to look at, with the chance it gives each.

## Steering it yourself

Press **A** to look through its eyes, its hand, from outside or from above. While the robot has nothing to do:

| Do | With |
| --- | --- |
| Drive | hold the right trigger, left stick |
| Tilt the head | hold the right trigger, right stick |
| Arm: next way of steering | click the left stick: drive, hand, joints |
| Arm: enable | hold the right grip |
| **Hand**: the robot's hand follows yours | hold the right grip and move. Left grip as well: a quarter of the speed |
| **Joints** | left stick: shoulder and elbow. Right stick: wrist. With the left grip: roll and lift |
| Close / open the fingers | right / left trigger |
| Reach out / fold | with the right grip, hold A / B |

It drives only with the arm folded, and only while the picture is fresh.

## If it does not connect

- The PC must let Windows Python receive on port 8774 (UDP and TCP) in private networks, and the router must let
  devices see each other (guest networks often don't).
- To forget the PC: hold X and Y for two seconds in the headset. To forget the headset: **Forget headset** in the app.
- Slow or jerky: choose **Smooth** under Picture (the default). On the laptop it gives 22-24 pictures a second, nicer
  shadows 13, best quality 6. Turning your head stays smooth in all of them; the headset sees to that.

## How it works

`headset.py` joins the app's session: it draws the room for both eyes (`render.py`), knows where you stand and point
(`observer.py`), and steers the arm by hand (`manipulator.py`). `link.py` is the switch in the app. It starts `lan.py` in
Windows' own Python, because nothing from Wi-Fi reaches WSL; that bridge answers the headset's search, checks the pairing
over an encrypted connection and passes on only the headset's own requests. `native/` is the headset app: `hands.h` draws
the controllers and fingers, on the headset itself so that they follow without delay.

Picking up by pointing uses the robot's own cameras and map; in place of GPT's box it gets the outline of what you
pointed at, from the simulator, as in the app's gripper test. GPT is not asked, so it costs nothing.

Build the headset app: `powershell -File quest/native/build.ps1` (JDK 17, Android platform 34, build tools 35.0.0, NDK
28.2.13676358). Keep `native/build/navigator.keystore`: without it an update can't be installed over the old one.
Tests: `python tests/test_quest.py` plays the headset.
