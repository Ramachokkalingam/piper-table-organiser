# Piper arm on Windows

A voice-controlled AgileX Piper arm that tidies a table and hands over tools, using one webcam and local AI
(see [Table organiser](#table-organiser-organiser)), plus small scripts to connect to the arm and check it.

## Set up on a new PC

Needs Windows, Python 3.12 and git. In PowerShell, from this folder:

```powershell
git clone https://github.com/agilexrobotics/pyAgxArm.git
git clone https://github.com/agilexrobotics/python-can-agx-cando.git
git -C pyAgxArm checkout d90e234                # the versions this project was built with
git -C python-can-agx-cando checkout fbd76e5

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\pyAgxArm .\python-can-agx-cando
.\.venv\Scripts\python.exe -m pip install -r organiser\requirements.txt
```

- `pyAgxArm` is the AgileX arm SDK. `python-can-agx-cando` is their Windows CAN driver plugin (bundles `cando.dll`).
- The AgileX repos are not part of this repository; `.gitignore` leaves them out.
- Optional, for reference only: `piper_sdk`, `piper_ros`, `agx_arm_ros`, `agx_arm_urdf`, `agx_arm_sim`, all from
  [github.com/agilexrobotics](https://github.com/agilexrobotics). `piper_sdk` and the ROS repos are Linux-only
  (socketcan / ROS). If you need ROS, see `pyAgxArm/docs/wsl2_usb_can_guide.md` (WSL2 + usbipd).
- Calibration is not shared between PCs: every setup makes its own (see Day 1 below) before the arm moves.
- Start with the simulator, which needs no arm: `.\.venv\Scripts\python.exe -m organiser.app --sim --no-voice`

## Hardware checklist

1. Arm powered from its 24V supply.
2. USB-CAN module plugged into the arm's CAN cable and into the PC.
3. Device Manager shows **candleLight USB to CAN adapter** under *Universal Serial Bus devices*.

## Run

From this folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe check_arm.py    # read-only: prints status, joints, pose (no motion)
.\.venv\Scripts\python.exe first_move.py   # enables the arm and makes slow small moves
```

## Write your own program

```python
from piper_connect import connect_piper, joint_problems, wait_until_reached

robot, fw = connect_piper()          # finds the adapter, matches firmware automatically
problems = joint_problems(robot)     # out-of-range readings, joint/driver errors
if problems:
    raise SystemExit(problems)
while not robot.enable():
    pass
robot.set_speed_percent(20)
target = [0.0, 0.4, -0.4, 0.0, -0.3, 0.0]          # joint angles in radians
robot.move_j(target)
reached, joints = wait_until_reached(robot, target)  # checks measured angles, not just a status flag
robot.disconnect()
```

Full API: `pyAgxArm/docs/piper/piper_api.md`. More examples: `pyAgxArm/pyAgxArm/demos/piper/test1.py`.

Gripper: `gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)` then `gripper.move_gripper_m(0.05)`.

## Safety

- `robot.disable()` and `robot.reset()` cut motor power: a raised arm **drops**. Only use them at the rest pose (all joints 0).
- `robot.electronic_emergency_stop()` lowers the arm slowly with damping; use it to stop in an emergency.
- Start every motion program from the rest pose, and check `joint_problems(robot)` first. A joint reading outside its range (e.g. J2 below 0 deg) means the arm's idea of where it is is wrong, and any move will go somewhere unexpected.
- `robot.get_arm_status().msg.motion_status == 0` does **not** prove a move happened (it is also 0 when a command was ignored). Compare measured joint angles to the target instead (`wait_until_reached`).

## Table organiser (`organiser/`)

The arm keeps the 1 m x 1 m table tidy and hands over tools on request ("Piper, give me the pliers").
The webcam looks down at the table, the GPU machine on the LAN recognises items (YOLOE) and speech
(Whisper), and this PC plans and drives the arm. Web page: `http://<this-pc>:8000`.

What the arm can reach (offline check: `python -m organiser.tools.reach_map`):
- picks from about 0.13 to 0.45 m from its base;
- NOT straight behind it (J1 turns only +-150 deg) and NOT the corners;
- with the gripper vertical it only reaches ~8 cm above the table, so it tilts when lifting.

Try it with no hardware at all:

```powershell
.\.venv\Scripts\python.exe -m organiser.app --sim --no-voice     # then open http://localhost:8000
.\.venv\Scripts\python.exe -m pytest tests -q                     # ~50 tests, a few minutes
```

### What it can do (one ordinary webcam, no extra hardware)

Say "Piper, ..." or type on the web page:

| Say | What happens |
|---|---|
| give me the pliers | brings it to the handover pad |
| give me the pliers and the cutter | both, one after the other; waits for you to take the first off the pad |
| put the pliers back / I'm done with it | home spot, or its tray when the home is taken |
| clean up the table | puts everything loose away |
| where is the screwdriver? / what's on the table? | answers, including things it does not recognise |
| this is where the pliers live | the spot where the pliers lie now becomes their home |
| this is a hex key | teaches a NEW tool: lay it alone on the table first (needs the empty-table picture) |
| the table is empty | takes the empty-table picture (clear the table first, arm at rest) |
| never mind / cancel | forgets the queued requests; the current one finishes |
| stop | emergency stop at any time, no wake word needed (also Esc on the web page) |

When it only half-heard a name it asks "Did you mean the pliers?"; answer yes or no (no wake word needed).

Software-only improvements for a single mono webcam:
- **Unknown objects.** With a picture of the empty table it sees things the AI detector does not know (a phone, a mug)
  and never puts a tool down on top of them. They show grey on the camera view and the map.
- **Motion watch.** Fast frame differencing on this PC, about 10 times a second, no network. The arm only starts a move
  once its zone has been still for 0.8 s, so a hand the detector missed still makes it wait.
- **Lens correction.** `tools.lens_calibrate` with a printed chessboard removes the webcam's barrel distortion
  (1-3 cm error near the table edges otherwise).
- **Size check.** Detections far smaller or larger than the item's `size_m` are ignored ("pen called screwdriver").
- **Picture health.** Too dark, glare, blurry or frozen camera is shown on the page; the arm will not start on a
  dark or frozen picture.
- **Leaner network use.** Frames are shrunk to 1280 px before going to the GPU server.
- **Web page.** Top-down table map, Yes/No for questions, teach and "set home here" buttons, cancel queue,
  today's statistics, Esc = STOP.
- **History.** Every request, reply and fault goes to `logs/events-<date>.jsonl`; faults also save a camera picture in
  `logs/snapshots/`.
- **Taught things live in `organiser/config/learned.yaml`.** Your hand-written yaml files stay untouched; delete that file
  to forget everything taught. Edits to any yaml file are picked up while running. The simulator uses
  `learned_sim.yaml`, so playing with it never changes the real setup.
- Things left on the handover pad for 10 minutes are put back by the idle tidy (`return_pad_after_minutes`).

Tools (none of them move the arm):

```powershell
.\.venv\Scripts\python.exe -m organiser.tools.doctor             # checks camera, calibration, GPU server, microphone
.\.venv\Scripts\python.exe -m organiser.tools.camera_probe       # which camera index is the webcam, picture quality
.\.venv\Scripts\python.exe -m organiser.tools.lens_calibrate --sheet   # then print config/chessboard_A4.png
.\.venv\Scripts\python.exe -m organiser.tools.lens_calibrate     # hold the chessboard under the camera
```

**Day 1 (no arm motion)**
1. `check_arm.py`: arm folded at rest, every joint ~0 deg, no WARNING lines.
2. GPU machine: copy `gpu_server/` there and follow its README. Put its address in `organiser/config/settings.yaml` → `gpu_server`.
   No GPU machine today? The same server runs on this PC with `DEVICE=cpu` and the small models (slower but works).
3. `python -m organiser.tools.camera_probe`: check the Lapcare webcam is found and its picture is "ok".
   `settings.yaml` has `camera.index: auto` (picks the USB webcam over the laptop camera) and `eye: full` (ordinary webcam).
4. Optional, better accuracy at the table edges: `python -m organiser.tools.lens_calibrate --sheet`, print it,
   then `python -m organiser.tools.lens_calibrate` with the webcam in its final place.
5. `python -m organiser.tools.make_markers`, print `organiser/config/markers_A4.png` at 100 %, tape the 4 markers flat
   at the positions in `organiser/config/layout.yaml` → `markers` (measured from the base centre; +x = towards the people side).
   Tape the handover pad, homes and trays from the same file.
6. Webcam ~1.2-1.4 m above the table centre, looking straight down. `python -m organiser.tools.calibrate --measured`.
   (Redo this whenever the camera moves or after lens_calibrate.)
7. `python -m organiser.tools.doctor`: everything OK or understood.
8. `python -m organiser.app` with `arm.backend: fake`: check the live view names your real tools.
   Tune `prompt`/`aliases`/`size_m` in `items.yaml` until they are recognised. Clear the table and press
   "Learn empty table". Try voice: "Piper, where is the pliers?"

**Day 2 (arm; you run every motion script yourself, at the arm, hand near the power switch)**
1. `python -m organiser.tools.gripper_test` (arm stays at rest; only the gripper moves).
2. `python -m organiser.tools.calibrate --touch` (teach mode; the script only reads the arm).
3. `python -m organiser.tools.hover_test` (never grips, never below 5 cm). Check the tip is over each marker and the
   fingers close along the front-back line; otherwise set `finger_yaw_offset_deg: 90`.
4. `settings.yaml`: `arm.backend: real`, keep `dry_run: true`, run the app: fetch requests only hover. Then `dry_run: false`.

Safety built in: preflight before enabling (sane readings, NORMAL, folded at rest); every move checked against
measured angles/pose; STOP (button, Esc key, "stop" spoken, Ctrl+C) = electronic emergency stop while moving; the arm
waits while a hand is in its zone or anything in the zone is still moving; refuses to move if the camera was bumped
(markers shifted), the picture is dark or frozen, or the detector is offline; never grabs the soldering iron;
disable/reset only at a verified rest pose. `perception.motion_stop_during_moves: true` additionally makes movement
near the arm DURING a move an emergency stop (off by default: test it in the simulator and with dry_run first).

## Recovering after the arm collapsed

1. Support the arm and switch off its 24V power.
2. Fold it by hand into the rest pose (all joints at 0, as shipped).
3. Switch power back on and run `check_arm.py`. Every joint should read close to 0 deg with no `WARNING` lines.
4. If a joint still reads out of range at the rest pose, stop and contact AgileX support (support@agilex.ai).
