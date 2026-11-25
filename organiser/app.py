"""Piper table organiser: camera + detector + arm + voice + web page.

Lab PC, from the project folder:
    .\\.venv\\Scripts\\python.exe -m organiser.app            # real camera + GPU server; arm per settings.yaml
    .\\.venv\\Scripts\\python.exe -m organiser.app --sim      # everything simulated (no camera, GPU or arm)
    .\\.venv\\Scripts\\python.exe -m organiser.app --camera 1 # use camera index 1 instead of settings.yaml
Then open http://localhost:8000 (or http://<lab-pc-ip>:8000 from a phone on the LAN).
"""
import argparse
import asyncio
import collections
import math
import queue
import re
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .arm import REST, ArmFault, ArmStopped, FakeArm, SafeArm
from .background import TableBackground
from .calib import Calibration, average_markers
from .config import load_config
from .geometry import Kinematics, rect_polygon
from .history import History
from .intents import (CANCEL, EMPTY_TABLE, FETCH, HELP, HELP_TEXT, LEARN_HOME, LIST, NEGATED, NO, RETURN,
                      STOP, STOP_PATTERN, TEACH, THANKS, TIDY, UNKNOWN, WHERE, YES, build_vocab, normalise, parse,
                      strip_wake_word)
from .layout import HOME, LOOSE, NO_PICK, OUT_OF_REACH, PAD, TRAY, Layout
from .motion import MotionWatch
from .perception import DetectorClient, Perception, WorldModel
from .planner import Planner, TaskCancelled, TaskError
from .voice import Listener, Speaker

STATIC = Path(__file__).resolve().parent / "static"
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
STATE_COLOURS = {HOME: (60, 180, 60), TRAY: (60, 180, 60), PAD: (220, 200, 40), LOOSE: (0, 140, 255),
                 OUT_OF_REACH: (200, 60, 200), NO_PICK: (150, 150, 150)}
UNKNOWN_COLOUR = (190, 190, 190)
PENDING_SECONDS = 20.0
SIM_LEARNED = "learned_sim.yaml"
MAX_FRAME_AGE_S = 1.5      # older camera frame = frozen camera: never move on it


class Organiser:
    def __init__(self, cfg, sim=False, voice=True, camera_index=None, log_dir=None):
        if sim and cfg.learned_name != SIM_LEARNED:
            cfg = load_config(cfg.config_dir, SIM_LEARNED)      # teaching the simulator never changes the real setup
        self.cfg = cfg
        self.sim_mode = sim
        self.layout = Layout(cfg)
        self.events = collections.deque(maxlen=80)
        self.history = History(log_dir or LOG_DIR)
        self.vocab = build_vocab(cfg)
        a = cfg.section("arm")
        p = cfg.section("perception")
        b = cfg.section("behaviour")
        self.sim = None

        if sim:
            from .sim import SimCamera, SimDetector, SimWorld, sim_calibration
            self.calib = sim_calibration(self.layout, cfg.section("camera").get("height_above_table_m", 1.3))
            self.sim = SimWorld(cfg, self.layout, self.calib)
            self.camera = SimCamera(self.sim)
            self.detector = SimDetector(self.sim)
        else:
            from .camera import camera_from_config
            self.camera = camera_from_config(cfg, index=camera_index, log=self.log)
            self.detector = DetectorClient(cfg.settings["gpu_server"], send_width=p.get("send_width", 1280))
            if self.detector.check():
                self.log(f"detector: {self.detector.models.get('detect_model')} on {cfg.settings['gpu_server']}")
            else:
                self.log(f"detector: OFFLINE ({self.detector.last_error}); I will keep trying")
            self.calib = self._load_calibration()
            a["table_z"] = self.calib.table_z

        self.kin = Kinematics(float(a.get("tcp_offset_m", 0.1425)))
        if a.get("backend", "fake") == "real" and not sim:
            self.arm = SafeArm(cfg, self.kin)
        else:
            self.arm = FakeArm(cfg, self.kin, sim=self.sim)
            self.arm.dry_run = False if sim else self.arm.dry_run
        if self.sim is not None:
            self.sim.arm_state = self._gripper_state

        self.background = TableBackground(
            self.calib, self.layout, cfg.config_dir / ("background_sim.jpg" if sim else "background.jpg"),
            diff_threshold=p.get("background_diff_threshold", 30), min_area_m2=p.get("unknown_min_area_m2", 0.0008))
        if sim and not self.background.ready:
            self.background.learn([self.camera.empty_frame()])     # the simulator knows what empty looks like
        if self.background.ready:
            self.log("empty-table picture loaded; unknown objects will be shown")
        self.world = WorldModel(int(p.get("confirm_frames", 2)), int(p.get("forget_frames", 4)))
        self.perception = Perception(cfg, self.camera, self.detector, self.calib, self.world, self.background)
        self.perception.arm_outline = self._arm_outline_px
        self.motion = MotionWatch(
            self.camera, self.calib, float(p.get("hand_zone_radius_m", 0.55)),
            min_fraction=float(p.get("motion_min_fraction", 0.004)), threshold=int(p.get("motion_threshold", 25)),
            settle_s=float(p.get("motion_settle_s", 0.8)),
            arm_xy=self._arm_xy_or_none, arm_moving=lambda: self.arm.moving,
            on_intrusion=self._on_motion_intrusion, log=self.log)
        self.motion.enabled = bool(p.get("motion_watch", True))
        self.motion_stop = bool(p.get("motion_stop_during_moves", False))
        self.speaker = Speaker(enabled=bool(cfg.section("voice").get("tts", True)) and voice)
        self.planner = Planner(cfg, self.arm, self.layout, self.perception, self.say, self.log, self.safety_gate)

        v = cfg.section("voice")
        self.wake_words = v.get("wake_words", ["piper"])
        self.stop_words = v.get("stop_words", ["stop"])
        self.listener = None
        self.voice_wanted = voice and bool(v.get("enabled", True)) and not sim

        self.idle_tidy = bool(b.get("idle_tidy", True))
        self.idle_seconds = 60.0 * float(b.get("idle_tidy_minutes", 3))
        self.return_pad_after = 60.0 * float(b.get("return_pad_after_minutes", 0) or 0)
        self.confirm_uncertain = bool(b.get("confirm_uncertain", True))
        self.period = float(p.get("period_s", 0.7))

        self.tasks = queue.Queue()
        self.busy = False
        self.current = ""
        self.halted = False
        self.pending = None            # {"kind", "items", "question", "expires"}: a "did you mean ...?" question
        self.last_activity = time.time()
        self.last_hot_warning = 0.0
        self.last_motion_warning = 0.0
        self.last_fetched = None
        self.detector_error = ""
        self.jpeg = None
        self.running = True

    # ================================================================ setup

    def _load_calibration(self):
        path = self.cfg.config_dir / "calib.yaml"
        if path.exists():
            calib = Calibration.load(path)
            if tuple(calib.image_size) != tuple(self.camera.size):
                self.log(f"WARNING: calib.yaml was made at {calib.image_size[0]}x{calib.image_size[1]} but the camera "
                         f"gives {self.camera.size[0]}x{self.camera.size[1]}. Recalibrate (calibrate.py).")
            lens_now = getattr(self.camera, "lens", None) is not None
            if calib.undistorted is not None and calib.undistorted != lens_now:
                self.log("WARNING: calib.yaml was made " + ("WITH" if calib.undistorted else "WITHOUT")
                         + " lens correction but lens.yaml is now " + ("present" if lens_now else "missing")
                         + ". Positions will be off: run calibrate.py again.")
            self.log(f"calibration: {calib.source} ({path.name})")
            return calib
        markers = average_markers(self.camera, frames=10)
        try:
            calib = Calibration.fit(markers, self.layout.markers, self.camera.size,
                                    self.cfg.section("camera").get("height_above_table_m", 1.3),
                                    source="measured with a tape (approximate)")
        except ValueError as exc:
            raise SystemExit(f"Calibration needed: {exc}. Tape the markers (organiser/tools/make_markers.py) "
                             "and run:  .venv\\Scripts\\python.exe -m organiser.tools.calibrate --measured")
        self.log("calibration: approximate (marker positions from layout.yaml). Run the touch calibration before real picks.")
        return calib

    def _gripper_state(self):
        q = self.arm.joints()
        T = self.kin.tcp_T(q)
        return float(T[0, 3]), float(T[1, 3]), self.arm.closing_angle_of(q)

    def start(self):
        self.arm.start()
        self.log(f"arm: {self.arm.status}")
        if self.motion.enabled:
            self.motion.start()
        for target, name in ((self._perception_loop, "perception"), (self._worker, "worker"),
                             (self._render_loop, "render")):
            threading.Thread(target=target, name=name, daemon=True).start()
        if self.voice_wanted:
            self.listener = Listener(self.cfg.settings["gpu_server"], self._on_speech, self.speaker,
                                     self.cfg.section("voice").get("mic_name_contains", ""), self._voice_prompt())
        self.history.event("start", mode="simulation" if self.sim_mode else "live", arm=self.arm.status)
        self.say("Table organiser ready." + (" Simulation mode." if self.sim_mode else ""))

    def _voice_prompt(self):
        return "Piper. " + ", ".join(spec.spoken for spec in self.cfg.items.values()) + "."

    def shutdown(self):
        self.running = False
        self.motion.stop()
        if self.arm.moving:
            self.arm.request_stop()
        self.arm.shutdown()
        if self.listener:
            self.listener.close()
        self.camera.close()

    # ================================================================ talking

    def log(self, text):
        stamp = time.strftime("%H:%M:%S")
        self.events.append(f"{stamp} {text}")
        print(f"[{stamp}] {text}")

    def say(self, text):
        self.log(f"says: {text}")
        self.history.event("say", text=text)
        self.speaker.say(text)

    # ================================================================ commands

    def _on_speech(self, text):
        self.log(f"heard: {text!r}")
        self.history.event("heard", text=text)
        self.handle_text(text, wake_required=True)

    def handle_text(self, text, wake_required=False):
        """Spoken or typed request. Stop words always work; other commands need the wake word when spoken."""
        clean = normalise(text)
        words = clean.split()
        if any(word in words for word in self.stop_words) or re.search(STOP_PATTERN, clean):
            self.stop("voice" if wake_required else "text")
            return
        if self.pending and time.time() > self.pending["expires"]:
            self.pending = None                     # expired BEFORE deciding whether a wake word is needed
        addressed, rest = strip_wake_word(text, self.wake_words)
        intent = parse(rest, self.vocab)
        if wake_required and not addressed:
            # without the wake word only a BARE yes/no to an open question counts; it never names new items
            if not (self.pending and intent.kind in (YES, NO) and not intent.items):
                return
        self.last_activity = time.time()
        kind = intent.kind
        items = list(intent.items)
        if not items and intent.refers_to_it and self.last_fetched and kind in (FETCH, RETURN, WHERE, LEARN_HOME):
            items = [self.last_fetched]

        # ---- answers to "did you mean ...?" (only meaningful while a question is open)
        if kind in (YES, NO):
            pending, self.pending = self.pending, None
            if pending is None:
                self.say("Okay." if not items else "Sorry, what should I do with it?")
                return
            if kind == YES:
                if items and set(items) - set(pending["items"]):
                    self.say("Sorry, I'm not sure what you mean. Please ask again.")
                else:
                    self._dispatch(pending["kind"], pending["items"], intent)
                return
            others = [i for i in items if i not in pending["items"]]
            if others:                               # "no, the wire cutter": same request, other item
                self._dispatch(pending["kind"], others, intent)
            else:
                self.say("Okay, never mind.")
            return
        if kind == NEGATED:
            self.pending = None
            self.say("Okay, I won't.")
            return
        if not items and intent.candidate and kind in (FETCH, RETURN, WHERE, LEARN_HOME, UNKNOWN) \
                and (self.confirm_uncertain or kind == UNKNOWN):
            ask_kind = FETCH if kind == UNKNOWN else kind
            spoken = self.cfg.items[intent.candidate].spoken
            question = (f"Do you want me to bring the {spoken}?" if kind == UNKNOWN
                        else f"Did you mean the {spoken}?")
            self.pending = {"kind": ask_kind, "items": [intent.candidate], "expires": time.time() + PENDING_SECONDS,
                            "question": question}
            self.say(question)
            return
        self.pending = None
        self._dispatch(kind, items, intent)

    def _dispatch(self, kind, items, intent):
        if kind == HELP:
            self.say(HELP_TEXT)
        elif kind == THANKS:
            self.say("You're welcome.")
        elif kind == CANCEL:
            self.cancel("voice")
        elif kind == LIST:
            self.say(self.planner.inventory())
        elif kind == WHERE:
            if not items:
                self.say("Which item?")
            else:
                self.say(" ".join(self.planner.where(item) for item in items))
        elif kind in (FETCH, RETURN):
            if not items:
                self.say("Which item?")
                return
            unknown = [i for i in items if i not in self.cfg.items]
            if unknown:
                self.say("I don't know that item.")
                return
            plan = [(k, i) for k, its in (intent.clauses or [(kind, items)]) for i in its if i in items] \
                if intent is not None and intent.clauses else [(kind, i) for i in items]
            if len(plan) > 1:
                verb = {FETCH: "bring", RETURN: "put back"}
                self.say("Okay: " + ", then ".join(f"{verb[k]} the {self.cfg.items[i].spoken}" for k, i in plan) + ".")
            for k, item in plan:
                self.command(k, item, quiet=len(plan) > 1)
        elif kind == TIDY:
            self.command(TIDY)
        elif kind == LEARN_HOME:
            if not items:
                self.say("Which item lives here?")
            else:
                self._quick_task(lambda: self.planner.learn_home(items[0]), reload=True, name=f"learn home {items[0]}")
        elif kind == TEACH:
            if not intent.name:
                self.say("What should I call it?")
            else:
                self._quick_task(lambda: self.planner.teach(intent.name), reload=True, name=f"teach {intent.name}")
        elif kind == EMPTY_TABLE:
            self._quick_task(self.learn_background, name="learn empty table")
        elif kind == UNKNOWN:
            self.say("Sorry, I didn't understand. Say Piper, help.")

    def _quick_task(self, fn, reload=False, name="task"):
        """Something done from the camera alone (no arm motion); runs now unless the arm is working."""
        if self.busy:
            self.say("Wait until I finish this, then ask again.")
            return False
        try:
            result = fn()
        except TaskError as exc:
            self.say(str(exc))
            self.history.event("task_end", task=name, result="refused", reason=str(exc))
            return False
        except Exception as exc:
            self.log(f"ERROR in {name}: {exc}\n{traceback.format_exc()}")
            self.say("Something went wrong with that.")
            return False
        if reload:
            self.reload_config()
        if isinstance(result, str):
            self.say(result)
        self.history.event("task_end", task=name, result="ok")
        return True

    def command(self, kind, item=None, idle=False, quiet=False, source="web"):
        if self.halted:
            self.say("I am stopped. Press resume first.")
            return False
        if kind in (FETCH, RETURN) and item not in self.cfg.items:
            self.say("I don't know that item.")
            return False
        if (self.busy or not self.tasks.empty()) and not quiet:
            self.say("Okay, after this.")
        self.tasks.put((kind, item, idle))
        self.history.event("queued", task=kind, item=item, source=source, idle=idle)
        return True

    def cancel(self, source="web"):
        """Forget what is queued (the move in progress finishes normally; STOP is the emergency stop)."""
        dropped = 0
        while not self.tasks.empty():
            try:
                self.tasks.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        self.pending = None
        # a task still waiting with the arm at rest (e.g. for the pad to be cleared) is cancelled too
        waiting = self.busy and self.planner.cancel_waiting()
        self.log(f"cancel ({source}): {dropped} queued task(s) dropped" + (", waiting task cancelled" if waiting else ""))
        if waiting:
            self.say("Okay, cancelled." + (f" Also dropped {dropped} queued." if dropped else ""))
        elif dropped:
            self.say(f"Cancelled {dropped} queued task{'s' if dropped > 1 else ''}."
                     + (" I will finish what I am doing." if self.busy else ""))
        elif self.busy:
            self.say("Nothing is queued. Say stop if you want me to stop now.")
        else:
            self.say("Nothing to cancel.")
        return dropped

    def stop(self, source="web"):
        # the arm first: nothing (a full disk, a logging error) may come between STOP and the arm
        self.halted = True
        self.arm.request_stop()
        self.pending = None
        while not self.tasks.empty():
            try:
                self.tasks.get_nowait()
            except queue.Empty:
                break
        try:
            self.log(f"STOP ({source})")
            self.history.event("stop", source=source, busy=self.busy, current=self.current)
            self.say("Stopping.")
        except Exception as exc:
            print(f"[stop] logging failed after the stop was sent: {exc}")

    def resume(self):
        if self.busy:
            # the stopped task is still unwinding; clearing the stop flag now could let it carry on
            self.say("Still stopping. Try again in a moment.")
            return False
        if self.arm.estopped and isinstance(self.arm, SafeArm):
            self.say("The arm made an emergency stop. Support it, switch it off, fold it to rest, switch it on, "
                     "then restart this program.")
            return False
        if isinstance(self.arm, FakeArm) and self.arm.estopped:
            self.arm.estopped = False
        self.arm.clear_stop()
        self.halted = False
        if not self.arm.at_rest():
            self.tasks.put(("recover", None, False))
        self.say("Resumed.")
        return True

    # ================================================================ learning

    def learn_background(self, frames=15):
        """Remember what the EMPTY table looks like (nothing movable on it, arm at rest)."""
        if not self.arm.at_rest():
            raise TaskError("I must be folded at rest to take the picture of the empty table.")
        grabbed = []
        if hasattr(self.camera, "empty_frame"):          # simulator: it knows what empty looks like
            grabbed = [self.camera.empty_frame() for _ in range(3)]
        else:
            for _ in range(frames):
                frame, _t = self.camera.latest()
                if frame is not None:
                    grabbed.append(frame)
                time.sleep(0.1)
        if not grabbed:
            raise TaskError("I have no camera picture right now.")
        known = [t for t in self.world.confirmed()]
        self.background.learn(grabbed)
        self.perception.unknown.clear()
        self.history.event("background_learned", frames=len(grabbed), items_visible=len(known))
        note = ""
        if known and not hasattr(self.camera, "empty_frame"):
            names = ", ".join(sorted({self.cfg.items[t.kind].spoken for t in known}))
            note = f" Note: the {names} {'were' if len(known) > 1 else 'was'} on the table, so I will treat {'them' if len(known) > 1 else 'it'} as part of it until you redo this."
        return "Learned the empty table." + note

    def reload_config(self):
        """Re-read items, layout and learned.yaml without restarting. settings.yaml (arm, safety, camera)
        is only read at start: a change there is reported as needing a restart, never half-applied."""
        if self.busy or self.planner.holding is not None or not self.tasks.empty():
            self.log("config reload postponed: the arm is working")
            return False
        try:
            cfg = load_config(self.cfg.config_dir, self.cfg.learned_name)
            layout = Layout(cfg)
        except Exception as exc:
            self.log(f"config reload FAILED: {exc}")
            return False
        if cfg.settings != self.cfg.settings:
            self.log("settings.yaml changed: restart the organiser to apply it (items and layout were reloaded)")
            self.say("Settings changed. Restart me to apply them.")
        cfg.settings = self.cfg.settings          # keep running with the settings it started with
        self.cfg = cfg
        self.layout = layout
        self.vocab = build_vocab(cfg)
        self.planner.cfg = cfg
        self.planner.layout = layout
        self.planner._reach_cache.clear()
        self.perception.cfg = cfg
        self.background.layout = layout
        self.background._table_mask = None
        if self.sim is not None:
            self.sim.cfg = cfg
            self.sim.layout = layout
            adopted = self.sim.adopt_learned()
            if adopted:
                self.log(f"sim: the detector now knows {', '.join(adopted)}")
        self.world.forget_kinds(set(cfg.items))
        self.log(f"config reloaded: {len(cfg.items)} items, {len(layout.homes)} home spots"
                 + (f", learned: {', '.join(n for n, s in cfg.items.items() if s.learned)}"
                    if any(s.learned for s in cfg.items.values()) else ""))
        self.history.event("config_reloaded", items=len(cfg.items))
        return True

    # ================================================================ safety

    def _on_motion_intrusion(self, fraction):
        """Movement in the arm's zone while the arm moves, away from the arm itself."""
        now = time.time()
        if self.motion_stop and self.arm.moving and not self.arm.estopped:
            self.log(f"MOTION near the arm during a move ({100 * fraction:.1f}% of the zone): stopping")
            self.stop("motion")
        elif now - self.last_motion_warning > 5.0:
            self.last_motion_warning = now
            self.log(f"motion near the moving arm ({100 * fraction:.1f}% of the zone)")

    def safety_gate(self):
        """Called before every arm motion: wait while a hand or person is in the arm's zone, or while
        anything in the zone is still moving."""
        announced = None
        since = time.time()
        while True:
            self.arm.check_stop()
            try:
                _items, safety = self.perception.step(update_world=False)
            except Exception as exc:
                raise TaskError(f"I can't see the table, so I'm not moving ({type(exc).__name__}).")
            if time.time() - self.perception.last_frame_stamp > MAX_FRAME_AGE_S:
                raise TaskError("The camera picture is not updating, so I'm not moving.")
            status, msg = self.perception.markers_ok
            if status == "moved":
                raise TaskError(f"I'm not moving: {msg}.")
            arm_xy = None if self.arm.at_rest() else self.arm.tcp_xy()
            if self.perception.intrusions(safety, arm_xy):
                reason = "hand"
            elif not self.motion.settled():
                reason = "motion"
            elif not self.motion.settled(since):
                time.sleep(0.05)          # just waiting for one fresh frame after the last move: quietly
                continue
            else:
                return
            self.last_activity = time.time()
            if announced != reason:
                self.say("Waiting for you to move your hand away." if reason == "hand"
                         else "Waiting for the table to be still.")
                announced = reason
            time.sleep(0.5)

    def _ready_for_motion(self):
        """Reason the arm must not start a task now, or None."""
        if self.arm.estopped:
            return "The arm is in emergency stop."
        if self.planner.holding is not None or not self.arm.at_rest():
            return "I'm not folded up at rest. Press resume first so I can put things down and fold up."
        if not self.detector.ok:
            return "I can't see the table: the detector is offline."
        status, msg = self.perception.markers_ok
        if status != "ok":
            return f"I'm not moving: {msg}."
        health = self.camera.health() if hasattr(self.camera, "health") else {"verdict": "ok"}
        if health.get("verdict") in ("no frames", "too dark"):
            return f"I'm not moving: the camera picture is {health['verdict']}."
        return None

    def _arm_xy_or_none(self):
        try:
            return self.arm.tcp_xy()
        except Exception:
            return None

    def _arm_outline_px(self):
        """Rough outline (image pixels) of the arm when it is out over the table, else None."""
        try:
            if self.arm.at_rest():
                return None
            x, y = self.arm.tcp_xy()
        except Exception:
            return None
        r = math.hypot(x, y)
        poly = rect_polygon(0.0, 0.0, 0.3, 0.3, 0.0) if r < 0.05 else \
            rect_polygon(x / 2, y / 2, r + 0.28, 0.22, math.atan2(y, x))
        return self.calib.polygon_to_px(poly, 0.12)

    # ================================================================ loops

    def _worker(self):
        while self.running:
            kind, item, idle = self.tasks.get()
            if self.halted:
                continue
            self.busy = True
            self.current = f"{kind} {item or ''}".strip()
            result, reason = "ok", ""
            try:
                self._history(self.history.task_started, kind, item, "idle" if idle else "request")
                if kind == "recover":
                    self.planner.recover()
                else:
                    why = self._ready_for_motion()
                    if why:
                        raise TaskError(why)
                    if kind == FETCH:
                        self.planner.fetch(item)
                        self.last_fetched = item
                    elif kind == RETURN:
                        self.planner.put_back(item)
                    elif kind == TIDY:
                        self.planner.tidy(include_pad=not idle, pad_older_than_s=self.return_pad_after if idle else None)
            except ArmStopped:
                result, reason = "stopped", "stop requested"
                self.log("task stopped")
            except TaskCancelled:
                result, reason = "cancelled", "cancelled by the person"
                self.say("Okay, I won't.")
            except TaskError as exc:
                result, reason = "refused", str(exc)
                self.say(str(exc))
                if self._arm_left_out():
                    # refused half way (e.g. no free place after picking): never let the next task start from here
                    self.halted = True
                    self.log("task refused with the arm away from rest or holding something: halted")
                    self.say("I stopped half way. Press resume and I will put down what I hold and fold up.")
            except ArmFault as exc:
                result, reason = "fault", str(exc)
                self.halted = True
                self.log(f"ARM FAULT: {exc}")
                self._history(self.history.event, "fault", kind="arm", text=str(exc))
                self._history(self.history.snapshot, self.perception.last_frame, "arm-fault")
                self.say("I stopped because the arm did not do what I expected. Please check it.")
            except Exception as exc:
                result, reason = "error", f"{type(exc).__name__}: {exc}"
                self.halted = True
                self.log(f"ERROR: {exc}\n{traceback.format_exc()}")
                self._history(self.history.event, "fault", kind="software", text=reason)
                self._history(self.history.snapshot, self.perception.last_frame, "error")
                self.say("Something went wrong. I stopped.")
            finally:
                self._history(self.history.task_finished, kind, item, result, reason)
                self.busy = False
                self.current = ""
                self.last_activity = time.time()

    def _arm_left_out(self):
        try:
            return self.planner.holding is not None or not self.arm.at_rest()
        except Exception:
            return True

    def _history(self, fn, *args, **kwargs):
        """History is bookkeeping: a failed write must never stop a task, a STOP or a thread."""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            print(f"[history] {exc}")
            return None

    def _perception_loop(self):
        last_config_check = time.time()
        while self.running:
            if not self.busy:
                try:
                    _items, safety = self.perception.step()
                    self.planner.label_states()
                    if self.perception.intrusions(safety):
                        self.last_activity = time.time()
                    self._check_hot()
                    self._check_idle()
                    self.detector_error = ""
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    if message != self.detector_error:
                        self.log(f"perception: {message}")
                    self.detector_error = message
                if time.time() - last_config_check > 3.0:
                    last_config_check = time.time()
                    if self.cfg.changed():
                        self.log("config files changed on disk")
                        self.reload_config()
            time.sleep(self.period)

    def _check_hot(self):
        for item in self.world.confirmed():
            if self.cfg.items[item.kind].hot and not self.layout.soldering_iron_in_stand(item.x, item.y):
                if time.time() - self.last_hot_warning > 120:
                    self.last_hot_warning = time.time()
                    self.say(f"Careful: the {self.cfg.items[item.kind].spoken} is out of its stand.")

    def _check_idle(self):
        if not self.idle_tidy or self.halted or self.busy or not self.tasks.empty():
            return
        if time.time() - self.last_activity < self.idle_seconds:
            return
        loose = any(t.state == LOOSE for t in self.world.confirmed())
        overdue = self.planner.pad_overdue(self.return_pad_after)
        if loose or overdue:
            self.last_activity = time.time()
            self.log("idle: tidying up" + (" (pad items left too long)" if overdue and not loose else ""))
            self.command(TIDY, idle=True, quiet=True, source="idle")

    def _render_loop(self):
        while self.running:
            frame, _t = self.camera.latest()
            if frame is not None:
                try:
                    view = self.annotate(frame)
                    h, w = view.shape[:2]
                    if w > 1280:
                        view = cv2.resize(view, (1280, int(h * 1280 / w)))
                    ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        self.jpeg = jpg.tobytes()
                except Exception as exc:
                    print(f"[render] {exc}")
            time.sleep(0.25)

    # ================================================================ view

    def annotate(self, frame):
        img = frame.copy()
        c = self.calib
        lay = self.layout

        def line(points_xy, colour, closed=True, thickness=2, height=0.0):
            pts = np.int32(c.polygon_to_px(points_xy, height))
            cv2.polylines(img, [pts], closed, colour, thickness, cv2.LINE_AA)

        def circle_xy(cx, cy, r, n=72):
            return [[cx + r * math.cos(t), cy + r * math.sin(t)] for t in np.linspace(0, 2 * math.pi, n)]

        h = lay.half
        line([[h, h], [h, -h], [-h, -h], [-h, h]], (255, 255, 255), thickness=1)
        line(circle_xy(0, 0, lay.reach_max), (255, 200, 0), thickness=1)
        line(circle_xy(0, 0, lay.reach_min), (255, 200, 0), thickness=1)
        line(circle_xy(lay.pad[0], lay.pad[1], lay.pad_radius), (40, 220, 220), thickness=2)
        for poly in lay.no_go.values():
            line(poly, (60, 60, 230))
        for tray in lay.trays.values():
            line(tray["corners"], (0, 160, 255))
        for hid, (hx, hy, _yaw) in lay.homes.items():
            u, v = c.xy_to_pixel(hx, hy)
            cv2.circle(img, (int(u), int(v)), 6, (0, 220, 255), 2)
            cv2.putText(img, hid, (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        for blob in self.perception.confirmed_unknown():
            pts = np.int32(blob.polygon_px)
            cv2.polylines(img, [pts], True, UNKNOWN_COLOUR, 2, cv2.LINE_AA)
            u, v = np.mean(pts, axis=0)
            cv2.putText(img, "unknown", (int(u) - 30, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(img, "unknown", (int(u) - 30, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, UNKNOWN_COLOUR, 1)
        for item in self.world.confirmed():
            colour = STATE_COLOURS.get(item.state, (255, 255, 255))
            pts = np.int32(item.obs.polygon_px)
            cv2.polylines(img, [pts], True, colour, 3, cv2.LINE_AA)
            u, v = np.mean(pts, axis=0)
            cv2.putText(img, f"{item.uid} [{item.state}]", (int(u) - 40, int(v) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, f"{item.uid} [{item.state}]", (int(u) - 40, int(v) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        for obs in self.perception.last_safety:
            cv2.polylines(img, [np.int32(obs.polygon_px)], True, (0, 0, 255), 3)
        if not self.arm.at_rest():
            x, y = self.arm.tcp_xy()
            u, v = c.xy_to_pixel(x, y)
            cv2.drawMarker(img, (int(u), int(v)), (255, 0, 0), cv2.MARKER_CROSS, 30, 3)
        status = f"{'SIM' if self.sim_mode else 'LIVE'}  arm: {self.arm.status}  {'BUSY: ' + self.current if self.busy else ''}"
        cv2.putText(img, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(img, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if self.motion.enabled and self.motion.frames > 1:
            still = self.motion.settled()
            text = "still" if still else f"MOVING {100 * self.motion.fraction:.1f}%"
            cv2.putText(img, text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 230, 120) if still else (60, 60, 255), 2)
        return img

    def layout_json(self):
        """Table geometry for the map on the web page (arm base frame, metres)."""
        lay = self.layout
        return {
            "half": lay.half,
            "reach": [lay.reach_min, lay.reach_max],
            "pad": {"x": lay.pad[0], "y": lay.pad[1], "r": lay.pad_radius},
            "homes": {hid: {"x": x, "y": y, "yaw_deg": round(math.degrees(yaw), 1)} for hid, (x, y, yaw) in lay.homes.items()},
            "trays": {name: tray["corners"] for name, tray in lay.trays.items()},
            "no_go": lay.no_go,
            "markers": {str(k): list(v) for k, v in lay.markers.items()},
            "zone": self.motion.zone_radius,
        }

    def state(self):
        items = [{
            "uid": t.uid, "kind": t.kind, "spoken": self.cfg.items[t.kind].spoken, "state": t.state,
            "where": self.layout.describe(t.x, t.y), "x": round(t.x, 3), "y": round(t.y, 3),
            "yaw_deg": round(math.degrees(t.obs.axis), 1), "length": round(t.obs.length, 3), "width": round(t.obs.width, 3),
            "since_s": round(time.time() - t.state_since, 0) if t.state_since else 0,
        } for t in self.world.confirmed()]
        unknown = [{
            "x": round(b.x, 3), "y": round(b.y, 3), "length": round(b.length, 3), "width": round(b.width, 3),
            "yaw_deg": round(math.degrees(b.axis), 1), "where": self.layout.describe(b.x, b.y),
        } for b in self.perception.confirmed_unknown()]
        arm_xy = None
        try:
            if not self.arm.at_rest():
                arm_xy = [round(v, 3) for v in self.arm.tcp_xy()]
        except Exception:
            arm_xy = None
        return {
            "mode": "simulation" if self.sim_mode else "live",
            "arm": {
                "backend": "real" if isinstance(self.arm, SafeArm) else "fake",
                "status": self.arm.status, "dry_run": self.arm.dry_run,
                "at_rest": self.arm.at_rest() if not isinstance(self.arm, SafeArm) or self.arm.robot else None,
                "estopped": self.arm.estopped, "moving": self.arm.moving, "tcp": arm_xy,
            },
            "busy": self.busy, "current": self.current, "halted": self.halted,
            "queued": self.tasks.qsize(), "queue": [f"{k} {i or ''}".strip() for k, i, _idle in list(self.tasks.queue)],
            "pending": self.pending["question"] if self.pending else None,
            "detector": {"ok": self.detector.ok, "error": self.detector_error or self.detector.last_error,
                         "ms": self.detector.last_ms, "round_trip_ms": getattr(self.detector, "round_trip_ms", None),
                         "model": (getattr(self.detector, "models", {}) or {}).get("detect_model")},
            "camera": {**(self.camera.health() if hasattr(self.camera, "health") else {}),
                       "index": getattr(self.camera, "index", None), "backend": getattr(self.camera, "backend", None),
                       "size": list(self.camera.size), "lens": getattr(self.camera, "lens", None) is not None},
            "motion": self.motion.state(),
            "background": {"ready": self.background.ready, "status": self.background.status},
            "markers": self.perception.markers_ok[1],
            "calibration": self.calib.source,
            "voice": None if self.listener is None else {"ok": self.listener.ok, "error": self.listener.last_error},
            "items": items,
            "unknown": unknown,
            "known": [{"name": n, "spoken": s.spoken, "pickable": not s.no_pick, "learned": s.learned,
                       "home": s.home} for n, s in self.cfg.items.items()],
            "stats": self.history.stats(),
            "log": list(self.events)[-25:],
            "sim_hand": None if self.sim is None else self.sim.hand is not None,
        }


def create_app(org):
    from fastapi import Body, FastAPI
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

    app = FastAPI(title="Piper table organiser")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/stream.mjpg")
    async def stream():
        async def frames():
            while org.running:
                if org.jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + org.jpeg + b"\r\n"
                await asyncio.sleep(0.25)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/snapshot.jpg")
    def snapshot():
        from fastapi import Response
        return Response(content=org.jpeg or b"", media_type="image/jpeg")

    @app.get("/api/state")
    def state():
        return org.state()

    @app.get("/api/layout")
    def layout():
        return org.layout_json()

    @app.get("/api/events")
    def events(n: int = 100):
        return org.history.recent(n)

    @app.post("/api/command")
    def command(body: dict = Body(...)):
        return {"queued": org.command(body.get("kind"), body.get("item"))}

    @app.post("/api/text")
    def text(body: dict = Body(...)):
        org.log(f"typed: {body.get('text', '')!r}")
        org.history.event("typed", text=body.get("text", ""))
        org.handle_text(body.get("text", ""), wake_required=False)
        return {"ok": True}

    @app.post("/api/stop")
    def stop():
        org.stop("web")
        return {"ok": True}

    @app.post("/api/resume")
    def resume():
        return {"ok": org.resume()}

    @app.post("/api/cancel")
    def cancel():
        return {"dropped": org.cancel("web")}

    @app.post("/api/learn_home")
    def learn_home(body: dict = Body(...)):
        item = body.get("item")
        if item not in org.cfg.items:
            return JSONResponse({"ok": False, "error": "unknown item"}, status_code=400)
        return {"ok": org._quick_task(lambda: org.planner.learn_home(item), reload=True, name=f"learn home {item}")}

    @app.post("/api/teach")
    def teach(body: dict = Body(...)):
        name = (body.get("name") or "").strip()
        if not name:
            return JSONResponse({"ok": False, "error": "name required"}, status_code=400)
        category = (body.get("category") or "misc").strip() or "misc"
        return {"ok": org._quick_task(lambda: org.planner.teach(name, category), reload=True, name=f"teach {name}")}

    @app.post("/api/forget")
    def forget(body: dict = Body(...)):
        from .config import forget_item
        name = body.get("item")
        if org.busy or org.planner.holding is not None or not org.tasks.empty():
            return JSONResponse({"ok": False, "error": "busy: try again when the arm is idle"}, status_code=409)
        ok = bool(name) and forget_item(org.cfg, name)
        if ok:
            org.reload_config()
            org.say(f"Forgot the {name.replace('_', ' ')}.")
        return {"ok": ok}

    @app.post("/api/background/learn")
    def background_learn():
        return {"ok": org._quick_task(org.learn_background, name="learn empty table")}

    @app.post("/api/background/forget")
    def background_forget():
        org.background.forget()
        org.perception.unknown.clear()
        org.log("empty-table picture forgotten")
        return {"ok": True}

    @app.post("/api/motion")
    def motion(body: dict = Body(...)):
        org.motion.enabled = bool(body.get("enabled", True))
        if org.motion.enabled:
            org.motion.start()
        org.log(f"motion watch {'on' if org.motion.enabled else 'off'}")
        return {"enabled": org.motion.enabled}

    @app.post("/api/reload")
    def reload():
        return {"ok": org.reload_config()}

    @app.post("/api/sim/hand")
    def sim_hand(body: dict = Body(...)):
        if org.sim is None:
            return {"ok": False}
        org.sim.hand = (0.30, 0.15) if body.get("on") else None
        return {"ok": True}

    @app.post("/api/sim/scatter")
    def sim_scatter():
        if org.sim is None or org.busy:
            return {"ok": False}
        org.sim.scatter()
        org.world.clear()
        org.perception.unknown.clear()
        return {"ok": True}

    @app.post("/api/sim/take")
    def sim_take():
        """Pretend the person picked up what lies on the handover pad."""
        if org.sim is None:
            return {"ok": False}
        taken = org.sim.take_from_pad()
        org.log(f"sim: person took {', '.join(taken) or 'nothing'} from the pad")
        return {"ok": True, "taken": taken}

    @app.post("/api/sim/putdown")
    def sim_putdown():
        """Pretend the person laid what they took back on the table, loose."""
        if org.sim is None or org.busy:
            return {"ok": False}
        back = org.sim.put_down_taken()
        org.log(f"sim: person put down {', '.join(back) or 'nothing'}")
        return {"ok": True, "back": back}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="simulate camera, detector and arm")
    parser.add_argument("--no-voice", action="store_true", help="no microphone / spoken replies")
    parser.add_argument("--camera", type=int, default=None, help="camera index (overrides settings.yaml camera.index)")
    args = parser.parse_args()

    import uvicorn

    cfg = load_config()
    org = Organiser(cfg, sim=args.sim, voice=not args.no_voice, camera_index=args.camera)
    try:
        org.start()
    except ArmFault as exc:
        print(exc)
        org.shutdown()
        raise SystemExit(1)
    web = cfg.section("web")
    print(f"Open http://localhost:{web.get('port', 8000)} in a browser.")
    try:
        uvicorn.run(create_app(org), host=web.get("host", "0.0.0.0"), port=int(web.get("port", 8000)),
                    log_level="warning")
    finally:
        org.shutdown()


if __name__ == "__main__":
    main()
