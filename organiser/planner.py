"""Pick-and-place sequences and the organiser's tasks: fetch, put back, tidy, where, inventory.

A transfer is fully solved (grasp, every joint target, every path) BEFORE the arm moves:
  rest -> ready -> LIFT over item (gripper may tilt) -> APPROACH (vertical, 3 cm above grasp)
  -> straight down -> close & check grip -> straight up -> LIFT -> LIFT over target
  -> APPROACH -> straight down -> open -> straight up -> LIFT -> ready -> rest
then the camera checks the item really ended up where it should.
"""
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from .arm import REST
from .geometry import R_to_rpy, Rz, point_in_polygon, rect_polygon
from .grasp import plan_grasp
from .layout import HOME, LOOSE, NO_PICK, OUT_OF_REACH, PAD, TRAY


class TaskError(Exception):
    """The organiser can't do what was asked; the message is spoken to the person."""


class GraspMissed(Exception):
    pass


class TaskCancelled(Exception):
    """The person cancelled a task before the arm moved for it."""


@dataclass
class Target:
    x: float
    y: float
    axis: float      # long-axis direction the item should end up with (rad)
    label: str       # spoken, e.g. "the handover pad"


class Planner:
    def __init__(self, cfg, arm, layout, perception, say, log, safety_gate):
        a = cfg.section("arm")
        self.cfg = cfg
        self.arm = arm
        self.kin = arm.kin
        self.layout = layout
        self.perception = perception
        self.world = perception.world
        self.say = say
        self.log = log
        self.safety_gate = safety_gate
        self.table_z = arm.table_z
        self.lift_z = self.table_z + float(a.get("lift_above_table_m", 0.15))
        self.max_tilt = float(a.get("max_lift_tilt_deg", 30))
        self.approach_dz = float(a.get("approach_above_grasp_m", 0.03))
        self.max_grasp_width = float(a.get("max_grasp_width_m", 0.06))
        self.gripper_open = float(a.get("gripper_open_m", 0.07))
        self.grasp_min_width = float(a.get("grasp_min_width_m", 0.003))
        self.grip_width_tol = float(a.get("grip_width_tolerance_m", 0.02))
        self.transit_min_z = self.table_z + float(a.get("transit_min_z_above_table_m", 0.06))
        self.place_tol = float(cfg.section("behaviour").get("placed_check_tolerance_m", 0.04))
        self.occupied_tol = float(cfg.section("behaviour").get("occupied_footprint_fraction", 0.12))
        self.pad_wait_s = float(cfg.section("behaviour").get("pad_wait_seconds", 60))
        rx, ry, rz = a.get("ready_tcp", [0.25, 0.0, 0.15])
        self.q_ready, _yaw, _tilt = self.kin.ik_down(rx, ry, self.table_z + rz, self.arm.yaw_for_closing(math.pi / 2),
                                                    self.arm.R_down, None, self.max_tilt)
        if self.q_ready is None:
            raise ValueError(f"settings.yaml arm.ready_tcp {a.get('ready_tcp')} is not reachable")
        self._reach_cache = {}
        self.holding = None       # kind of the item in the gripper, if any
        self.holding_spec = None  # its ItemSpec, kept so recover() works even if the item is forgotten meanwhile
        self._cancel = threading.Event()
        self._waiting = False

    # ================================================================ reachability

    def _ik_exact(self, x, y, z, yaw, q_ref):
        T = np.eye(4)
        T[:3, :3] = Rz(yaw) @ self.arm.R_down
        T[:3, 3] = (x, y, z)
        return self.kin.ik(T, q_ref)

    def _chain(self, x, y, closing, grasp_z, q_ref):
        """Joint targets to grip (or release) at (x, y): lift, approach, and the vertical poses. None if impossible."""
        approach_z = grasp_z + self.approach_dz
        q_app, yaw, _ = self.kin.ik_down(x, y, approach_z, self.arm.yaw_for_closing(closing),
                                         self.arm.R_down, q_ref, 0.0)
        if q_app is None:
            return None
        q_grasp = self._ik_exact(x, y, grasp_z, yaw, q_app)
        q_lift, _, _ = self.kin.ik_down(x, y, self.lift_z, yaw, self.arm.R_down, q_app, self.max_tilt)
        if q_grasp is None or q_lift is None:
            return None
        if self.kin.min_tcp_z_on_path(q_lift, q_app) < approach_z - 0.005:
            return None  # would dip below the approach height on the way down
        return {
            "lift": q_lift,
            "approach": q_app,
            "approach_pose": self.arm.down_pose(x, y, approach_z, yaw),
            "grasp_pose": self.arm.down_pose(x, y, grasp_z, yaw),
        }

    def position_reachable(self, x, y):
        """Can the arm pick something flat at (x, y)? (cached, 1 cm grid)"""
        key = (round(x, 2), round(y, 2))
        if key not in self._reach_cache:
            ok = (self.layout.on_table(x, y, 0.02) and self.layout.in_reach_band(x, y)
                  and any(self._chain(x, y, c, self.table_z + 0.01, self.q_ready) is not None
                          for c in (0.0, math.pi / 2)))
            self._reach_cache[key] = ok
        return self._reach_cache[key]

    def label_states(self):
        """Give every confirmed item its organiser state (home / tray / pad / loose / ...)."""
        items = self.world.confirmed()
        now = time.time()
        for item in items:
            spec = self.cfg.items[item.kind]
            item.reachable = self.position_reachable(item.x, item.y)
            state = self.layout.state_of(spec, item.x, item.y, item.reachable)
            if state != item.state or not item.state_since:
                item.state_since = now
            item.state = state
        return items

    # ================================================================ places

    def _hot_spots(self):
        return [(t.x, t.y) for t in self.world.confirmed() if self.cfg.items[t.kind].hot]

    def _check_not_hot(self, x, y, what):
        for hx, hy in self._hot_spots():
            if math.hypot(x - hx, y - hy) < self.layout.keep_clear_of_hot:
                raise TaskError(f"I won't {what} that close to the soldering iron.")

    def _free(self, x, y, axis, spec, moving_uid, margin=0.015):
        """Is there room to lay the item down at (x, y) along axis? Checks its whole footprint."""
        footprint = rect_polygon(x, y, spec.length + 2 * margin, spec.width + 2 * margin, axis)
        samples = [(x + u * math.cos(axis) - v * math.sin(axis), y + u * math.sin(axis) + v * math.cos(axis))
                   for u in np.linspace(-spec.length / 2 - margin, spec.length / 2 + margin, 9)
                   for v in np.linspace(-spec.width / 2 - margin, spec.width / 2 + margin, 3)]
        for px, py in samples:
            if self.layout.in_no_go(px, py) or not self.layout.on_table(px, py):
                return False
            if any(math.hypot(px - hx, py - hy) < self.layout.keep_clear_of_hot for hx, hy in self._hot_spots()):
                return False
        for t in self.world.confirmed():
            if t.uid == moving_uid:
                continue
            if any(point_in_polygon(px, py, t.obs.polygon_xy) for px, py in samples):
                return False
            if any(point_in_polygon(px, py, footprint) for px, py in t.obs.polygon_xy):
                return False
        # things the detector did not name (a phone, a mug): the empty-table comparison sees them
        # (the named items are already cut out of that mask, the moving one included)
        if self.perception is not None and hasattr(self.perception, "occupied"):
            if self.perception.occupied(footprint) > self.occupied_tol:
                return False
            # items seen in the newest frame but not confirmed yet are obstacles too
            moving = next((t for t in self.world.confirmed() if t.uid == moving_uid), None)
            for obs in getattr(self.perception, "last_items", []) or []:
                if moving is not None and obs.kind == moving.kind and math.hypot(obs.x - moving.x, obs.y - moving.y) < 0.05:
                    continue
                if any(point_in_polygon(px, py, obs.polygon_xy) for px, py in samples) or \
                        any(point_in_polygon(px, py, footprint) for px, py in obs.polygon_xy):
                    return False
        return True

    def destination_for(self, spec, moving_uid):
        """Home spot if free, else a free slot in the item's category tray."""
        home = self.layout.home_of(spec)
        if home and self._free(*home, spec, moving_uid) and self.position_reachable(home[0], home[1]):
            return Target(home[0], home[1], home[2], "its home spot")
        tray = self.layout.trays.get(spec.category)
        if tray:
            for sx, sy, syaw in tray["slots"]:
                if self._free(sx, sy, syaw, spec, moving_uid) and self.position_reachable(sx, sy):
                    return Target(sx, sy, syaw, f"the {spec.category.replace('_', ' ')} tray")
        return None

    def pad_target(self):
        x, y, yaw = self.layout.pad
        return Target(x, y, yaw, "the handover pad")

    # ================================================================ motion

    def _jmove(self, q, label, min_z=None):
        """Joint move; if the straight joint path would dip too low, go via the ready pose."""
        min_z = self.transit_min_z if min_z is None else min_z
        current = self.arm.joints()
        if self.kin.min_tcp_z_on_path(current, q) < min_z:
            if self.kin.min_tcp_z_on_path(current, self.q_ready) < min_z or \
                    self.kin.min_tcp_z_on_path(self.q_ready, q) < min_z:
                raise TaskError("I can't find a safe path there.")
            self.safety_gate()
            self.arm.move_joints(self.q_ready, "ready")
        self.safety_gate()
        self.arm.move_joints(q, label)

    def go_ready(self):
        if self.arm.at_rest():
            self.safety_gate()
            self.arm.move_joints(self.q_ready, "ready")

    def go_rest(self):
        if not self.arm.at_rest():
            self._jmove(self.q_ready, "ready")
            self.safety_gate()
            self.arm.move_joints(list(REST), "rest")

    def transfer(self, item, target):
        """Move one item to target. Raises TaskError (with a spoken reason) before moving if it can't."""
        spec = self.cfg.items[item.kind]
        others = [t.obs.polygon_xy for t in self.world.confirmed() if t.uid != item.uid]
        grasp = plan_grasp(item.obs.polygon_xy, item.x, item.y, item.obs.axis, others,
                           self.max_grasp_width, self.gripper_open)
        if isinstance(grasp, str):
            raise TaskError(f"I can't pick up the {spec.spoken}: {grasp}.")
        self._check_not_hot(grasp.x, grasp.y, "reach")
        self._check_not_hot(target.x, target.y, "put things")
        grasp_z = self.table_z + spec.grasp_z
        src = self._chain(grasp.x, grasp.y, grasp.closing_angle, grasp_z, self.q_ready)
        if src is None:
            raise TaskError(f"The {spec.spoken} {spec.be} {self.layout.describe(item.x, item.y)}, out of my reach. "
                            "Please slide it closer.")
        dst = self._chain(target.x, target.y, target.axis + math.pi / 2, grasp_z + 0.005, src["lift"])
        if dst is None:
            raise TaskError(f"I can't reach {target.label}.")

        self.log(f"transfer {item.uid} ({item.x:.3f}, {item.y:.3f}) -> {target.label} ({target.x:.3f}, {target.y:.3f}); "
                 f"grip width {1000 * grasp.item_width:.0f} mm")
        self.go_ready()
        if self.arm.dry_run:
            self._jmove(src["lift"], f"above the {spec.spoken} (dry run)")
            self.say(f"Dry run: this is above the {spec.spoken}.")
            self._pause(1.5)
            self._jmove(dst["lift"], f"above {target.label} (dry run)")
            self.say(f"And this is above {target.label}.")
            self._pause(1.5)
            self.go_rest()
            return

        # --- pick
        self.arm.gripper(grasp.open_width, "open")
        self._jmove(src["lift"], f"above the {spec.spoken}")
        self._jmove(src["approach"], "approach", min_z=grasp_z + self.approach_dz - 0.005)
        self.arm.move_linear(src["grasp_pose"], "down to grip")
        width = self.arm.gripper(0.0, "close")
        if width < self.grasp_min_width:
            self.arm.gripper(grasp.open_width, "open")
            self.arm.move_linear(src["approach_pose"], "up (missed)")
            self.arm.move_joints(src["lift"], "lift (missed)")
            raise GraspMissed()
        if abs(width - grasp.item_width) > self.grip_width_tol:
            # the fingers stopped somewhere unexpected: probably holding something else
            self.log(f"grip width {1000 * width:.0f} mm, expected {1000 * grasp.item_width:.0f} mm")
            self.arm.gripper(grasp.open_width, "open")
            self.arm.move_linear(src["approach_pose"], "up (wrong grip)")
            self.arm.move_joints(src["lift"], "lift (wrong grip)")
            self.go_rest()
            raise TaskError(f"Something felt wrong when I gripped the {spec.spoken}, so I let go. "
                            "Is something lying on it?")
        self.holding = item.kind
        self.holding_spec = spec
        self.log(f"holding {item.uid}: fingers at {1000 * width:.0f} mm")
        self.arm.move_linear(src["approach_pose"], "up with item")
        self.arm.move_joints(src["lift"], "lift with item")
        # --- carry and place
        self._jmove(dst["lift"], f"above {target.label}")
        self._jmove(dst["approach"], "approach", min_z=grasp_z + self.approach_dz - 0.005)
        self.arm.move_linear(dst["grasp_pose"], "down to place")
        self.arm.gripper(grasp.open_width, "release")
        self.holding = None
        self.holding_spec = None
        self.arm.move_linear(dst["approach_pose"], "up")
        self.arm.move_joints(dst["lift"], "lift")
        self.go_rest()
        self.arm.gripper(0.0, "close at rest")

    def _pause(self, seconds):
        """Sleep that a STOP interrupts."""
        end = time.time() + seconds
        while time.time() < end:
            self.arm.check_stop()
            time.sleep(0.05)

    def recover(self):
        """After a stop between moves: put anything still held on the pad, then fold to rest."""
        if self.arm.at_rest():
            return
        T = self.kin.tcp_T(self.arm.joints())
        if T[2, 3] < self.table_z + 0.07:  # low over the table: straight up first
            self.safety_gate()
            self.arm.move_linear([float(T[0, 3]), float(T[1, 3]), self.table_z + 0.07] + R_to_rpy(T[:3, :3]), "up")
        if self.holding:
            held = self.holding_spec or self.cfg.items.get(self.holding)
            pad = self.pad_target()
            grasp_z = self.table_z + held.grasp_z + 0.005
            dst = self._chain(pad.x, pad.y, pad.axis + math.pi / 2, grasp_z, self.arm.joints())
            if dst is None:
                raise TaskError("I am holding something and can't reach the handover pad. "
                                "Please take it out of my gripper.")
            self._jmove(dst["lift"], "above the handover pad", min_z=self.table_z + 0.04)
            self._jmove(dst["approach"], "approach", min_z=grasp_z + self.approach_dz - 0.005)
            self.arm.move_linear(dst["grasp_pose"], "down to place")
            self.arm.gripper(self.gripper_open, "release")
            self.say(f"I put the {held.spoken} on the handover pad.")
            self.holding = None
            self.holding_spec = None
            self.arm.move_linear(dst["approach_pose"], "up")
            self.arm.move_joints(dst["lift"], "lift")
        self._jmove(self.q_ready, "ready", min_z=self.table_z + 0.04)
        self.safety_gate()
        self.arm.move_joints(list(REST), "rest")

    def move_item(self, item, target, attempts=2):
        """transfer() with one retry after a missed grip, then a camera check of the result."""
        spec = self.cfg.items[item.kind]
        for attempt in range(attempts):
            try:
                self.transfer(item, target)
                break
            except GraspMissed:
                self.go_rest()
                self.perception.refresh()
                again = [t for t in self.world.of_kind(item.kind) if math.hypot(t.x - item.x, t.y - item.y) < 0.1]
                if not again or attempt == attempts - 1:
                    raise TaskError(f"I missed the {spec.spoken}.")
                self.say("Missed it, trying again.")
                item = again[0]
        self.perception.refresh()
        if self.arm.dry_run:
            return True
        placed = any(math.hypot(t.x - target.x, t.y - target.y) <= self.place_tol for t in self.world.of_kind(item.kind))
        if not placed:
            self.say(f"I put the {spec.spoken} down, but I can't see it on {target.label}. Please check.")
        return placed

    # ================================================================ tasks

    def _spec(self, kind):
        if kind not in self.cfg.items:
            raise TaskError("I don't know that item.")
        return self.cfg.items[kind]

    def fetch(self, kind):
        spec = self._spec(kind)
        self.label_states()
        items = self.world.of_kind(kind)
        if spec.no_pick:
            where = f" It is {self.layout.describe(items[0].x, items[0].y)}." if items else ""
            raise TaskError(f"Sorry, I don't pick up the {spec.spoken}: {spec.no_pick}.{where}")
        if not items:
            raise TaskError(f"I can't see the {spec.spoken} on the table.")
        if any(t.state == PAD for t in items):
            self.say(f"The {spec.spoken} {spec.be} already on the handover pad.")
            return
        reachable = [t for t in items if t.reachable]
        if not reachable:
            raise TaskError(f"The {spec.spoken} {spec.be} {self.layout.describe(items[0].x, items[0].y)}, "
                            "out of my reach. Please slide it closer.")
        pad = self.pad_target()
        item = min(reachable, key=lambda t: math.hypot(t.x - pad.x, t.y - pad.y))
        blocker = self._pad_blocker(item.uid)
        if blocker is not None:
            blocker = self._wait_for_pad(item.uid, blocker, spec)
        if blocker is not None:
            raise TaskError(f"The handover pad is busy with the {self.cfg.items[blocker.kind].spoken}. "
                            "Please take it first.")
        if not self._free(pad.x, pad.y, pad.axis, spec, item.uid):
            raise TaskError("Something is in the way on the handover pad. Please clear it.")
        self.say(f"Getting the {spec.spoken}.")
        if self.move_item(item, pad):
            self.say(f"Here {spec.be} the {spec.spoken}." + (" Careful, it is sharp." if spec.sharp else ""))

    def _pad_blocker(self, moving_uid):
        return next((t for t in self.world.confirmed() if t.uid != moving_uid and t.state == PAD), None)

    def _wait_for_pad(self, moving_uid, blocker, spec):
        """The pad holds something else: ask the person to take it and wait (arm stays at rest).
        Returns the item still blocking after pad_wait_s, or None once the pad is clear."""
        if self.pad_wait_s <= 0 or not self.arm.at_rest():
            return blocker
        self.say(f"Please take the {self.cfg.items[blocker.kind].spoken} from the handover pad, "
                 f"then I'll bring the {spec.spoken}.")
        deadline = time.time() + self.pad_wait_s
        self._cancel.clear()
        self._waiting = True
        try:
            return self._pad_wait_loop(moving_uid, blocker, deadline)
        finally:
            self._waiting = False

    def cancel_waiting(self):
        """Cancel a task that is waiting with the arm at rest (returns True if one was). Never interrupts motion."""
        if self._waiting:
            self._cancel.set()
            return True
        return False

    def _pad_wait_loop(self, moving_uid, blocker, deadline):
        while time.time() < deadline:
            for _ in range(10):
                self.arm.check_stop()
                if self._cancel.is_set():
                    raise TaskCancelled()
                time.sleep(0.1)
            try:
                self.perception.step()
            except Exception:
                continue
            self.label_states()
            blocker = self._pad_blocker(moving_uid)
            if blocker is None:
                return None
        return blocker

    def put_back(self, kind):
        spec = self._spec(kind)
        self.label_states()
        items = self.world.of_kind(kind)
        if not items:
            raise TaskError(f"I can't see the {spec.spoken} on the table.")
        away = [t for t in items if t.state not in (HOME, TRAY)]
        if not away:
            self.say(f"The {spec.spoken} {spec.be} already put away.")
            return
        if spec.no_pick:
            raise TaskError(f"Sorry, I don't pick up the {spec.spoken}: {spec.no_pick}.")
        movable = [t for t in away if t.reachable]
        if not movable:
            raise TaskError(f"The {spec.spoken} {spec.be} {self.layout.describe(away[0].x, away[0].y)}, out of my reach.")
        item = sorted(movable, key=lambda t: t.state != PAD)[0]
        target = self.destination_for(spec, item.uid)
        if target is None:
            raise TaskError(f"There is no free place for the {spec.spoken}.")
        self.say(f"Putting the {spec.spoken} away.")
        if self.move_item(item, target):
            self.say(f"The {spec.spoken} {spec.be} back in {target.label}.")

    def pad_overdue(self, older_than_s):
        """Items that have sat on the handover pad longer than older_than_s (None/0 = never)."""
        if not older_than_s:
            return []
        now = time.time()
        return [t for t in self.label_states() if t.state == PAD and now - t.state_since >= older_than_s]

    def tidy(self, include_pad=True, pad_older_than_s=None):
        self.label_states()
        moved, failed, attempted = [], [], set()
        for _ in range(12):
            items = self.label_states()
            overdue = {t.uid for t in self.pad_overdue(pad_older_than_s)}
            todo = [t for t in items
                    if (t.state == LOOSE or (t.state == PAD and (include_pad or t.uid in overdue)))
                    and (t.kind, round(t.x, 1), round(t.y, 1)) not in attempted]
            if not todo:
                break
            if not moved and not failed:
                self.say(f"Tidying up {len(todo)} item{'s' if len(todo) > 1 else ''}.")
            item = min(todo, key=lambda t: math.hypot(t.x - 0.25, t.y))
            attempted.add((item.kind, round(item.x, 1), round(item.y, 1)))
            spec = self.cfg.items[item.kind]
            target = self.destination_for(spec, item.uid)
            if target is None:
                failed.append(f"the {spec.spoken}, no free place")
                continue
            try:
                self.move_item(item, target)
                moved.append(spec.spoken)
            except TaskError as exc:
                failed.append(f"the {spec.spoken}: {exc}")
        far = [self.cfg.items[t.kind].spoken for t in self.label_states() if t.state == OUT_OF_REACH]
        if not moved and not failed:
            self.say("The table is already tidy.")
        else:
            parts = []
            if moved:
                parts.append("I put away the " + ", the ".join(moved) + ".")
            if failed:
                parts.append("I could not move " + "; ".join(failed))
            self.say(" ".join(parts))
        if far:
            self.say("Out of my reach: the " + ", the ".join(far) + ". Please slide them closer.")

    def where(self, kind):
        spec = self._spec(kind)
        self.label_states()
        items = self.world.of_kind(kind)
        if not items:
            return f"I can't see the {spec.spoken} on the table."
        parts = []
        for t in items:
            place = {PAD: "on the handover pad", HOME: "at its home spot", TRAY: "in its tray"}.get(t.state)
            spot = self.layout.describe(t.x, t.y)
            parts.append(f"{place}, {spot}" if place else spot)
        return f"The {spec.spoken} {spec.be} " + "; another one is ".join(parts) + "."

    def inventory(self):
        items = self.label_states()
        if not items:
            return "I can't see anything I know on the table."
        loose = [self.cfg.items[t.kind].spoken for t in items if t.state in (LOOSE, OUT_OF_REACH)]
        tidy = [self.cfg.items[t.kind].spoken for t in items if t.state in (HOME, TRAY)]
        pad = [self.cfg.items[t.kind].spoken for t in items if t.state == PAD]
        other = [self.cfg.items[t.kind].spoken for t in items if t.state == NO_PICK]
        parts = [f"I can see {len(items)} thing{'s' if len(items) > 1 else ''}."]
        if tidy:
            parts.append("Put away: " + ", ".join(tidy) + ".")
        if loose:
            parts.append("Lying around: " + ", ".join(loose) + ".")
        if pad:
            parts.append("On the handover pad: " + ", ".join(pad) + ".")
        if other:
            parts.append("Also: " + ", ".join(other) + ".")
        unknown = self.unknown_things()
        if unknown:
            parts.append(f"And {len(unknown)} thing{'s' if len(unknown) > 1 else ''} I don't recognise, "
                         + "; ".join(self.layout.describe(b.x, b.y) for b in unknown[:3]) + ".")
        return " ".join(parts)

    def unknown_things(self):
        if self.perception is None or not hasattr(self.perception, "confirmed_unknown"):
            return []
        return self.perception.confirmed_unknown()

    # ================================================================ teaching

    def learn_home(self, kind):
        """Make where the item lies now its home spot. Returns the spoken confirmation."""
        from .config import learn_home
        spec = self._spec(kind)
        if spec.no_pick:
            raise TaskError(f"I never move the {spec.spoken}, so it has no home spot.")
        items = self.world.of_kind(kind)
        if not items:
            raise TaskError(f"I can't see the {spec.spoken} on the table.")
        item = items[0] if len(items) == 1 else min(items, key=lambda t: t.state in (HOME, TRAY))
        if self.layout.on_pad(item.x, item.y):
            raise TaskError("That is the handover pad, not a home spot.")
        if self.layout.in_no_go(item.x, item.y, 0.02):
            raise TaskError("I never place things there.")
        if not self.position_reachable(item.x, item.y):
            raise TaskError(f"I can't reach that spot ({self.layout.describe(item.x, item.y)}), "
                            "so it can't be the home.")
        home_id = learn_home(self.cfg, kind, item.x, item.y, math.degrees(item.obs.axis))
        self.log(f"learned home {home_id} for {kind} at ({item.x:.3f}, {item.y:.3f}), "
                 f"axis {math.degrees(item.obs.axis):.0f} deg")
        verb = "live" if spec.be == "are" else "lives"
        return f"Okay, the {spec.spoken} now {verb} {self.layout.describe(item.x, item.y)}."

    def teach(self, spoken_name, category="misc"):
        """Name the unknown object on the table (there must be one, or one clearly nearest the person)."""
        from .config import slug, teach_item
        name = slug(spoken_name)
        if name in self.cfg.items and not self.cfg.items[name].learned:
            raise TaskError(f"I already know the {spoken_name}.")
        unknown = self.unknown_things()
        if not unknown:
            if self.perception is None or self.perception.background is None or not self.perception.background.ready:
                raise TaskError("I have no picture of the empty table yet. Clear it and say: Piper, the table is empty.")
            raise TaskError("I don't see anything new on the table. Put it down where I can see it.")
        blob = unknown[0]
        if len(unknown) > 1:
            by_front = sorted(unknown, key=lambda b: -b.x)       # nearest the person first
            if by_front[0].x - by_front[1].x < 0.10:
                raise TaskError(f"I see {len(unknown)} things I don't know. Leave only the new one on the table.")
            blob = by_front[0]
        length = max(blob.length, 0.03)
        width = max(blob.width, 0.012)
        wide = width > self.max_grasp_width
        home_ok = (not wide and self.position_reachable(blob.x, blob.y) and not self.layout.on_pad(blob.x, blob.y)
                   and not self.layout.in_no_go(blob.x, blob.y, 0.02))
        teach_item(self.cfg, spoken_name, length, width, blob.x, blob.y, math.degrees(blob.axis), category=category,
                   no_pick="it is too wide for my gripper" if wide else None, home=home_ok)
        self.log(f"taught {name}: {1000 * length:.0f} x {1000 * width:.0f} mm at ({blob.x:.3f}, {blob.y:.3f})"
                 + (" (too wide to pick)" if wide else "") + ("" if home_ok else ", no home spot"))
        reply = f"Got it: this is the {spoken_name}, about {100 * length:.0f} by {100 * width:.0f} centimetres"
        if wide:
            return reply + ". It is too wide for my gripper, so I will only tell you where it is."
        if home_ok:
            return reply + f", and it lives {self.layout.describe(blob.x, blob.y)}."
        tray = category.replace("_", " ")
        return reply + (f". I can't reach where it lies now, so when I tidy it goes in the {tray} tray. "
                        "Put it where it belongs and say: this is where the "
                        f"{spoken_name} lives.")
