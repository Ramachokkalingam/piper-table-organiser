"""Fast, local motion watchdog for the arm's zone (frame differencing, ~10 times a second, CPU only).

The AI detector runs on the GPU machine about once a second and can miss a hand at low
confidence. This watchdog needs no network and no model: it looks for anything MOVING inside
the arm's zone. The safety gate waits until the zone has been still for a moment before the
arm starts the next move, and during a move it can flag (or stop on) movement that is not the
arm itself. The arm's own outline (base -> gripper corridor) is masked out.
"""
import math
import threading
import time

import cv2
import numpy as np

WORK_WIDTH = 320       # frames are shrunk to this width before differencing
ARM_HEIGHT_M = 0.12    # the arm's links are roughly this high when projected onto the table
ARM_WIDTH_M = 0.18     # corridor width masked out around the base -> gripper line
GRIPPER_RADIUS_M = 0.14


class MotionWatch:
    def __init__(self, camera, calib, zone_radius_m=0.55, min_fraction=0.004, threshold=25, settle_s=0.8,
                 arm_xy=None, arm_moving=None, period_s=0.1, on_intrusion=None, log=print):
        """arm_xy: callable -> (x, y) of the gripper tip (also at rest: the folded arm is there too), or None.
        arm_moving: callable -> True while a move is in progress.
        on_intrusion: callable(fraction) when movement is seen outside the arm corridor DURING a move."""
        self.camera = camera
        self.calib = calib
        self.zone_radius = float(zone_radius_m)
        self.min_fraction = float(min_fraction)
        self.threshold = int(threshold)
        self.settle_s = float(settle_s)
        self.arm_xy = arm_xy or (lambda: None)
        self.arm_moving = arm_moving or (lambda: False)
        self.period = float(period_s)
        self.on_intrusion = on_intrusion
        self.log = log
        self.enabled = True
        self.last_motion = 0.0          # when the zone last moved while the arm stood still
        self.last_intrusion = 0.0       # when something moved outside the arm corridor during a move
        self.fraction = 0.0             # latest moving share of the zone
        self.frames = 0
        self.last_processed = 0.0       # wall time of the newest frame processed
        self._prev = None
        self._prev_moving = False
        self._prev_arm_xy = None
        self._scale = None
        self._zone = None
        self._running = False
        self._thread = None

    # ------------------------------------------------------------- lifecycle

    def start(self):
        if self._thread is None:
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="motion", daemon=True)
            self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self):
        last_stamp = 0.0
        while self._running:
            frame, stamp = self.camera.latest()
            if frame is not None and stamp != last_stamp:
                last_stamp = stamp
                try:
                    self.process(frame, stamp)
                except Exception as exc:
                    self.log(f"motion watch: {exc}")
            time.sleep(self.period)

    # ------------------------------------------------------------- geometry

    def _prepare(self, frame):
        h, w = frame.shape[:2]
        self._scale = WORK_WIDTH / w
        small_shape = (int(round(h * self._scale)), WORK_WIDTH)
        zone = np.zeros(small_shape, np.uint8)
        poly = self.calib.polygon_to_px(_circle(0.0, 0.0, self.zone_radius))
        cv2.fillPoly(zone, [np.int32(np.asarray(poly) * self._scale)], 255)
        self._zone = zone
        self._zone_px = max(1, cv2.countNonZero(zone))

    def arm_mask(self, shape, arm_xy):
        """Mask (255 = arm) of the corridor from the base to the gripper tip, in work-size pixels."""
        mask = np.zeros(shape, np.uint8)
        if arm_xy is None:
            return mask
        base = np.asarray(self.calib.xy_to_pixel(0.0, 0.0, ARM_HEIGHT_M)) * self._scale
        tip = np.asarray(self.calib.xy_to_pixel(arm_xy[0], arm_xy[1], ARM_HEIGHT_M)) * self._scale
        px_per_m = self._px_per_m() * self._scale
        cv2.line(mask, tuple(np.int32(base)), tuple(np.int32(tip)), 255, max(1, int(ARM_WIDTH_M * px_per_m)))
        cv2.circle(mask, tuple(np.int32(tip)), max(1, int(GRIPPER_RADIUS_M * px_per_m)), 255, -1)
        cv2.circle(mask, tuple(np.int32(base)), max(1, int(0.12 * px_per_m)), 255, -1)
        return mask

    def _px_per_m(self):
        a = self.calib.xy_to_pixel(0.0, 0.0)
        b = self.calib.xy_to_pixel(0.1, 0.0)
        return math.dist(a, b) / 0.1

    # ------------------------------------------------------------- the work

    def process(self, frame, stamp=None):
        """One frame. Returns the moving share of the zone (after masking the arm), or None for the first frame."""
        stamp = time.time() if stamp is None else stamp
        if self._zone is None or self._zone.shape[1] != WORK_WIDTH or self._prev is None \
                or self._prev.shape[0] != int(round(frame.shape[0] * WORK_WIDTH / frame.shape[1])):
            self._prepare(frame)
        # colour, not grey: a hand can have the same brightness as a wooden table but not the same colour
        small = cv2.resize(frame, (WORK_WIDTH, self._zone.shape[0]), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        moving = bool(self.arm_moving())
        prev, self._prev = self._prev, small
        self.frames += 1
        self.last_processed = time.time()
        if prev is None:
            self._prev_moving = moving
            return None
        diff = cv2.absdiff(small, prev)
        diff = diff.max(axis=2) if diff.ndim == 3 else diff
        _ret, changed = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        changed = cv2.bitwise_and(changed, self._zone)
        arm_xy = self.arm_xy()
        # where the arm is now AND where it was a frame ago: both differ when it moves
        arm = cv2.bitwise_or(self.arm_mask(changed.shape, arm_xy), self.arm_mask(changed.shape, self._prev_arm_xy))
        self._prev_arm_xy = arm_xy
        outside_arm = cv2.bitwise_and(changed, cv2.bitwise_not(arm))
        fraction = cv2.countNonZero(outside_arm) / self._zone_px
        self.fraction = fraction
        if not self.enabled:
            return fraction
        if moving or self._prev_moving:
            # the arm just moved (or still is): only movement clearly away from it counts, as an intrusion
            if fraction >= 3 * self.min_fraction:
                self.last_intrusion = stamp
                if self.on_intrusion is not None:
                    self.on_intrusion(fraction)
        elif fraction >= self.min_fraction:
            self.last_motion = stamp
        self._prev_moving = moving
        return fraction

    # ------------------------------------------------------------- queries

    def still_for(self):
        """Seconds since anything last moved in the zone (also movement away from the arm during a move)."""
        if self.frames < 2:
            return 0.0
        return time.time() - max(self.last_motion, self.last_intrusion)

    def fresh(self, max_age_s=1.0):
        """True when a new camera frame was processed recently (a frozen camera is never 'still')."""
        return self.frames >= 2 and time.time() - self.last_processed <= max_age_s

    def settled(self, since=None):
        """True when the arm may start a move. since: also require a frame processed at or after this time."""
        if not self.enabled or not self._running:
            return True
        if not self.fresh():
            return False
        if since is not None and self.last_processed < since:
            return False
        return self.still_for() >= self.settle_s

    def state(self):
        return {"enabled": self.enabled, "still_s": round(min(self.still_for(), 999.0), 1),
                "fraction": round(self.fraction, 4), "settled": self.settled(),
                "intrusion_s_ago": None if not self.last_intrusion else round(time.time() - self.last_intrusion, 1)}


def _circle(cx, cy, r, n=48):
    return [[cx + r * math.cos(t), cy + r * math.sin(t)] for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
