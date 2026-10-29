"""Where things belong on the table: handover pad, home spots, trays, no-go zones."""
import math

from .geometry import distance_to_polygon, point_in_polygon

PAD, HOME, TRAY, LOOSE, OUT_OF_REACH, NO_PICK = "pad", "home", "tray", "loose", "out_of_reach", "no_pick"


class Layout:
    def __init__(self, cfg):
        lay = cfg.layout
        arm = cfg.section("arm")
        self.half = float(lay.get("table", {}).get("half_size_m", 0.5))
        pad = lay["handover_pad"]
        self.pad = (float(pad["x"]), float(pad["y"]), math.radians(pad.get("yaw_deg", 0.0)))
        self.pad_radius = float(pad.get("radius", 0.06))
        self.homes = {
            hid: (float(h["x"]), float(h["y"]), math.radians(h.get("yaw_deg", 0.0)))
            for hid, h in (lay.get("homes") or {}).items()
        }
        self.home_radius = float(lay.get("home_radius_m", 0.04))
        self.trays = {}
        for name, tray in (lay.get("trays") or {}).items():
            slots = [(float(s[0]), float(s[1]), math.radians(s[2] if len(s) > 2 else 0.0)) for s in tray["slots"]]
            self.trays[name] = {"corners": [list(map(float, c)) for c in tray["corners"]], "slots": slots}
        self.no_go = {name: [list(map(float, c)) for c in poly] for name, poly in (lay.get("no_go") or {}).items()}
        stand = lay.get("soldering_stand")
        self.soldering_stand = (float(stand["x"]), float(stand["y"]), float(stand.get("radius", 0.08))) if stand else None
        self.keep_clear_of_hot = float(lay.get("keep_clear_of_hot_m", 0.10))
        self.markers = {int(k): (float(v[0]), float(v[1])) for k, v in (lay.get("markers") or {}).items()}
        self.reach_min = float(arm.get("reach_min_m", 0.13))
        self.reach_max = float(arm.get("reach_max_m", 0.45))

    # ------------------------------------------------------------- queries

    def on_table(self, x, y, margin=0.0):
        return abs(x) <= self.half + margin and abs(y) <= self.half + margin

    def in_reach_band(self, x, y):
        return self.reach_min <= math.hypot(x, y) <= self.reach_max

    def in_no_go(self, x, y, margin=0.0):
        return any(distance_to_polygon(x, y, poly) <= margin for poly in self.no_go.values())

    def on_pad(self, x, y):
        return math.hypot(x - self.pad[0], y - self.pad[1]) <= self.pad_radius

    def home_of(self, spec):
        return self.homes.get(spec.home) if spec.home else None

    def at_home(self, spec, x, y):
        home = self.home_of(spec)
        return home is not None and math.hypot(x - home[0], y - home[1]) <= self.home_radius

    def tray_at(self, x, y):
        for name, tray in self.trays.items():
            if point_in_polygon(x, y, tray["corners"]):
                return name
        return None

    def soldering_iron_in_stand(self, x, y):
        if self.soldering_stand is None:
            return True
        sx, sy, radius = self.soldering_stand
        return math.hypot(x - sx, y - sy) <= radius

    def state_of(self, spec, x, y, reachable):
        """Where an item is, in organiser terms."""
        if spec.no_pick:
            return NO_PICK
        if self.on_pad(x, y):
            return PAD
        if self.at_home(spec, x, y):
            return HOME
        tray = self.tray_at(x, y)
        if tray is not None and tray == spec.category:
            return TRAY
        if not reachable:
            return OUT_OF_REACH
        return LOOSE

    # ------------------------------------------------------------- speech

    def describe(self, x, y):
        """Location in words, from the point of view of a person standing at the front edge."""
        r = math.hypot(x, y)
        if r < 0.12:
            return "right next to my base"
        side = "on your right" if y > 0.12 else "on your left" if y < -0.12 else ""
        depth = "near you" if x > 0.15 else "at the back" if x < -0.15 else "in the middle"
        corner = abs(x) > 0.3 and abs(y) > 0.3
        if corner:
            return f"in the {'front' if x > 0 else 'back'} {'right' if y > 0 else 'left'} corner"
        if math.degrees(abs(math.atan2(y, x))) > 150:
            return "straight behind me"
        return " ".join(part for part in (depth, side) if part)
