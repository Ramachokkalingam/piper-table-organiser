"""Loads settings.yaml, items.yaml and layout.yaml from organiser/config/.

learned.yaml (written by the organiser itself, never by hand) overlays the two others:
    items: {hex_key: {prompt: hex key, size_m: [...], category: misc, home: L1, aliases: [...]}}
    homes: {L1: {x: .., y: .., yaw_deg: ..}, H2: {...}}       # new home spots, or moved ones
    item_homes: {pliers: H2}                                    # an existing item that was given another home
It is what "Piper, this is a hex key" and "this is where the pliers live" change, so the files you
edit by hand stay yours. Delete learned.yaml to forget everything taught.
"""
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
FILES = ("settings.yaml", "items.yaml", "layout.yaml")
LEARNED = "learned.yaml"          # the simulator uses learned_sim.yaml so teaching it never changes the real setup


@dataclass
class ItemSpec:
    name: str
    prompt: str
    aliases: list = field(default_factory=list)
    category: str = None
    home: str = None
    length: float = 0.15
    width: float = 0.03
    height: float = 0.02
    no_pick: str = None       # reason, spoken; None = pickable
    sharp: bool = False
    hot: bool = False
    learned: bool = False     # came from learned.yaml (taught by showing)
    seen_at: tuple = None     # where it lay when it was taught (learned items only)

    @property
    def grasp_z(self):
        """Fingertip height above the table when gripping: half the item height, 6-30 mm."""
        return min(max(self.height / 2.0, 0.006), 0.03)

    @property
    def spoken(self):
        return self.name.replace("_", " ")

    @property
    def be(self):
        """'are' for pliers / scissors, else 'is'."""
        return "are" if self.name.endswith("s") else "is"


@dataclass
class Config:
    settings: dict
    items: dict
    safety_classes: list
    layout: dict
    config_dir: Path
    mtimes: dict = field(default_factory=dict)
    learned_name: str = LEARNED

    def prompts(self):
        """Detector text prompts: every item prompt plus the safety classes."""
        seen = []
        for spec in self.items.values():
            if spec.prompt not in seen:
                seen.append(spec.prompt)
        return seen + [c for c in self.safety_classes if c not in seen]

    def item_for_prompt(self, prompt):
        for spec in self.items.values():
            if spec.prompt == prompt:
                return spec
        return None

    def section(self, name):
        return self.settings.get(name, {})

    def changed(self):
        """True when one of the config files was edited since this Config was loaded."""
        return _mtimes(self.config_dir, self.learned_name) != self.mtimes

    @property
    def learned_path(self):
        return self.config_dir / self.learned_name


def _read(path):
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _mtimes(config_dir, learned_name=LEARNED):
    out = {}
    for name in FILES + (learned_name,):
        path = Path(config_dir) / name
        out[name] = os.path.getmtime(path) if path.exists() else None
    return out


def _spec(name, raw, learned=False):
    length, width, height = raw.get("size_m", [0.15, 0.03, 0.02])
    return ItemSpec(
        name=name,
        prompt=raw.get("prompt", name.replace("_", " ")),
        aliases=list(raw.get("aliases", [])),
        category=raw.get("category"),
        home=raw.get("home"),
        length=float(length),
        width=float(width),
        height=float(height),
        no_pick=raw.get("no_pick"),
        sharp=bool(raw.get("sharp", False)),
        hot=bool(raw.get("hot", False)),
        learned=learned,
        seen_at=tuple(map(float, raw["seen_at"])) if learned and raw.get("seen_at") else None,
    )


def load_config(config_dir=CONFIG_DIR, learned_name=LEARNED):
    config_dir = Path(config_dir)
    settings = _read(config_dir / "settings.yaml")
    items_doc = _read(config_dir / "items.yaml")
    layout = _read(config_dir / "layout.yaml")
    learned = _read(config_dir / learned_name)

    items = {}
    for name, raw in (items_doc.get("items") or {}).items():
        items[name] = _spec(name, raw)
    for name, raw in (learned.get("items") or {}).items():
        if name in items:        # a taught correction of a hand-written item: only the given fields change
            base = items[name]
            items[name] = _spec(name, {
                "prompt": raw.get("prompt", base.prompt), "aliases": raw.get("aliases", base.aliases),
                "category": raw.get("category", base.category), "home": raw.get("home", base.home),
                "size_m": raw.get("size_m", [base.length, base.width, base.height]),
                "no_pick": raw.get("no_pick", base.no_pick), "sharp": raw.get("sharp", base.sharp),
                "hot": raw.get("hot", base.hot)}, learned=True)
        else:
            items[name] = _spec(name, raw, learned=True)
    for name, home in (learned.get("item_homes") or {}).items():
        if name in items:
            items[name].home = home
    if learned.get("homes"):
        layout = dict(layout)
        homes = dict(layout.get("homes") or {})
        homes.update(learned["homes"])
        layout["homes"] = homes

    return Config(
        settings=settings,
        items=items,
        safety_classes=list(items_doc.get("safety_classes", ["hand", "person"])),
        layout=layout,
        config_dir=config_dir,
        mtimes=_mtimes(config_dir, learned_name),
        learned_name=learned_name,
    )


# ---------------------------------------------------------------- learning (writes learned.yaml)


def slug(name):
    """'Hex Key' -> 'hex_key'."""
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "item"


def _write_learned(cfg, data):
    path = cfg.learned_path
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Written by the organiser when you teach it (\"this is a hex key\", \"this is where the pliers live\").\n"
              f"# Last change {time.strftime('%Y-%m-%d %H:%M')}. Delete this file to forget everything taught.\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, path)
    return path


def learn_home(cfg, item_name, x, y, yaw_deg):
    """Give an item a (new) home spot at (x, y) with its long axis along yaw_deg. Returns the home id."""
    if item_name not in cfg.items:
        raise KeyError(item_name)
    data = _read(cfg.learned_path)
    homes = data.setdefault("homes", {})
    spec = cfg.items[item_name]
    home_id = spec.home if spec.home else f"L_{item_name}"
    if spec.home and spec.home in (cfg.layout.get("homes") or {}) and not spec.learned:
        # a hand-written home: move that same id rather than inventing another one
        home_id = spec.home
    homes[home_id] = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw_deg": round(float(yaw_deg), 1)}
    if spec.learned and item_name in (data.get("items") or {}):
        data["items"][item_name]["home"] = home_id
    elif home_id != spec.home:
        data.setdefault("item_homes", {})[item_name] = home_id
    _write_learned(cfg, data)
    return home_id


def teach_item(cfg, spoken_name, length_m, width_m, x, y, yaw_deg, height_m=0.02, category="misc", aliases=(),
               no_pick=None, home=True):
    """Add a new item seen at (x, y); home=True also makes that spot its home (else it goes to its
    category tray when put away). Returns the item name (slug)."""
    name = slug(spoken_name)
    if name in cfg.items and not cfg.items[name].learned:
        raise ValueError(f"{name} is already in items.yaml")
    data = _read(cfg.learned_path)
    home_id = f"L_{name}"
    homes = data.setdefault("homes", {})
    if home:
        homes[home_id] = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw_deg": round(float(yaw_deg), 1)}
    else:
        homes.pop(home_id, None)
    entry = {
        "prompt": spoken_name.strip().lower(),
        "aliases": sorted({a.strip().lower() for a in aliases if a.strip()}),
        "category": category,
        "size_m": [round(float(length_m), 3), round(float(width_m), 3), round(float(height_m), 3)],
        "seen_at": [round(float(x), 3), round(float(y), 3)],
    }
    if home:
        entry["home"] = home_id
    if no_pick:
        entry["no_pick"] = str(no_pick)
    data.setdefault("items", {})[name] = entry
    _write_learned(cfg, data)
    return name


def forget_item(cfg, name):
    """Remove a taught item (and its home) from learned.yaml. Returns True if it was there."""
    data = _read(cfg.learned_path)
    items = data.get("items") or {}
    if name not in items:
        return False
    home = items.pop(name).get("home")
    if home and home in (data.get("homes") or {}):
        data["homes"].pop(home)
    _write_learned(cfg, data)
    return True
