"""Offline map of where the arm can pick (no arm needed), and a check of layout.yaml.

    .venv\\Scripts\\python.exe -m organiser.tools.reach_map

The map is drawn as the person standing at the front edge sees the table: front edge at the
bottom, back at the top, their left on the left. 5 cm grid.
  #  pickable      .  not pickable      A  arm base
  P  handover pad  H  home spot  T  tray slot   (lower case = NOT reachable: fix layout.yaml)
"""
import math

from ..arm import FakeArm
from ..config import load_config
from ..geometry import Kinematics
from ..layout import Layout
from ..planner import Planner


class _NoCamera:
    world = None


def main():
    cfg = load_config()
    kin = Kinematics(float(cfg.section("arm").get("tcp_offset_m", 0.1425)))
    arm = FakeArm(cfg, kin)
    layout = Layout(cfg)
    planner = Planner(cfg, arm, layout, _NoCamera(), say=print, log=print, safety_gate=lambda: None)

    marks = {}
    marks[(round(layout.pad[0], 2), round(layout.pad[1], 2))] = ("P", layout.pad[:2])
    for hx, hy, _ in layout.homes.values():
        marks[(round(hx, 2), round(hy, 2))] = ("H", (hx, hy))
    for tray in layout.trays.values():
        for sx, sy, _ in tray["slots"]:
            marks[(round(sx, 2), round(sy, 2))] = ("T", (sx, sy))

    problems = []
    for key, (char, (x, y)) in marks.items():
        if not planner.position_reachable(x, y):
            problems.append(f"{char} at ({x:.3f}, {y:.3f}) is NOT reachable")

    step = 0.05
    n = int(round(layout.half / step))
    print("person stands here (front edge)  ->  bottom of the map\n")
    for i in range(n, -n - 1, -1):            # x: back (top) ... front (bottom)
        x = -i * step
        row = ""
        for j in range(n, -n - 1, -1):        # person's left (-y) on the left of the printout
            y = -j * step
            if math.hypot(x, y) < 0.06:
                row += "A "
                continue
            near = [c for (mx, my), (c, _p) in marks.items() if abs(mx - x) < step / 2 and abs(my - y) < step / 2]
            ok = planner.position_reachable(x, y)
            if near:
                row += (near[0] if ok else near[0].lower()) + " "
            else:
                row += ("# " if ok else ". ")
        print(row)
    print("\nperson stands here (front edge)\n")
    print("\n".join(problems) if problems else "Layout OK: pad, every home spot and every tray slot is reachable.")


if __name__ == "__main__":
    main()
