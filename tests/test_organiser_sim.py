"""End to end in simulation: simulated camera + detector + FakeArm, real planner and safety logic."""
import math

import pytest

from organiser.arm import ArmStopped
from organiser.layout import HOME, PAD, TRAY
from organiser.planner import TaskError


@pytest.fixture
def org(make_org):
    return make_org()


def sim_obj(org, kind):
    return next(o for o in org.sim.objects if o["kind"] == kind)


def test_sees_everything(org):
    kinds = {t.kind for t in org.world.confirmed()}
    assert kinds == set(org.cfg.items)
    assert org.perception.markers_ok[0] == "ok"
    assert org._ready_for_motion() is None


def test_fetch_puts_item_on_pad_and_put_back_goes_home(org):
    org.planner.fetch("pliers")
    o = sim_obj(org, "pliers")
    assert org.layout.on_pad(o["x"], o["y"])
    assert org.arm.at_rest() and org.sim.held is None
    org.planner.label_states()
    assert org.world.of_kind("pliers")[0].state == PAD

    org.planner.put_back("pliers")
    org.planner.label_states()
    assert org.world.of_kind("pliers")[0].state in (HOME, TRAY)   # tray when something sits on its home


def test_placed_items_never_overlap(org):
    from organiser.geometry import point_in_polygon
    org.planner.tidy()
    polys = [(o["kind"], org.sim.polygon_xy(i)) for i, o in enumerate(org.sim.objects)]
    for i, (ka, pa) in enumerate(polys):
        for kb, pb in polys[i + 1:]:
            assert not any(point_in_polygon(x, y, pb) for x, y in pa), (ka, kb)


def test_tidy_puts_every_pickable_item_away(org):
    org.planner.tidy()
    for t in org.planner.label_states():
        spec = org.cfg.items[t.kind]
        if not spec.no_pick:
            assert t.state in (HOME, TRAY), (t.uid, t.state)


def test_no_pick_items_are_refused(org):
    with pytest.raises(TaskError, match="never touch|too wide"):
        org.planner.fetch("soldering_iron")


def test_out_of_reach_item_is_reported(org):
    o = sim_obj(org, "screwdriver")
    o["x"], o["y"] = -0.40, 0.0          # straight behind the arm
    org.perception.refresh(2)
    with pytest.raises(TaskError, match="out of my reach"):
        org.planner.fetch("screwdriver")
    assert org.arm.at_rest()


def test_stop_during_a_task(org):
    calls = {"n": 0}

    def gate():
        calls["n"] += 1
        if calls["n"] == 3:
            org.arm.request_stop()

    org.planner.safety_gate = gate
    with pytest.raises(ArmStopped):
        org.planner.fetch("pliers")
    assert not org.arm.at_rest()          # stopped where it was
    org.arm.clear_stop()
    org.planner.safety_gate = lambda: None
    org.planner.recover()                 # puts down anything held, folds to rest
    assert org.arm.at_rest() and org.sim.held is None


def test_hand_in_zone_blocks_the_gate(org):
    org.sim.hand = (0.30, 0.15)
    org.perception.step(update_world=False)
    assert org.perception.intrusions()
    org.sim.hand = None
    org.perception.step(update_world=False)
    assert not org.perception.intrusions()


def test_voice_text_routing(org):
    org.handle_text("hey piper give me the tape measure", wake_required=True)
    assert org.tasks.get_nowait() == ("fetch", "tape_measure", False)
    org.handle_text("give me the tape measure", wake_required=True)   # no wake word: ignored
    assert org.tasks.empty()
    org.handle_text("stop!", wake_required=True)                        # stop needs no wake word
    assert org.halted
