"""End to end in simulation: the new features working together with the real planner and safety logic."""
import math
import threading
import time

from organiser.geometry import rect_polygon
from organiser.layout import HOME, PAD, TRAY


def sim_obj(org, kind):
    return next(o for o in org.sim.objects if o["kind"] == kind)


def drain(org):
    out = []
    while not org.tasks.empty():
        out.append(org.tasks.get_nowait())
    return out


def test_unknown_object_is_seen_and_reported(make_org):
    org = make_org()
    unknown = org.perception.confirmed_unknown()
    assert len(unknown) == 1
    assert "don't recognise" in org.planner.inventory()


def test_did_you_mean_then_yes(make_org):
    org = make_org()
    org.handle_text("piper bring me the plyers", wake_required=True)
    assert org.pending and "pliers" in org.pending["question"]
    assert org.tasks.empty()
    org.handle_text("yes", wake_required=True)            # no wake word needed to answer
    assert drain(org) == [("fetch", "pliers", False)]
    assert org.pending is None
    org.handle_text("piper bring me the plyers", wake_required=True)
    org.handle_text("no", wake_required=True)
    assert org.tasks.empty() and org.pending is None


def test_several_items_in_one_request_and_cancel(make_org):
    org = make_org()
    org.handle_text("give me the pliers and the screwdriver", wake_required=False)
    assert [t[:2] for t in drain(org)] == [("fetch", "pliers"), ("fetch", "screwdriver")]
    org.handle_text("put the scissors and the pliers back")
    assert org.tasks.qsize() == 2
    org.handle_text("never mind")
    assert org.tasks.empty() and not org.halted        # cancel is not an emergency stop


def test_second_fetch_waits_until_the_pad_is_cleared(make_org):
    org = make_org()
    org.planner.fetch("pliers")
    org.planner.pad_wait_s = 20
    done = {}

    def second():
        try:
            org.planner.fetch("screwdriver")
            done["ok"] = True
        except Exception as exc:          # pragma: no cover - reported below
            done["err"] = exc

    t = threading.Thread(target=second)
    t.start()
    time.sleep(1.5)
    assert t.is_alive()                   # waiting: the pliers still lie on the pad
    assert org.sim.take_from_pad() == ["pliers"]
    t.join(timeout=30)
    assert done.get("ok"), done
    assert org.layout.on_pad(sim_obj(org, "screwdriver")["x"], sim_obj(org, "screwdriver")["y"])


def test_learn_home_by_voice(make_org):
    org = make_org()
    o = sim_obj(org, "tape_measure")
    old_home = org.layout.home_of(org.cfg.items["tape_measure"])
    org.handle_text("this is where the tape measure lives")
    assert org.cfg.items["tape_measure"].home is not None
    new_home = org.layout.home_of(org.cfg.items["tape_measure"])
    assert math.hypot(new_home[0] - o["x"], new_home[1] - o["y"]) < 0.01
    assert (new_home[0], new_home[1]) != (old_home[0], old_home[1])
    org.perception.refresh(2)
    org.planner.label_states()
    assert org.world.of_kind("tape_measure")[0].state == HOME
    assert (org.cfg.config_dir / "learned_sim.yaml").exists()
    assert not (org.cfg.config_dir / "learned.yaml").exists()      # the simulator never touches the real file


def test_teach_new_item_then_fetch_and_put_it_back(make_org):
    org = make_org()
    org.handle_text("this is a hex key")
    assert "hex_key" in org.cfg.items and org.cfg.items["hex_key"].learned
    org.perception.refresh(2)
    assert org.world.of_kind("hex_key"), "the simulated detector should now see the taught item"
    assert org.perception.confirmed_unknown() == []
    org.planner.fetch("hex_key")
    o = sim_obj(org, "hex_key")
    assert org.layout.on_pad(o["x"], o["y"])
    org.planner.put_back("hex_key")
    org.planner.label_states()
    assert org.world.of_kind("hex_key")[0].state in (HOME, TRAY)


def test_teaching_an_item_out_of_reach_gives_it_no_home(make_org):
    org = make_org()
    u = org.sim.unknowns[0]
    u["x"], u["y"] = -0.40, 0.12            # behind the arm: never reachable
    org.perception.refresh(2)
    said = []
    org.say = said.append
    org.handle_text("this is a hex key")
    spec = org.cfg.items["hex_key"]
    assert spec.learned and spec.home is None
    assert any("tray" in s for s in said)
    assert org.planner.destination_for(spec, "hex_key").label.endswith("tray")


def test_unknown_object_on_a_home_spot_blocks_placing_there(make_org):
    org = make_org()
    hx, hy, _ = org.layout.home_of(org.cfg.items["pliers"])
    org.sim.unknowns.append({"x": hx, "y": hy, "yaw": 0.0, "length": 0.08, "width": 0.08, "height": 0.03,
                             "colour": (90, 30, 30)})
    org.perception.refresh(2)
    target = org.planner.destination_for(org.cfg.items["pliers"], org.world.of_kind("pliers")[0].uid)
    assert target is not None and "tray" in target.label


def test_idle_tidy_returns_items_left_on_the_pad(make_org):
    org = make_org()
    org.planner.fetch("pliers")
    org.planner.label_states()
    item = org.world.of_kind("pliers")[0]
    assert item.state == PAD
    assert org.planner.pad_overdue(600) == []
    item.state_since -= 700                  # pretend it has been there for over 11 minutes
    assert [t.kind for t in org.planner.pad_overdue(600)] == ["pliers"]
    org.planner.tidy(include_pad=False, pad_older_than_s=600)
    org.planner.label_states()
    assert org.world.of_kind("pliers")[0].state in (HOME, TRAY)


def test_motion_in_the_zone_holds_the_safety_gate(make_org):
    org = make_org()
    org.motion.start()                       # the real watcher thread on the simulated camera
    time.sleep(0.5)
    org.motion.last_motion = time.time()     # something just moved
    released = {}

    def gate():
        org.safety_gate()
        released["t"] = time.time()

    t = threading.Thread(target=gate)
    start = time.time()
    t.start()
    t.join(timeout=10)
    org.motion.stop()
    assert released and released["t"] - start >= org.motion.settle_s - 0.05


# ---------------------------------------------------------------- regressions from the adversarial review

def test_yes_no_never_turn_into_a_fetch(make_org):
    org = make_org()
    org.handle_text("piper okay put the pliers back", wake_required=True)
    assert [t[0] for t in drain(org)] == ["return"]
    org.handle_text("piper right where is the screwdriver", wake_required=True)
    assert org.tasks.empty()
    org.handle_text("piper where are the plyers", wake_required=True)      # -> "did you mean the pliers?"
    org.handle_text("no, not the pliers, the screwdriver", wake_required=False)
    assert org.tasks.empty()                                               # a WHERE question stays a question
    org.handle_text("piper put the plyers back", wake_required=True)
    org.handle_text("no the screwdriver", wake_required=False)
    assert drain(org) == [("return", "screwdriver", False)]
    org.handle_text("piper the pliers are broken", wake_required=True)    # mentions an item: asks, never moves
    assert org.tasks.empty() and org.pending
    org.handle_text("don't give me the pliers")
    assert org.tasks.empty()


def test_unaddressed_speech_only_answers_a_live_question(make_org):
    org = make_org()
    org.handle_text("piper bring me the plyers", wake_required=True)
    org.pending["expires"] = time.time() - 1                               # nobody answered in time
    org.handle_text("yes", wake_required=True)
    assert org.tasks.empty() and org.pending is None
    org.handle_text("piper bring me the plyers", wake_required=True)
    org.handle_text("no the scissors", wake_required=True)                 # unaddressed, names a new item
    assert org.tasks.empty()


def test_emergency_word_stops(make_org):
    org = make_org()
    org.handle_text("emergency", wake_required=True)
    assert org.halted and org.arm.stop_requested


def test_resume_refused_while_a_stopped_task_unwinds(make_org):
    org = make_org()
    org.stop("test")
    org.busy = True
    assert org.resume() is False and org.arm.stop_requested
    org.busy = False
    assert org.resume() is True


def test_refusal_half_way_halts_instead_of_starting_the_next_task(make_org):
    org = make_org()
    org.planner.holding = "pliers"                                         # as if refused after picking
    assert "folded" in org._ready_for_motion()
    org.planner.holding = None
    assert org._ready_for_motion() is None


def test_frozen_camera_stops_the_safety_gate(make_org):
    import pytest
    from organiser.planner import TaskError
    org = make_org()
    old = time.time() - 10
    frame = org.camera.latest()[0]
    org.camera.latest = lambda: (frame, old)
    with pytest.raises(TaskError, match="not updating"):
        org.safety_gate()


def test_cancel_reaches_a_fetch_waiting_for_the_pad(make_org):
    from organiser.planner import TaskCancelled
    org = make_org()
    org.planner.fetch("pliers")
    org.planner.pad_wait_s = 30
    got = {}

    def second():
        try:
            org.planner.fetch("screwdriver")
        except TaskCancelled:
            got["cancelled"] = True

    t = threading.Thread(target=second)
    t.start()
    time.sleep(1.0)
    org.busy = True
    org.cancel("test")
    t.join(timeout=10)
    assert got.get("cancelled") and org.arm.at_rest()


def test_task_history_is_recorded(make_org):
    org = make_org()
    org.history.task_started("fetch", "pliers")
    org.planner.fetch("pliers")
    org.history.task_finished("fetch", "pliers", "ok")
    st = org.state()["stats"]
    assert st["tasks_ok"] == 1 and st["top_items"] == [("pliers", 1)]


def test_config_reload_picks_up_hand_edits(make_org):
    org = make_org()
    path = org.cfg.config_dir / "items.yaml"
    text = path.read_text(encoding="utf-8").replace("aliases: [plier,", "aliases: [gripper thing, plier,")
    path.write_text(text, encoding="utf-8")
    assert org.cfg.changed()
    assert org.reload_config()
    org.handle_text("give me the gripper thing")
    assert drain(org) == [("fetch", "pliers", False)]
