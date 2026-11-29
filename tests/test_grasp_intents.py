import math

from organiser.config import load_config
from organiser.geometry import rect_polygon
from organiser.grasp import Grasp, plan_grasp, width_across
from organiser.intents import FETCH, LIST, RETURN, STOP, TIDY, WHERE, build_vocab, parse, strip_wake_word


def test_width_across_rectangle():
    poly = rect_polygon(0.2, 0.1, 0.18, 0.03, math.radians(30))
    assert abs(width_across(poly, 0.2, 0.1, math.radians(30), 0.0) - 0.03) < 0.003


def test_grasp_across_long_axis():
    poly = rect_polygon(0.3, 0.0, 0.20, 0.028, 0.0)
    g = plan_grasp(poly, 0.3, 0.0, 0.0, [])
    assert isinstance(g, Grasp)
    assert abs(math.cos(g.closing_angle)) < 1e-6           # fingers close across the x-axis item
    assert 0.028 <= g.open_width <= 0.07


def test_too_wide_is_refused():
    poly = rect_polygon(0.3, 0.0, 0.18, 0.09, 0.0)
    assert plan_grasp(poly, 0.3, 0.0, 0.0, []) == "it is too wide for my gripper"


def test_neighbour_blocks_fingers_then_slides():
    item = rect_polygon(0.3, 0.0, 0.20, 0.028, 0.0)
    # a box right beside the centre of the item, where a finger would land
    box = rect_polygon(0.3, 0.035, 0.03, 0.02, 0.0)
    g = plan_grasp(item, 0.3, 0.0, 0.0, [box])
    assert isinstance(g, Grasp) and abs(g.x - 0.3) >= 0.02   # moved along the handle to a clear spot


def test_intents():
    vocab = build_vocab(load_config())
    cases = {
        "give me the pliers": (FETCH, "pliers"),
        "can you pass the screw driver": (FETCH, "screwdriver"),
        "put the tape measure back": (RETURN, "tape_measure"),
        "I'm done with the scissors": (RETURN, "scissors"),
        "clean up the table": (TIDY, None),
        "where is the wire cutter": (WHERE, "wire_cutter"),
        "what's on the table": (LIST, None),
        "stop": (STOP, None),
        "bring me the side cutter": (FETCH, "wire_cutter"),
    }
    for text, (kind, item) in cases.items():
        intent = parse(text, vocab)
        assert (intent.kind, intent.item) == (kind, item), text
    assert parse("put it back", vocab).refers_to_it


def test_wake_word():
    assert strip_wake_word("Hey Piper, give me the pliers", ["piper", "hey piper"]) == (True, "give me the pliers")
    assert strip_wake_word("give me the pliers", ["piper"])[0] is False
