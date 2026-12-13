"""Hanoi success requires legal measured moves, not only the final tower."""

from copy import deepcopy

from sim_exam.tasks.r8.game import HanoiRules


def game():
    return HanoiRules(("a", "b", "c"), ("large", "middle", "small"), "a", "b")


def observed_move(rules, locations, ring, destination, time):
    locations[ring] = None
    rules.observe(time, locations, moving={ring}, landed=set(locations) - {ring})
    locations[ring] = destination
    rules.observe(time + 0.1, locations, landed=set(locations))


def test_three_disk_hanoi_requires_and_records_the_seven_legal_moves():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    sequence = (
        ("small", "b"),
        ("middle", "c"),
        ("small", "c"),
        ("large", "b"),
        ("small", "a"),
        ("middle", "b"),
        ("small", "b"),
    )
    for index, (ring, destination) in enumerate(sequence):
        observed_move(rules, locations, ring, destination, index)
        state = rules.snapshot()
        assert state["legal"]
        assert len(state["moves"]) == index + 1
        assert state["complete"] is (index == 6)
    assert state["stacks"] == {"a": [], "b": ["large", "middle", "small"], "c": []}
    assert state["minimum_moves"] == 7
    assert [(move["body"], move["destination"]) for move in state["moves"]] == list(
        sequence
    )


def test_final_tower_without_the_moves_is_not_a_hanoi_solution():
    rules = game()
    locations = dict.fromkeys(rules.rings, "b")
    rules.observe(1.0, locations, landed=set(locations))
    result = rules.snapshot()
    assert not result["legal"] and not result["complete"]
    assert result["violations"][0]["reason"] == "multiple_disks_moved"


def test_picking_a_covered_disk_is_illegal_even_before_it_clears_the_shaft():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    rules.observe(1.0, locations, moving={"large"})
    assert rules.snapshot()["violations"][0]["reason"] == "non_top_disk_moved"


def test_larger_disk_cannot_be_placed_on_a_smaller_disk():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    observed_move(rules, locations, "small", "b", 1.0)
    observed_move(rules, locations, "middle", "b", 2.0)
    result = rules.snapshot()
    assert not result["complete"]
    assert result["violations"][0]["reason"] == "larger_on_smaller"


def test_one_disk_must_land_before_another_disk_is_moved():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    locations["small"] = None
    rules.observe(1.0, locations, moving={"small"})
    locations["middle"] = None
    rules.observe(2.0, locations, moving={"middle"})
    assert rules.snapshot()["violations"][0]["reason"] == "multiple_disks_moved"


def test_released_table_storage_cannot_be_used_as_a_fourth_column():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    locations["small"] = None
    rules.observe(1.0, locations, moving={"small"})
    rules.observe(2.0, locations, off_pegs={"small"})
    assert rules.snapshot()["violations"][0]["reason"] == "released_outside_columns"


def test_repositioning_a_column_cannot_replace_moving_the_disks():
    rules = game()
    rules.observe(1.0, dict.fromkeys(rules.rings, "a"), moved_pegs={"b"})
    assert rules.snapshot()["violations"][0]["reason"] == "column_moved"


def test_returning_a_disk_to_its_source_is_a_legal_noop_and_snapshots_are_independent():
    rules = game()
    locations = dict.fromkeys(rules.rings, "a")
    original = deepcopy(locations)
    observed_move(rules, locations, "small", "a", 1.0)
    snapshot = rules.snapshot()
    assert snapshot["legal"] and not snapshot["complete"] and not snapshot["moves"]
    assert locations == original
    snapshot["stacks"]["a"].clear()
    assert rules.snapshot()["stacks"]["a"] == ["large", "middle", "small"]
