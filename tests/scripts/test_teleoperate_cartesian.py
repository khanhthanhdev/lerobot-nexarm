"""Keyboard Cartesian teleop acts on the keys pressed now, not on a backlog of autorepeat."""

import os
import sys
import time

import pytest

from examples.nexarm.teleoperate_cartesian import BRIDGE_S, RawTerminal

pty = pytest.importorskip("pty")


@pytest.fixture
def keyboard(monkeypatch):
    """The terminal under test and a function that types into it."""
    master, slave = pty.openpty()
    with os.fdopen(slave) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        with RawTerminal() as term:
            yield term, lambda data: os.write(master, data)
    os.close(master)


def read_ticks(term):
    """One key per tick until the terminal has nothing left."""
    keys = []
    while (key := term.read_key(timeout_s=0.01)) is not None:
        keys.append(key)
    return keys


@pytest.mark.parametrize(
    ("typed", "acted"),
    [
        (b"d" * 100 + b"a", ["a"]),  # a reversal takes no more steps the old way
        (b"ddwa", ["w", "a"]),
        (b"ddg", ["d", "g"]),  # distinct keys all act, one per tick
        (b"ddd", ["d", "d", "d"]),  # a clump from a slow link never gives more steps than keys
        (b"gwDdd", ["g", "w", "d", "d", "d"]),
        (b"ggg", ["g"]),  # only motion keys repeat, not toggles, step sizes or home
        (b"   ", [" "]),
        (b"333", ["3"]),
        (b"hhh", ["h"]),
        (b"ddd\x1b[A", ["d"]),  # any other key ends the motion, also one without a function
        (b"ddd\x1b", ["d"]),
        (b"gdg", ["g", "d", "g"]),
        (b"dDgqdd", ["q"]),
        (b"\x1b[A\x1b[1;5D\x1bOC\x1b[3~\x1b[[Aw", ["w"]),  # arrow and function keys are not letters
        ("đưw".encode(), ["w"]),
    ],
)
def test_backlog_is_reduced_to_the_distinct_keys(keyboard, typed, acted):
    term, type_keys = keyboard
    type_keys(typed)
    assert read_ticks(term) == acted


def test_quit_jumps_the_queue(keyboard):
    term, type_keys = keyboard
    type_keys(b"wdg")
    assert term.read_key() == "w"
    type_keys(b"q")
    assert term.read_key() == "q"


def test_arrow_key_split_over_two_reads_is_not_a_letter(keyboard):
    term, type_keys = keyboard
    type_keys(b"d\x1b[")
    assert term.read_key() == "d"
    type_keys(b"Aw")
    assert term.read_key() == "w"


def test_lone_escape_does_not_swallow_the_next_key(keyboard):
    term, type_keys = keyboard
    type_keys(b"\x1b")
    assert [term.read_key(timeout_s=0.01) for _ in range(2)] == [None, None]
    type_keys(b"O")
    assert read_ticks(term) == ["o"]


@pytest.mark.parametrize(
    ("typed", "acted"),
    [(b"a", ["a"]), (b"q", ["q"]), (b"g", ["g"]), (b"x", ["x"]), (b"\x1b[A", []), (b"dd", ["d", "d"])],
)
def test_new_input_replaces_the_rest_of_a_clump(keyboard, typed, acted):
    term, type_keys = keyboard
    type_keys(b"d" * 6)
    assert [term.read_key(), term.read_key()] == ["d", "d"]
    type_keys(typed)
    assert read_ticks(term) == acted


def test_clump_moves_the_arm_for_a_bounded_time(keyboard, monkeypatch):
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    term, type_keys = keyboard
    type_keys(b"d" * 100)
    steps = 0
    while term.read_key(timeout_s=0.01) is not None:
        steps += 1
        now += 0.3 * BRIDGE_S
    assert steps == 4


def test_clump_split_over_two_reads_still_repeats(keyboard):
    term, type_keys = keyboard
    type_keys(b"d")
    assert term.read_key() == "d"
    type_keys(b"ddd")
    assert read_ticks(term) == ["d", "d", "d"]


def test_smooth_autorepeat_stops_with_the_last_key(keyboard):
    term, type_keys = keyboard
    for _ in range(5):  # every tick finds keys, so there is no gap to bridge
        type_keys(b"dd")
        assert term.read_key() == "d"
    assert read_ticks(term) == []
