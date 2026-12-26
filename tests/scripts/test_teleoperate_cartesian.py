"""Keyboard Cartesian teleop acts on the keys pressed now, not on a backlog of autorepeat."""

import os
import sys

import pytest

from examples.nexarm.teleoperate_cartesian import RawTerminal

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
        (b"d" * 100, ["d"]),
        (b"d" * 100 + b"a", ["a"]),  # a reversal takes no more steps the old way
        (b"ddwa", ["w", "a"]),
        (b"ddg", ["d", "g"]),  # distinct keys all act, one per tick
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
