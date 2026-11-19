"""Bowl detection and placement status of the stack-bowls placement view, on synthetic top frames."""

import cv2
import numpy as np

from tools.nexarm import bowl_placement_view as view

BOWL_BGR = {"red": (40, 40, 200), "blue": (200, 100, 20), "black": (35, 35, 35)}


def top_frame(centres: dict[str, tuple[int, int]]) -> np.ndarray:
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:] = (120, 170, 210)  # wood-coloured table
    frame[120:280, 0:125] = (25, 25, 25)  # the black arm base, larger than a bowl, left of the table
    for bowl, centre in centres.items():
        cv2.circle(frame, centre, view.BOWL_RADIUS, BOWL_BGR[bowl], -1)
    return frame


def test_detects_each_bowl_and_grades_its_offset():
    spots = {bowl: view.SPOTS[spot] for bowl, spot in view.LAYOUTS["main"].items()}
    placed = {
        "black": spots["black"],
        "blue": (spots["blue"][0] + 12, spots["blue"][1] - 16),  # 20 px off
        "red": (spots["red"][0] + 40, spots["red"][1] + 30),  # 50 px off
    }
    found = view.detect_bowls(top_frame(placed))
    for bowl, centre in placed.items():
        assert np.hypot(found[bowl][0] - centre[0], found[bowl][1] - centre[1]) < 2, bowl

    status = view.placement(found, "main")
    assert {bowl: state for bowl, (state, _) in status.items()} == {
        "black": "good",
        "blue": "good",
        "red": "ok",
    }
    assert abs(status["red"][1] - 50) < 2
    # The same bowls are far off in a layout that swaps red and blue.
    assert view.placement(found, "red-left")["red"][0] == "far"
    _, ready = view.draw(top_frame(placed), "main")
    assert not ready


def test_ready_only_when_every_bowl_is_on_its_spot():
    on_spots = {bowl: view.SPOTS[spot] for bowl, spot in view.LAYOUTS["main"].items()}
    assert view.draw(top_frame(on_spots), "main")[1]
    without_black = {bowl: centre for bowl, centre in on_spots.items() if bowl != "black"}
    assert view.placement(view.detect_bowls(top_frame(without_black)), "main")["black"] == ("missing", None)
    assert not view.draw(top_frame(without_black), "main")[1]
