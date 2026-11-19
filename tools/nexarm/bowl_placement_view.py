#!/usr/bin/env python

"""Live top-camera view for placing the stack-bowls bowls where the demonstrations put them.

The tool draws the three bowl spots of the real stack-bowls demonstrations on the RealSense top camera,
finds the red, blue and black bowls by colour and shows how far each sits from its spot. A bowl is green
within 25 px (the median offset in the demos), yellow within 67 px (90 % of the demos) and red farther out.
"READY" appears when all three are green.

The spots are the mean bowl centres in the first top frame of the 164 real episodes of
``thanhkt/nexarm_stack_bowls_sim_real`` (episodes 0-163), at 640 x 480. They only hold while the top camera
stays where it was during recording. Layouts, most common first (episodes):

- ``main`` (94): black at the top spot, blue at the left spot (nearest the arm), red at the bottom spot
- ``red-left`` (17): black top, red left, blue bottom
- ``black-bottom`` (15): red top, blue left, black bottom

The view opens in a Rerun viewer (LeRobot installs the headless OpenCV, which cannot open windows), and the
terminal prints each bowl's status whenever it changes. Ctrl-C quits.

Examples:
    uv run python tools/nexarm/bowl_placement_view.py
    uv run python tools/nexarm/bowl_placement_view.py --layout red-left --top-cam 123456789012
    uv run python tools/nexarm/bowl_placement_view.py --image frame.png   # check a saved top frame
    uv run python tools/nexarm/bowl_placement_view.py --save outputs/rerun/placement.rrd  # no viewer
"""

from __future__ import annotations

import argparse
import itertools
import signal
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from lerobot_robot_nexarm.camera_config import TOP_CAM_AUTO, find_realsense_serial

WIDTH, HEIGHT = 640, 480
SPOTS = {"top": (299, 202), "left": (206, 280), "bottom": (306, 354)}
LAYOUTS = {
    "main": {"black": "top", "blue": "left", "red": "bottom"},
    "red-left": {"black": "top", "red": "left", "blue": "bottom"},
    "black-bottom": {"red": "top", "blue": "left", "black": "bottom"},
}
BOWL_RADIUS = 52
GOOD_PX, OK_PX = 25.0, 67.0
# Table area of the top view: leaves out the arm base on the left and the frame at the bottom.
TABLE_ROI = (130, 10, 630, 430)  # x0, y0, x1, y1
MIN_BOWL_AREA = 2500
DRAW_BGR = {"red": (40, 40, 220), "blue": (200, 90, 20), "black": (40, 40, 40)}
STATUS_BGR = {"good": (60, 180, 60), "ok": (0, 200, 230), "far": (40, 40, 230), "missing": (40, 40, 230)}


def detect_bowls(bgr: np.ndarray) -> dict[str, tuple[float, float]]:
    """Centre (x, y) of the largest red, blue and black blob on the table in a BGR top frame."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    roi = np.zeros(h.shape, bool)
    x0, y0, x1, y1 = TABLE_ROI
    roi[y0:y1, x0:x1] = True
    masks = {
        "red": ((h < 10) | (h > 170)) & (s > 110) & (v > 70),
        "blue": (h > 95) & (h < 130) & (s > 110) & (v > 50),
        "black": v < 75,
    }
    found = {}
    for name, mask in masks.items():
        blob = cv2.morphologyEx(
            (mask & roi).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)
        )
        count, _, stats, centres = cv2.connectedComponentsWithStats(blob)
        if count < 2:
            continue
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[largest, cv2.CC_STAT_AREA] >= MIN_BOWL_AREA:
            found[name] = (float(centres[largest][0]), float(centres[largest][1]))
    return found


def placement(found: dict[str, tuple[float, float]], layout: str) -> dict[str, tuple[str, float | None]]:
    """Status (``good``, ``ok``, ``far`` or ``missing``) and distance in px of each bowl from its spot."""
    result: dict[str, tuple[str, float | None]] = {}
    for bowl, spot in LAYOUTS[layout].items():
        if bowl not in found:
            result[bowl] = ("missing", None)
            continue
        distance = float(np.hypot(found[bowl][0] - SPOTS[spot][0], found[bowl][1] - SPOTS[spot][1]))
        result[bowl] = ("good" if distance <= GOOD_PX else "ok" if distance <= OK_PX else "far", distance)
    return result


def draw(bgr: np.ndarray, layout: str) -> tuple[np.ndarray, bool]:
    """The frame with the spots, the detected bowls and their offsets drawn on it, and whether all are good."""
    found = detect_bowls(bgr)
    status = placement(found, layout)
    view = bgr.copy()
    for bowl, spot in LAYOUTS[layout].items():
        centre = SPOTS[spot]
        cv2.circle(view, centre, BOWL_RADIUS, DRAW_BGR[bowl], 2, cv2.LINE_AA)
        cv2.circle(view, centre, int(GOOD_PX), DRAW_BGR[bowl], 1, cv2.LINE_AA)
        cv2.drawMarker(view, centre, DRAW_BGR[bowl], cv2.MARKER_CROSS, 14, 2)
        if bowl in found:
            at = (int(found[bowl][0]), int(found[bowl][1]))
            cv2.line(view, centre, at, DRAW_BGR[bowl], 2, cv2.LINE_AA)
            cv2.circle(view, at, 8, STATUS_BGR[status[bowl][0]], -1, cv2.LINE_AA)
            cv2.circle(view, at, 8, (255, 255, 255), 2, cv2.LINE_AA)
    ready = all(state == "good" for state, _ in status.values())
    lines = [f"layout: {layout}  (--layout to change)"]
    for bowl, (state, distance) in status.items():
        lines.append(f"{bowl:5s} {'not found' if distance is None else f'{distance:3.0f} px'}  {state}")
    lines.append("READY" if ready else "move the bowls onto their circles")
    for i, text in enumerate(lines):
        y = 22 + 22 * i
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
        colour = (60, 180, 60) if text == "READY" else (20, 20, 20)
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    return view, ready


def open_top_camera(serial: str):
    from lerobot.cameras.configs import ColorMode
    from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig

    camera = RealSenseCamera(
        RealSenseCameraConfig(
            serial_number_or_name=serial,
            width=WIDTH,
            height=HEIGHT,
            fps=30,
            use_depth=False,
            color_mode=ColorMode.BGR,
        )
    )
    camera.connect()
    return camera


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--layout", choices=list(LAYOUTS), default="main")
    parser.add_argument("--top-cam", default=TOP_CAM_AUTO, help="RealSense serial (default: the only one)")
    parser.add_argument("--image", type=Path, help="Check a saved top frame instead of the live camera")
    parser.add_argument("--output", type=Path, help="With --image: write the annotated frame here")
    parser.add_argument("--save", type=Path, help="Write the live view to this .rrd file instead of a viewer")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"Cannot read {args.image}")
        if frame.shape[:2] != (HEIGHT, WIDTH):
            raise SystemExit(
                f"The spots are for {WIDTH}x{HEIGHT} top frames; {args.image} is {frame.shape[1]}x{frame.shape[0]}"
            )
        view, ready = draw(frame, args.layout)
        for bowl, (state, distance) in placement(detect_bowls(frame), args.layout).items():
            print(f"{bowl}: {state}" + ("" if distance is None else f" ({distance:.0f} px)"))
        print("READY" if ready else "not ready")
        if args.output:
            cv2.imwrite(str(args.output), view)
        return

    import rerun as rr

    rr.init("nexarm_bowl_placement")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(args.save))
    else:
        rr.spawn(memory_limit="10%")
    camera = open_top_camera(find_realsense_serial(args.top_cam))
    last: tuple[str, ...] | None = None
    print(f"Layout {args.layout}: move each bowl onto its circle in the viewer. Ctrl-C quits.")
    try:
        for frame_index in itertools.count():
            frame = camera.read()
            view, ready = draw(frame, args.layout)
            rr.set_time("frame", sequence=frame_index)
            rr.log("top_camera", rr.Image(view, color_model="BGR").compress(jpeg_quality=85))
            status = placement(detect_bowls(frame), args.layout)
            summary = ", ".join(
                f"{bowl} {state}" + ("" if distance is None else f" {distance:.0f} px")
                for bowl, (state, distance) in status.items()
            )
            states = tuple(state for state, _ in status.values())
            if states != last:  # print when a bowl changes zone, not on every pixel of motion
                print(("READY: " if ready else "") + summary)
            last = states
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        # uv forwards Ctrl-C, so a second SIGINT can land while the RealSense pipeline stops.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        camera.disconnect()


if __name__ == "__main__":
    main()
