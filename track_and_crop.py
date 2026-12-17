"""Click-select and name players, track with YOLO + BoT-SORT ReID, write padded crops.

Does not save a full-frame tracking overlay. Only the final crop clips are written
under vbPracticeFilm/tracked/ for use as processVideo inputs.

After the video is chosen, you can limit tracking to a start and end time.
Press Enter at both prompts to use the whole video. In the selection window,
a/d or the left and right arrow keys step one frame, and w/s or the up and down arrow keys jump one second.

Every crop video gets a JSON file with the same name. For each source frame it holds the crop
window in source-video pixels and where that window sits on the output canvas (scale + letterbox
offset), so landmarks found on the crop can be mapped back to the original video.

Run with no arguments for the interactive prompts. For repeatable tests, give everything on the
command line instead (a tap point replaces the click), e.g.:
    python3 track_and_crop.py --video vbPracticeFilm/1213.mp4 --start-frame 8965 --end-frame 9114 \
        --tap 1870,680 --name repB --identity keep_id --crop feet15
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from utils import (
    PROJECT_ROOT,
    build_media_filename,
    prompt_for_video,
    sanitize_filename_component,
    unique_filename_component,
)

YOLO_DETECT_WEIGHTS = "yolo11s.pt"
YOLO_IMGSZ = 1280
TRACKER_CONFIG = PROJECT_ROOT / "botsort_reid.yaml"
PERSON_CLASS_ID = 0
REID_RECONNECT_SIMILARITY = 0.55
REID_AMBIGUITY_MARGIN = 0.03
APPEARANCE_SAMPLE_INTERVAL = 15
# "keep_id" identity rule: when the athlete's track is lost, only people near
# where they were last seen, and of similar box height, may be re-acquired.
# Search radius, in multiples of the athlete's last box height, measured
# between box centers. It grows the longer the athlete has been missing.
REACQUIRE_RADIUS_BASE = 0.75
REACQUIRE_RADIUS_PER_SECOND = 1.5
REACQUIRE_RADIUS_MAX = 4.0
# Allowed candidate box height relative to the athlete's last box height.
# Loose because a crouch or a jump changes the box height a lot.
REACQUIRE_HEIGHT_RATIO = (0.6, 1.6)
BBOX_PAD = 0.30
# "feet15" crop window: height = FEET_CROP_HEIGHT x the athlete's standing height, with its
# bottom edge FEET_CROP_MARGIN x standing height below the feet. The width follows the output
# canvas shape, so the crop fills the canvas with no letterbox bars unless it hits a frame edge.
# Standing height = median box height over the last STANDING_HEIGHT_SECONDS of found frames,
# which a short jump or crouch barely moves.
FEET_CROP_HEIGHT = 1.5
FEET_CROP_MARGIN = 0.05
STANDING_HEIGHT_SECONDS = 3.0
EMA_ALPHA = 0.35
OUTPUT_SIZE = (480, 640)  # width, height of the canvas; the crop is fitted inside it
TRACKED_DIR = PROJECT_ROOT / "vbPracticeFilm" / "tracked"
# ASCII only. OpenCV's Qt backend looks this name up with QLatin1String,
# so a non-Latin-1 character makes setMouseCallback fail.
WINDOW_NAME = "track_and_crop"
# Full key codes from waitKeyEx. Checked before the low byte, because the
# low byte of an X11 left arrow is the same as 'q'.
_KEY_LEFT = {65361, 16777234, 2424832}
_KEY_RIGHT = {65363, 16777236, 2555904}
_KEY_UP = {65362, 16777235}
_KEY_DOWN = {65364, 16777237}
_KEY_ENTER = {13, 10, 16777220, 16777221}

ENROLLMENT_POLICIES = {
    "selected_frame": ("selected frame only", "enroll_frame"),
    "first_second": ("first 1 second", "enroll_1s"),
    "first_three_seconds": ("first 3 seconds", "enroll_3s"),
    "until_first_loss": ("until the initial track is first lost", "enroll_until_lost"),
}

IDENTITY_MODES = {
    "appearance_every_frame": (
        "choose the athlete by appearance on every frame (original)",
        "reid_every_frame",
    ),
    "keep_id": (
        "keep the athlete's track ID while visible; use appearance only to "
        "re-acquire someone near the last position and of similar size",
        "keep_id",
    ),
}


CROP_MODES = {
    "pad30": ("athlete box + 30% padding (original)", "pad30"),
    "feet15": ("1.5 x standing height, anchored at the feet", "feet15"),
    "feet15_fit": (
        "1.5 x standing height at the feet, grown/shifted to always contain the athlete's box",
        "feet15fit",
    ),
}
# Default crop window: feet15_fit had the best framing and pose accuracy in tracking Test 3
# (evaluation/tracking/TRACKING_LOG.md).
DEFAULT_CROP_MODE = "feet15_fit"
# feet15_fit: margin kept around the athlete's current raw box, as a share of its height.
FIT_MARGIN = 0.05


@dataclass
class Selection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    player_slug: str
    track_id: int | None = None
    # Retained for the whole run, even after BoT-SORT deletes a stale track.
    appearance_bank: list[np.ndarray] = field(default_factory=list, repr=False)
    last_appearance_frame: int = 0
    last_seen_frame: int | None = None
    last_box: tuple[float, float, float, float] | None = None  # raw box when last seen
    original_track_id: int | None = None
    enrollment_started: bool = False
    enrollment_complete: bool = False


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int]:
    x1_i = int(max(0, min(width - 1, round(x1))))
    y1_i = int(max(0, min(height - 1, round(y1))))
    x2_i = int(max(0, min(width, round(x2))))
    y2_i = int(max(0, min(height, round(y2))))
    if x2_i <= x1_i:
        x2_i = min(width, x1_i + 1)
    if y2_i <= y1_i:
        y2_i = min(height, y1_i + 1)
    return x1_i, y1_i, x2_i, y2_i


def _pad_box(
    box: tuple[float, float, float, float], width: int, height: int, pad: float = BBOX_PAD
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = (x2 - x1) * (1.0 + pad), (y2 - y1) * (1.0 + pad)
    return _clamp_box(cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0, width, height)


def _letterbox(
    crop: np.ndarray, size: tuple[int, int] = OUTPUT_SIZE
) -> tuple[np.ndarray, dict | None]:
    """Scale `crop` uniformly so it fits inside `size`, centered on black.

    Also returns where it was placed: {"offset_xy", "fitted_wh", "scale_xy"}, so a point
    (u, v) on the canvas maps back to crop pixel ((u - offset_x) / scale_x, (v - offset_y) / scale_y).
    """
    canvas_w, canvas_h = size
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    crop_h, crop_w = crop.shape[:2]
    if crop_w <= 0 or crop_h <= 0:
        return canvas, None
    scale = min(canvas_w / crop_w, canvas_h / crop_h)
    fitted_w = max(1, min(canvas_w, int(round(crop_w * scale))))
    fitted_h = max(1, min(canvas_h, int(round(crop_h * scale))))
    fitted = cv2.resize(crop, (fitted_w, fitted_h), interpolation=cv2.INTER_LINEAR)
    x = (canvas_w - fitted_w) // 2
    y = (canvas_h - fitted_h) // 2
    canvas[y : y + fitted_h, x : x + fitted_w] = fitted
    # cv2.resize maps the crop's full width onto fitted_w pixels, so the exact
    # per-axis scale is fitted / original (it can differ from `scale` by rounding).
    placement = {
        "offset_xy": [x, y],
        "fitted_wh": [fitted_w, fitted_h],
        "scale_xy": [fitted_w / crop_w, fitted_h / crop_h],
    }
    return canvas, placement


def _feet_anchored_box(
    smoothed: tuple[float, float, float, float],
    standing_height: float,
    width: int,
    height: int,
    canvas_size: tuple[int, int] = OUTPUT_SIZE,
    contain: tuple[float, float, float, float] | None = None,
) -> tuple[int, int, int, int]:
    """Crop window FEET_CROP_HEIGHT x standing height tall, bottom just below the feet.

    Centered on the box horizontally, shaped like the canvas, and shifted (not shrunk) to
    stay inside the frame, so the athlete's scale on the canvas stays steady.
    With `contain` (the athlete's raw box), the window first grows if it is smaller than that
    box plus FIT_MARGIN, then shifts so the box fits: smoothing lag and a stale standing height
    can then no longer cut off the head, raised arm or feet.
    """
    x1, _y1, x2, y2 = smoothed
    aspect = canvas_size[0] / canvas_size[1]
    crop_h = FEET_CROP_HEIGHT * standing_height
    if contain is not None:
        cx1, cy1, cx2, cy2 = contain
        m = FIT_MARGIN * (cy2 - cy1)
        crop_h = max(crop_h, (cy2 - cy1) + 2 * m, ((cx2 - cx1) + 2 * m) / aspect)
    crop_w = crop_h * aspect
    bottom = y2 + FEET_CROP_MARGIN * standing_height
    top = bottom - crop_h
    left = (x1 + x2) / 2.0 - crop_w / 2.0
    right = left + crop_w
    if contain is not None:
        dy = max(0.0, (cy2 + m) - bottom) - max(0.0, top - (cy1 - m))
        dx = max(0.0, (cx2 + m) - right) - max(0.0, left - (cx1 - m))
        top, bottom, left, right = top + dy, bottom + dy, left + dx, right + dx
    if crop_w < width:
        shift = max(0.0, -left) - max(0.0, right - width)
        left, right = left + shift, right + shift
    if crop_h < height:
        shift = max(0.0, -top) - max(0.0, bottom - height)
        top, bottom = top + shift, bottom + shift
    return _clamp_box(left, top, right, bottom, width, height)


def _ema_box(
    prev: tuple[float, float, float, float] | None,
    new: tuple[float, float, float, float],
    alpha: float = EMA_ALPHA,
) -> tuple[float, float, float, float]:
    if prev is None:
        return new
    return tuple(alpha * n + (1.0 - alpha) * p for p, n in zip(prev, new))


def _parse_clock(text: str) -> float:
    """Seconds from `90`, `90.5`, `1:30`, `1:30.5`, or `1:02:15`."""
    parts = text.strip().split(":")
    if not parts or len(parts) > 3:
        raise ValueError(text)
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise ValueError(text) from None
    if any(value < 0 for value in values):
        raise ValueError(text)
    if len(values) == 1:
        return values[0]
    seconds = values[-1]
    minutes = values[-2]
    if minutes >= 60 or seconds >= 60:
        raise ValueError(text)
    total = minutes * 60 + seconds
    if len(values) == 3:
        total += values[0] * 3600
    return total


def _format_clock(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    millis = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    minutes = (total_s // 60) % 60
    hours = total_s // 3600
    if hours:
        text = f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        text = f"{minutes}:{secs:02d}"
    if millis:
        text += f".{millis:03d}".rstrip("0")
    return text


def _time_slug(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    millis = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    minutes = (total_s // 60) % 60
    hours = total_s // 3600
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if hours or minutes:
        parts.append(f"{minutes}m")
    piece = f"{secs}s"
    if millis:
        piece += f"{millis:03d}".rstrip("0")
    parts.append(piece)
    return "".join(parts)


def _read_video_info(video_path: Path) -> tuple[float, int, int, int, float | None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    duration = frame_count / fps if frame_count > 0 and fps > 0 else None
    return fps, width, height, frame_count, duration


def _prompt_time_range(duration_sec: float | None) -> tuple[float, float]:
    """Ask for a clip window in seconds. Blank answers use the whole video."""
    if duration_sec is None:
        print("Video length: unknown")
        end_hint = "end of video"
    else:
        print(f"Video length: {_format_clock(duration_sec)} ({duration_sec:.1f} s)")
        end_hint = _format_clock(duration_sec)
    print("Clip to track. Press Enter at both prompts to use the whole video.")
    print("Times can be seconds (90) or clock time (1:30, 1:02:15).")

    while True:
        try:
            start_raw = input("Start time [0]: ").strip()
            end_raw = input(f"End time [{end_hint}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nTime range cancelled.") from None

        try:
            start = 0.0 if not start_raw else _parse_clock(start_raw)
            if not end_raw:
                if duration_sec is None:
                    return start, float("inf")
                end = duration_sec
            else:
                end = _parse_clock(end_raw)
        except ValueError:
            print("  Could not read that time. Use seconds (90) or clock time (1:30).")
            continue

        if duration_sec is not None and start >= duration_sec:
            print(f"  Start is past the end of the video ({_format_clock(duration_sec)}).")
            continue
        if duration_sec is not None and end > duration_sec + 0.05:
            print(f"  End is past the video; using {_format_clock(duration_sec)}.")
            end = duration_sec
        if end <= start:
            print("  End must be after the start.")
            continue
        return start, end


def _prompt_identity_options() -> tuple[list[str], str, str]:
    print("\nInitial appearance enrollment:")
    policy_keys = list(ENROLLMENT_POLICIES)
    for number, key in enumerate(policy_keys, start=1):
        print(f"  {number}. {ENROLLMENT_POLICIES[key][0]}")
    print("  5. all four (writes four comparison videos)")
    while True:
        try:
            raw = input("Choose enrollment option [2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nIdentity options cancelled.") from None
        if not raw:
            raw = "2"
        if raw in {"1", "2", "3", "4"}:
            policies = [policy_keys[int(raw) - 1]]
            break
        if raw == "5":
            policies = policy_keys
            break
        print("  Choose 1, 2, 3, 4, or 5.")

    print("\nIdentity rule after enrollment:")
    mode_keys = list(IDENTITY_MODES)
    for number, key in enumerate(mode_keys, start=1):
        print(f"  {number}. {IDENTITY_MODES[key][0]}")
    while True:
        try:
            raw = input("Choose identity rule [2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nIdentity options cancelled.") from None
        if not raw:
            raw = "2"
        if raw in {"1", "2"}:
            identity_mode = mode_keys[int(raw) - 1]
            break
        print("  Choose 1 or 2.")

    print("\nWhile the selected player is not confidently identified:")
    print("  1. write black frames")
    print("  2. keep showing the last crop location")
    while True:
        try:
            raw = input("Choose missing-player output [1]: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nIdentity options cancelled.") from None
        if not raw:
            raw = "1"
        if raw == "1":
            return policies, identity_mode, "black"
        if raw == "2":
            return policies, identity_mode, "last_crop"
        print("  Choose 1 or 2.")


def _frame_bounds(
    fps: float, frame_count: int, start_sec: float, end_sec: float
) -> tuple[int, int | None]:
    """Inclusive 1-based frame numbers whose timestamps fall in [start_sec, end_sec]."""
    start_frame = int(start_sec * fps) + 1
    if end_sec == float("inf"):
        end_frame = frame_count if frame_count > 0 else None
    else:
        end_frame = int(end_sec * fps) + 1
    if frame_count > 0:
        start_frame = min(max(1, start_frame), frame_count)
        if end_frame is None:
            end_frame = frame_count
        else:
            end_frame = min(max(start_frame, end_frame), frame_count)
    return start_frame, end_frame


def _seek_to_frame(cap: cv2.VideoCapture, start_frame: int) -> None:
    """Position `cap` so the next read is the 1-based `start_frame`."""
    if start_frame <= 1:
        return
    target = start_frame - 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == target:
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for _ in range(target):
        if not cap.grab():
            break


def _detect_people(model: YOLO, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
    results = model.predict(frame, classes=[PERSON_CLASS_ID], verbose=False, imgsz=YOLO_IMGSZ)
    boxes = []
    result = results[0]
    if result.boxes is None:
        return boxes
    for box in result.boxes.xyxy.cpu().numpy():
        boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
    return boxes


def _selection_delta(key: int, fps: float) -> int | None:
    """How many frames a selection-window key moves, or None if it is not a move key."""
    second = max(1, int(round(fps)))
    if key in _KEY_LEFT:
        return -1
    if key in _KEY_RIGHT:
        return 1
    if key in _KEY_UP:
        return -second
    if key in _KEY_DOWN:
        return second
    low = key & 0xFF
    if low in (ord("a"), ord(",")):
        return -1
    if low in (ord("d"), ord(".")):
        return 1
    # This Qt build reports letter keys as lowercase, so the 1-second jump
    # cannot be Shift+A / Shift+D.
    if low in (ord("w"), ord("[")):
        return -second
    if low in (ord("s"), ord("]")):
        return second
    return None


def _draw_selection(
    frame: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    selected: set[int],
    header: str,
) -> np.ndarray:
    canvas = frame.copy()
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        color = (0, 220, 0) if index in selected else (0, 165, 255)
        thickness = 3 if index in selected else 2
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        label = f"#{index + 1}" + (" SELECTED" if index in selected else "")
        cv2.putText(
            canvas,
            label,
            (int(x1), max(20, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    lines = [
        header,
        "a/d frame | w/s 1s | click toggle | Enter confirm | c clear | q quit",
    ]
    y = 8
    for line in lines:
        (text_width, text_height), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(canvas, (8, y), (16 + text_width, y + text_height + 10), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            line,
            (12, y + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += text_height + 14
    return canvas


class _ClipFrames:
    """Read 1-based frames, decoding forward in order and seeking otherwise."""

    def __init__(self, cap: cv2.VideoCapture, start_frame: int, end_frame: int | None):
        self.cap = cap
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.pos: int | None = None

    def get(self, frame_index: int) -> np.ndarray | None:
        if frame_index < self.start_frame:
            return None
        if self.end_frame is not None and frame_index > self.end_frame:
            return None
        if self.pos is None or frame_index != self.pos + 1:
            _seek_to_frame(self.cap, frame_index)
        ok, frame = self.cap.read()
        if not ok:
            self.pos = None
            return None
        self.pos = frame_index
        return frame


def _browse_and_select(
    model: YOLO,
    video_path: Path,
    start_frame: int,
    end_frame: int | None,
    fps: float,
) -> tuple[list[tuple[float, float, float, float]], int]:
    """Show the clip and return the clicked boxes plus the frame they came from."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")
    reader = _ClipFrames(cap, start_frame, end_frame)
    cache: dict[int, tuple[np.ndarray, list[tuple[float, float, float, float]]]] = {}
    state: dict = {"boxes": [], "selected": set()}

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        selected: set[int] = state["selected"]
        for index, (x1, y1, x2, y2) in enumerate(state["boxes"]):
            if x1 <= x <= x2 and y1 <= y <= y2:
                if index in selected:
                    selected.remove(index)
                else:
                    selected.add(index)
                break

    def load(frame_index: int):
        cached = cache.get(frame_index)
        if cached is not None:
            return cached
        frame = reader.get(frame_index)
        if frame is None:
            return None
        boxes = _detect_people(model, frame)
        cache[frame_index] = (frame, boxes)
        if len(cache) > 40:
            cache.pop(next(iter(cache)))
        return cache[frame_index]

    print("Selection window: a/d or left/right moves one frame, w/s or up/down moves one second.")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    frame_index = start_frame
    shown: int | None = None
    view = None
    try:
        while True:
            if shown != frame_index:
                loaded = load(frame_index)
                if loaded is None:
                    print("End of clip.")
                    frame_index = shown if shown is not None else start_frame
                    if shown is None:
                        raise RuntimeError(f"Could not read frame {start_frame} of {video_path.name}")
                    continue
                if state["selected"]:
                    print("Frame changed; selection cleared.")
                    state["selected"].clear()
                view, state["boxes"] = loaded
                shown = frame_index

            clock = _format_clock((shown - 1) / fps) if fps > 0 else "?"
            people = len(state["boxes"])
            header = f"frame {shown}  {clock}  {people} people  {len(state['selected'])} selected"
            canvas = _draw_selection(view, state["boxes"], state["selected"], header)
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKeyEx(30)
            if key == -1:
                continue

            delta = _selection_delta(key, fps)
            if delta is not None:
                target = frame_index + delta
                if target < start_frame:
                    if frame_index == start_frame:
                        print("Start of clip.")
                    target = start_frame
                elif end_frame is not None and target > end_frame:
                    if frame_index == end_frame:
                        print("End of clip.")
                    target = end_frame
                frame_index = target
                continue

            low = key & 0xFF
            if key in _KEY_ENTER or low in (13, 10):
                if state["selected"]:
                    break
                print("Select at least one person box before confirming.")
            elif low in (ord("c"), ord("C")):
                state["selected"].clear()
            elif low in (ord("q"), ord("Q"), 27):
                raise SystemExit("Selection cancelled.")
    finally:
        cv2.destroyWindow(WINDOW_NAME)
        cap.release()

    if shown is None:
        raise RuntimeError(f"Could not read frame {start_frame} of {video_path.name}")
    boxes = state["boxes"]
    chosen = [boxes[i] for i in sorted(state["selected"])]
    return chosen, shown



def _prompt_player_names(count: int) -> list[str]:
    used: set[str] = set()
    slugs: list[str] = []
    for index in range(count):
        while True:
            try:
                raw = input(f"Name for selected player {index + 1}/{count}: ").strip()
            except (EOFError, KeyboardInterrupt):
                raise SystemExit("\nNaming cancelled.") from None
            slug = unique_filename_component(raw, used, max_len=40)
            if slug:
                print(f"  -> filename piece: {slug}")
                slugs.append(slug)
                break
            print("  Name is empty or only unsafe characters. Try again.")
    return slugs


def _xyxy_from_result(result) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Return (track_id, box) pairs from one Ultralytics result."""
    pairs = []
    if result.boxes is None or result.boxes.id is None:
        return pairs
    xyxy = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.cpu().numpy().astype(int)
    for track_id, box in zip(ids, xyxy):
        pairs.append(
            (int(track_id), (float(box[0]), float(box[1]), float(box[2]), float(box[3])))
        )
    return pairs


def _bind_track_ids(
    selections: list[Selection], tracked_boxes: list[tuple[int, tuple[float, float, float, float]]]
) -> None:
    """Assign unset selections to highest-IoU track ids (each id used once)."""
    unmatched = [sel for sel in selections if sel.track_id is None]
    if not unmatched or not tracked_boxes:
        return

    used_ids: set[int] = {sel.track_id for sel in selections if sel.track_id is not None}
    candidates = []
    for sel_index, sel in enumerate(unmatched):
        for track_id, box in tracked_boxes:
            if track_id in used_ids:
                continue
            candidates.append((_box_iou(sel.box, box), sel_index, track_id))
    candidates.sort(reverse=True)

    claimed_sel: set[int] = set()
    for iou, sel_index, track_id in candidates:
        if iou < 0.1:
            break
        if sel_index in claimed_sel or track_id in used_ids:
            continue
        unmatched[sel_index].track_id = track_id
        used_ids.add(track_id)
        claimed_sel.add(sel_index)


def _normalized_feature(feature) -> np.ndarray | None:
    if feature is None:
        return None
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return None
    return vector / norm


def _tracker_reid_features(model: YOLO) -> dict[int, np.ndarray]:
    """Return normalized appearance features for currently active BoT-SORT IDs."""
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None)
    if not trackers:
        return {}
    tracker = trackers[0]
    active: dict[int, np.ndarray] = {}
    for track in getattr(tracker, "tracked_stracks", ()):
        feature = _normalized_feature(getattr(track, "smooth_feat", None))
        if feature is not None:
            active[int(track.track_id)] = feature
    return active


def _remember_appearance(sel: Selection, feature: np.ndarray, frame_number: int) -> None:
    """Add a diverse sample during the trusted initial enrollment window."""
    if (
        sel.appearance_bank
        and frame_number - sel.last_appearance_frame < APPEARANCE_SAMPLE_INTERVAL
    ):
        return
    # Avoid filling the bank with nearly identical consecutive samples.
    if sel.appearance_bank:
        best_similarity = max(float(np.dot(saved, feature)) for saved in sel.appearance_bank)
        if best_similarity >= 0.98:
            sel.last_appearance_frame = frame_number
            return
    sel.appearance_bank.append(feature.copy())
    sel.last_appearance_frame = frame_number


def _appearance_similarity(sel: Selection, feature: np.ndarray) -> float:
    """Score a feature against the frozen profile using its best few views."""
    if not sel.appearance_bank:
        return -1.0
    scores = sorted(
        (float(np.dot(saved, feature)) for saved in sel.appearance_bank),
        reverse=True,
    )
    top_count = min(3, len(scores))
    return float(np.mean(scores[:top_count]))


def _update_enrollment(
    sel: Selection,
    feature: np.ndarray | None,
    visible: bool,
    frame_number: int,
    bind_frame: int,
    fps: float,
    policy: str,
) -> None:
    """Build once from the initial correct track, then permanently freeze it."""
    if sel.original_track_id is None and sel.track_id is not None:
        sel.original_track_id = sel.track_id
    if sel.enrollment_complete or sel.original_track_id is None:
        return

    if not visible or feature is None:
        if sel.enrollment_started:
            sel.enrollment_complete = True
            print(
                f"  Froze {sel.player_slug}'s initial appearance profile at first loss "
                f"({len(sel.appearance_bank)} sample(s))"
            )
        return

    sel.enrollment_started = True
    _remember_appearance(sel, feature, frame_number)
    elapsed_frames = frame_number - bind_frame
    limits = {
        "selected_frame": 0,
        "first_second": max(0, int(round(fps)) - 1),
        "first_three_seconds": max(0, int(round(3 * fps)) - 1),
    }
    limit = limits.get(policy)
    if limit is not None and elapsed_frames >= limit:
        sel.enrollment_complete = True
        print(
            f"  Froze {sel.player_slug}'s initial appearance profile "
            f"({len(sel.appearance_bank)} sample(s), {ENROLLMENT_POLICIES[policy][0]})"
        )


def _match_frozen_identities(
    selections: list[Selection],
    active_features: dict[int, np.ndarray],
) -> dict[int, tuple[int, float]]:
    """Match active IDs to frozen profiles, rejecting weak or ambiguous matches."""
    candidates: list[tuple[float, int, int]] = []
    for sel_index, sel in enumerate(selections):
        if not sel.enrollment_complete or not sel.appearance_bank:
            continue
        scores = []
        for track_id, feature in active_features.items():
            scores.append((_appearance_similarity(sel, feature), track_id))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < REID_RECONNECT_SIMILARITY:
            continue
        if len(scores) > 1 and scores[0][0] - scores[1][0] < REID_AMBIGUITY_MARGIN:
            continue
        candidates.append((scores[0][0], sel_index, scores[0][1]))
    candidates.sort(reverse=True)

    matches: dict[int, tuple[int, float]] = {}
    used_ids: set[int] = set()
    for similarity, sel_index, track_id in candidates:
        if sel_index in matches or track_id in used_ids:
            continue
        matches[sel_index] = (track_id, similarity)
        used_ids.add(track_id)
    return matches


def _box_center_height(
    box: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, y2 - y1)


def _reacquire_near_last(
    sel: Selection,
    id_to_box: dict[int, tuple[float, float, float, float]],
    active_features: dict[int, np.ndarray],
    claimed_ids: set[int],
    frame_number: int,
    fps: float,
) -> tuple[int, float] | None:
    """Pick a lost athlete's new track ID among nearby, similar-sized people.

    Candidates must be within a radius of the athlete's last box center that
    grows with time missing, and have a similar box height. Among those, the
    frozen appearance profile must score at least REID_RECONNECT_SIMILARITY
    and beat the next candidate by REID_AMBIGUITY_MARGIN. Returns
    (track_id, similarity) or None.
    """
    if not sel.enrollment_complete or not sel.appearance_bank:
        return None
    gated: list[tuple[int, np.ndarray]] = []
    if sel.last_box is not None and sel.last_seen_frame is not None:
        last_cx, last_cy, last_h = _box_center_height(sel.last_box)
        seconds_lost = (frame_number - sel.last_seen_frame) / max(fps, 1.0)
        radius = last_h * min(
            REACQUIRE_RADIUS_MAX,
            REACQUIRE_RADIUS_BASE + REACQUIRE_RADIUS_PER_SECOND * seconds_lost,
        )
        low, high = REACQUIRE_HEIGHT_RATIO
        for track_id, box in id_to_box.items():
            if track_id in claimed_ids or track_id not in active_features:
                continue
            cx, cy, h = _box_center_height(box)
            if np.hypot(cx - last_cx, cy - last_cy) > radius:
                continue
            if not (low <= h / last_h <= high):
                continue
            gated.append((track_id, active_features[track_id]))
    else:
        gated = [
            (track_id, feature)
            for track_id, feature in active_features.items()
            if track_id in id_to_box and track_id not in claimed_ids
        ]
    scores = sorted(
        ((_appearance_similarity(sel, feature), track_id) for track_id, feature in gated),
        reverse=True,
    )
    if not scores or scores[0][0] < REID_RECONNECT_SIMILARITY:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < REID_AMBIGUITY_MARGIN:
        return None
    return scores[0][1], scores[0][0]


def _write_crops(
    video_path: Path,
    selections: list[Selection],
    model: YOLO,
    start_frame: int = 1,
    end_frame: int | None = None,
    time_slug: str | None = None,
    bind_frame: int = 1,
    enrollment_policy: str = "first_second",
    missing_output: str = "black",
    identity_mode: str = "keep_id",
    crop_mode: str = DEFAULT_CROP_MODE,
) -> list[Path]:
    """Track the selections and write one crop video + one JSON window file per player."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_stem = sanitize_filename_component(video_path.stem) or "video"
    _seek_to_frame(cap, start_frame)

    TRACKED_DIR.mkdir(parents=True, exist_ok=True)
    writers: dict[str, cv2.VideoWriter] = {}
    output_paths: dict[str, Path] = {}
    last_smooth: dict[str, tuple[float, float, float, float] | None] = {}
    last_crop_box: dict[str, tuple[int, int, int, int] | None] = {}

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    name_parts = [source_stem]
    if time_slug:
        name_parts.append(time_slug)
    name_parts.extend(
        (
            ENROLLMENT_POLICIES[enrollment_policy][1],
            IDENTITY_MODES[identity_mode][1],
            "black" if missing_output == "black" else "hold",
            CROP_MODES[crop_mode][1],
        )
    )
    detector_tag = Path(YOLO_DETECT_WEIGHTS).stem
    imgsz_tag = f"imgsz{YOLO_IMGSZ}"
    for sel in selections:
        filename = build_media_filename(
            *name_parts, sel.player_slug, detector_tag, imgsz_tag
        )
        out_path = TRACKED_DIR / filename
        output_paths[sel.player_slug] = out_path
        writers[sel.player_slug] = cv2.VideoWriter(
            str(out_path), fourcc, fps, OUTPUT_SIZE
        )
        last_smooth[sel.player_slug] = None
        last_crop_box[sel.player_slug] = None
    # Recent raw box heights, for the feet-anchored crop's standing height.
    height_history = {
        sel.player_slug: deque(maxlen=max(1, int(round(STANDING_HEIGHT_SECONDS * fps))))
        for sel in selections
    }
    # Per-frame crop windows, saved as JSON next to each crop video.
    window_frames: dict[str, list[dict]] = {sel.player_slug: [] for sel in selections}
    # Per-player counts for the end-of-run summary.
    stats = {
        sel.player_slug: {"frames": 0, "found": 0, "lost": 0, "switches": 0}
        for sel in selections
    }

    # Boxes were clicked on bind_frame. Matching them earlier can lock onto
    # whoever happens to stand there. A later click only matches for about a
    # second, while those boxes still overlap the person.
    bind_until = None if bind_frame <= start_frame else bind_frame + max(1, int(round(fps)))

    frame_number = start_frame - 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_number += 1
        if end_frame is not None and frame_number > end_frame:
            break

        results = model.track(
            frame,
            persist=True,
            tracker=str(TRACKER_CONFIG),
            classes=[PERSON_CLASS_ID],
            verbose=False,
            imgsz=YOLO_IMGSZ,
        )
        tracked = _xyxy_from_result(results[0])
        id_to_box = {track_id: box for track_id, box in tracked}
        active_features = _tracker_reid_features(model)
        in_bind_window = frame_number >= bind_frame and (
            bind_until is None or frame_number <= bind_until
        )
        if in_bind_window and any(sel.track_id is None for sel in selections):
            _bind_track_ids(selections, tracked)

        trusted_on_freeze: dict[int, int] = {}
        for sel_index, sel in enumerate(selections):
            if sel.original_track_id is None and sel.track_id is not None:
                sel.original_track_id = sel.track_id
            original_id = sel.original_track_id
            original_visible = original_id is not None and original_id in id_to_box
            feature = active_features.get(original_id) if original_id is not None else None
            was_complete = sel.enrollment_complete
            _update_enrollment(
                sel,
                feature,
                original_visible,
                frame_number,
                bind_frame,
                fps,
                enrollment_policy,
            )
            if not was_complete and sel.enrollment_complete and original_visible:
                trusted_on_freeze[sel_index] = original_id

        identity_matches = (
            _match_frozen_identities(selections, active_features)
            if identity_mode == "appearance_every_frame"
            else {}
        )

        for sel_index, sel in enumerate(selections):
            slug = sel.player_slug
            writer = writers[slug]
            previous_id = sel.track_id
            if sel.enrollment_complete and identity_mode == "keep_id":
                similarity = None
                if sel.track_id is not None and sel.track_id in id_to_box:
                    # Trust the tracker while it still follows the athlete.
                    accepted_id = sel.track_id
                else:
                    claimed = {
                        other.track_id
                        for other in selections
                        if other is not sel
                        and other.track_id is not None
                        and other.track_id in id_to_box
                    }
                    match = _reacquire_near_last(
                        sel, id_to_box, active_features, claimed, frame_number, fps
                    )
                    accepted_id = match[0] if match is not None else None
                    similarity = match[1] if match is not None else None
            elif sel.enrollment_complete:
                match = identity_matches.get(sel_index)
                accepted_id = match[0] if match is not None else None
                similarity = match[1] if match is not None else None
                if sel_index in trusted_on_freeze:
                    accepted_id = trusted_on_freeze[sel_index]
                    similarity = 1.0
            else:
                accepted_id = (
                    sel.track_id
                    if sel.track_id is not None and sel.track_id in id_to_box
                    else None
                )
                similarity = None

            if accepted_id is not None and accepted_id != previous_id:
                sim_text = f"{similarity:.2f}" if similarity is not None else "n/a"
                print(
                    f"  frame {frame_number}: ReID reconnected {sel.player_slug}: "
                    f"id{previous_id} -> id{accepted_id} "
                    f"(initial-profile similarity {sim_text})"
                )
                if previous_id is not None:
                    stats[slug]["switches"] += 1
                sel.track_id = accepted_id
                # Do not interpolate from the stale pre-disappearance location.
                last_smooth[slug] = None
                last_crop_box[slug] = None
            box = id_to_box.get(accepted_id) if accepted_id is not None else None
            if frame_number >= bind_frame:
                stats[slug]["frames"] += 1
                stats[slug]["found" if box is not None else "lost"] += 1
            if box is not None:
                sel.last_seen_frame = frame_number
                sel.last_box = box
                smoothed = _ema_box(last_smooth[slug], box)
                last_smooth[slug] = smoothed
                height_history[slug].append(box[3] - box[1])
                if crop_mode in ("feet15", "feet15_fit"):
                    standing = float(np.median(height_history[slug]))
                    crop_box = _feet_anchored_box(
                        smoothed, standing, width, height,
                        contain=box if crop_mode == "feet15_fit" else None,
                    )
                else:
                    crop_box = _pad_box(smoothed, width, height)
                last_crop_box[slug] = crop_box
                status = "found"
            else:
                crop_box = (
                    last_crop_box[slug] if missing_output == "last_crop" else None
                )
                if sel.track_id is None:
                    status = "not_bound"  # before the clicked player is matched to a track
                else:
                    status = "held" if crop_box is not None else "lost"

            record = {
                "frame_number": frame_number,
                "crop_frame_index": frame_number - start_frame,
                "timestamp_ms": round((frame_number - 1) * 1000.0 / fps, 3),
                "status": status,
                "track_id": accepted_id,
                "athlete_xyxy": [round(v, 1) for v in box] if box is not None else None,
                "crop_xyxy": None,
                "offset_xy": None,
                "fitted_wh": None,
                "scale_xy": None,
            }
            window_frames[slug].append(record)

            crop = None
            if crop_box is not None:
                x1, y1, x2, y2 = crop_box
                crop = frame[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                # No crop for this player; write a black frame to keep timelines aligned.
                if record["status"] in ("found", "held"):
                    record["status"] = "lost"
                writer.write(np.zeros((OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3), dtype=np.uint8))
                continue
            canvas, placement = _letterbox(crop)
            record["crop_xyxy"] = list(crop_box)
            record.update(placement)
            writer.write(canvas)

        if frame_number % 100 == 0:
            bound = ", ".join(
                (
                    f"{sel.player_slug}->id{sel.track_id}"
                    if sel.track_id is not None and sel.last_seen_frame == frame_number
                    else (
                        f"{sel.player_slug}->id{sel.track_id} "
                        f"(missing {frame_number - sel.last_seen_frame}f)"
                        if sel.track_id is not None and sel.last_seen_frame is not None
                        else f"{sel.player_slug}->?"
                    )
                )
                for sel in selections
            )
            print(f"  frame {frame_number}: {bound}")

    cap.release()
    for writer in writers.values():
        writer.release()

    for sel in selections:
        slug = sel.player_slug
        json_path = output_paths[slug].with_suffix(".json")
        payload = {
            "video": _display_path(video_path),
            "video_id": video_path.name,
            "fps": fps,
            "width": width,
            "height": height,
            "start_frame": start_frame,
            # last frame written (frame_number has already moved one past it when the loop stops)
            "end_frame": window_frames[slug][-1]["frame_number"] if window_frames[slug] else start_frame - 1,
            "crop_video": output_paths[slug].name,
            "output_wh": list(OUTPUT_SIZE),
            "player": slug,
            "settings": {
                "detector": YOLO_DETECT_WEIGHTS,
                "imgsz": YOLO_IMGSZ,
                "tracker": TRACKER_CONFIG.name,
                "enrollment": enrollment_policy,
                "identity_mode": identity_mode,
                "missing_output": missing_output,
                "crop_mode": crop_mode,
                "bind_frame": bind_frame,
            },
            "mapping": (
                "Crop video frame k (0-based) is source frame start_frame + k (1-based). "
                "For a point (u, v) in crop-video pixels, e.g. u = landmark.x * output_wh[0]: "
                "source_x = crop_xyxy[0] + (u - offset_xy[0]) / scale_xy[0], "
                "source_y = crop_xyxy[1] + (v - offset_xy[1]) / scale_xy[1]. "
                "crop_xyxy is null on black frames (athlete not found). "
                "athlete_xyxy is the tracker's raw box in source pixels."
            ),
            "frames": window_frames[slug],
        }
        json_path.write_text(json.dumps(payload, separators=(",", ":")))
        print(f"Saved crop windows to {json_path}")

    unbound = [sel.player_slug for sel in selections if sel.track_id is None]
    if unbound:
        print(
            "Warning: never matched a BoT-SORT id for: "
            + ", ".join(unbound)
            + ". Crops may be empty/black."
        )
    else:
        for sel in selections:
            print(f"Bound {sel.player_slug} to track id {sel.track_id}")
    for sel in selections:
        counts = stats[sel.player_slug]
        print(
            f"Summary {sel.player_slug} ({IDENTITY_MODES[identity_mode][1]}): "
            f"found on {counts['found']}/{counts['frames']} frames, "
            f"lost on {counts['lost']}, track-ID switches {counts['switches']}"
        )

    return [output_paths[sel.player_slug] for sel in selections]


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _prompt_crop_mode() -> str:
    print("\nCrop window:")
    keys = list(CROP_MODES)
    default = str(keys.index(DEFAULT_CROP_MODE) + 1)
    for number, key in enumerate(keys, start=1):
        print(f"  {number}. {CROP_MODES[key][0]}")
    while True:
        try:
            raw = input(f"Choose crop window [{default}]: ").strip() or default
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nCrop option cancelled.") from None
        if raw in {str(n) for n in range(1, len(keys) + 1)}:
            return keys[int(raw) - 1]
        print(f"  Choose 1-{len(keys)}.")


def _box_at_tap(
    boxes: list[tuple[float, float, float, float]], x: float, y: float
) -> tuple[float, float, float, float] | None:
    """The detected box under a tap; if boxes overlap there, the one whose center is nearest."""
    hits = [b for b in boxes if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    if not hits:
        return None
    return min(hits, key=lambda b: np.hypot((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Track one athlete and write a crop video + JSON crop windows. "
        "With no arguments, asks interactively."
    )
    ap.add_argument("--video", help="source video path")
    when = ap.add_argument_group("clip (seconds or 1-based frames; default whole video)")
    when.add_argument("--start", type=float, help="start time in seconds")
    when.add_argument("--end", type=float, help="end time in seconds")
    when.add_argument("--start-frame", type=int, help="first 1-based frame")
    when.add_argument("--end-frame", type=int, help="last 1-based frame (inclusive)")
    ap.add_argument("--tap", help="x,y pixel on the athlete in the first frame (replaces the click)")
    ap.add_argument("--name", default="athlete", help="player name used in the output filename")
    ap.add_argument("--enroll", choices=list(ENROLLMENT_POLICIES), default="first_second")
    ap.add_argument("--identity", choices=list(IDENTITY_MODES), default="keep_id")
    ap.add_argument("--missing", choices=["black", "last_crop"], default="black")
    ap.add_argument("--crop", choices=list(CROP_MODES), default=DEFAULT_CROP_MODE)
    ap.add_argument("--detector", default=YOLO_DETECT_WEIGHTS, help="YOLO weights file")
    ap.add_argument("--imgsz", type=int, default=YOLO_IMGSZ, help="YOLO input size")
    return ap.parse_args(argv)


def run_batch(args: argparse.Namespace) -> list[Path]:
    """Non-interactive run: everything comes from the command line."""
    global YOLO_DETECT_WEIGHTS, YOLO_IMGSZ
    YOLO_DETECT_WEIGHTS, YOLO_IMGSZ = args.detector, args.imgsz
    if not args.video or not args.tap:
        raise SystemExit("--video and --tap are both needed for a command-line run.")
    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (Path.cwd() / video_path).resolve()
    fps, _w, _h, frame_count, _duration = _read_video_info(video_path)
    if args.start_frame is not None or args.end_frame is not None:
        start_frame = args.start_frame or 1
        end_frame = args.end_frame
        start_sec = (start_frame - 1) / fps
        # end of the last frame, so --end-frame 9114 at 30 fps is named 5m3s8
        end_sec = end_frame / fps if end_frame is not None else float("inf")
    else:
        start_sec = args.start or 0.0
        end_sec = args.end if args.end is not None else float("inf")
        start_frame, end_frame = _frame_bounds(fps, frame_count, start_sec, end_sec)
    whole = start_frame <= 1 and end_frame is None
    if whole:
        time_slug = None
    elif end_sec == float("inf"):
        time_slug = f"from{_time_slug(start_sec)}"
    else:
        time_slug = f"{_time_slug(start_sec)}-{_time_slug(end_sec)}"

    tap_x, tap_y = (float(v) for v in args.tap.split(","))
    model = YOLO(YOLO_DETECT_WEIGHTS)
    cap = cv2.VideoCapture(str(video_path))
    _seek_to_frame(cap, start_frame)
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {start_frame} of {video_path.name}")
    box = _box_at_tap(_detect_people(model, first), tap_x, tap_y)
    if box is None:
        raise SystemExit(f"No person detected under the tap ({tap_x:.0f}, {tap_y:.0f}) on frame {start_frame}.")
    slug = sanitize_filename_component(args.name) or "athlete"
    print(
        f"Tracking {video_path.name} frames {start_frame}-{end_frame or 'end'}: {slug} at "
        f"box {[round(v) for v in box]}, {YOLO_DETECT_WEIGHTS} @{YOLO_IMGSZ}, "
        f"{args.enroll}, {args.identity}, {args.missing}, crop {args.crop}"
    )
    return _write_crops(
        video_path,
        [Selection(box=box, player_slug=slug)],
        YOLO(YOLO_DETECT_WEIGHTS),
        start_frame,
        end_frame,
        time_slug,
        start_frame,
        args.enroll,
        args.missing,
        args.identity,
        args.crop,
    )


def main(argv: list[str] | None = None) -> None:
    import sys

    if (argv if argv is not None else sys.argv[1:]):
        for path in run_batch(_parse_args(argv)):
            print(f"Wrote {path}")
        return

    video_path = prompt_for_video(action="track and crop")
    fps, _width, _height, frame_count, duration = _read_video_info(video_path)
    start_sec, end_sec = _prompt_time_range(duration)
    whole_video = start_sec <= 0 and (
        end_sec == float("inf") or (duration is not None and end_sec >= duration)
    )
    if whole_video:
        start_frame, end_frame = 1, None
        time_slug = None
    else:
        start_frame, end_frame = _frame_bounds(fps, frame_count, start_sec, end_sec)
        if end_sec == float("inf"):
            time_slug = f"from{_time_slug(start_sec)}"
        else:
            time_slug = f"{_time_slug(start_sec)}-{_time_slug(end_sec)}"
    if whole_video:
        print("Tracking the whole video.")
    else:
        end_label = "end" if end_sec == float("inf") else _format_clock(end_sec)
        print(
            f"Tracking {_format_clock(start_sec)}-{end_label} "
            f"(frames {start_frame}-{end_frame if end_frame is not None else 'end'})"
        )
    enrollment_policies, identity_mode, missing_output = _prompt_identity_options()
    crop_mode = _prompt_crop_mode()

    print(f"\nLoading detector {YOLO_DETECT_WEIGHTS} ...")
    model = YOLO(YOLO_DETECT_WEIGHTS)

    print("Opening the selection window ...")
    selected_boxes, selection_frame = _browse_and_select(
        model, video_path, start_frame, end_frame, fps
    )
    print(
        f"Selected {len(selected_boxes)} player(s) on frame {selection_frame}. "
        "Name them before tracking starts."
    )
    if selection_frame > start_frame:
        print(
            f"Tracking still starts at frame {start_frame}. "
            f"Frames before {selection_frame} stay black, then the chosen people lock in."
        )
    slugs = _prompt_player_names(len(selected_boxes))

    outputs: list[Path] = []
    for run_number, policy in enumerate(enrollment_policies, start=1):
        selections = [
            Selection(box=box, player_slug=slug)
            for box, slug in zip(selected_boxes, slugs)
        ]
        label = ENROLLMENT_POLICIES[policy][0]
        if len(enrollment_policies) > 1:
            print(
                f"\nTracking comparison {run_number}/{len(enrollment_policies)}: {label}"
            )
        else:
            print(f"\nTracking with appearance enrollment from the {label}.")
        print("Writing crops (no full-frame tracking video) ...")
        # Each policy gets a fresh model so BoT-SORT state starts identically.
        track_model = YOLO(YOLO_DETECT_WEIGHTS)
        outputs.extend(
            _write_crops(
                video_path,
                selections,
                track_model,
                start_frame,
                end_frame,
                time_slug,
                selection_frame,
                policy,
                missing_output,
                identity_mode,
                crop_mode,
            )
        )

    print("\nWrote crop clips (each with a .json of crop windows):")
    for path in outputs:
        print(f"  {path}")
    print(
        "\nNext: point main.py processVideo at one of these filenames with "
        "options4/options5 (num_poses=1), using directory vbPracticeFilm/tracked/."
    )


if __name__ == "__main__":
    main()
