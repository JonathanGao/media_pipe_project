"""Interactive OpenCV tool to click ground-truth joints on sampled frames.

Run without --video to pick the video from a list of files in the project
folder (paths are relative to media_pipe_project/).

Controls (per joint):
  left click  - place the current joint
  s           - skip this joint (leave unlabeled)
  u           - undo last placed joint on this frame
  n           - finish this frame and go to the next sampled frame
  r           - reset all joints on the current frame
  q           - save progress and quit

Choosing frames:
  (default)              --num-samples frames evenly spaced over the whole video
  --range-s 298.8 303.8  --num-samples frames evenly spaced inside that time range
  --frames 9011 9021 ... exactly these 1-based frame numbers

  Pressing n on a frame with no joints clicked saves nothing for it (use it if the athlete is hidden).

Before labeling starts it reminds you to include at least 3 frames in the critical window (20 frames
before to 10 frames after ball contact, the arm swing) and waits for Enter. For videos with known
contact frames (the test reps of 1213.mp4) it also counts the chosen frames in each rep's window and
suggests frames to add.

Joints are stored as normalized coordinates (0-1) in the ground_truth table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from sqlManager import deleteGroundTruthFrame, ensure_tables, upsertGroundTruthJoint
from utils import (
    CRITICAL_FRAMES_AFTER,
    CRITICAL_FRAMES_BEFORE,
    MIN_CRITICAL_LABELS,
    PROJECT_ROOT,
    get_model_settings,
    known_contact_frames,
    prompt_for_video,
)

model_settings = get_model_settings()
LABEL_JOINTS = model_settings.label_joints

cwd = Path.cwd()


class FrameLabelState:
    def __init__(self, frame_number: int, timestamp_ms: float, frame_bgr):
        self.frame_number = frame_number
        self.timestamp_ms = timestamp_ms
        self.frame_bgr = frame_bgr
        self.labels: dict[int, tuple[float, float]] = {}  # idx -> normalized (x, y)
        self.joint_index = 0


def _sample_frame_numbers(total_frames: int, num_samples: int) -> list[int]:
    if total_frames <= 0:
        return []
    num_samples = max(1, min(num_samples, total_frames))
    if num_samples == 1:
        return [1]
    # Frame numbers in this project are 1-indexed (processVideo increments before use).
    return [
        1 + round(i * (total_frames - 1) / (num_samples - 1))
        for i in range(num_samples)
    ]


def _draw_overlay(state: FrameLabelState, width: int, height: int):
    canvas = state.frame_bgr.copy()
    for idx, (nx, ny) in state.labels.items():
        px, py = int(nx * width), int(ny * height)
        cv2.circle(canvas, (px, py), 6, (0, 255, 0), -1)
        name = model_settings.joint_name(idx)
        cv2.putText(canvas, name, (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    if state.joint_index < len(LABEL_JOINTS):
        current = LABEL_JOINTS[state.joint_index]
        prompt = f"Frame {state.frame_number} | Click: {current.name} ({state.joint_index + 1}/{len(LABEL_JOINTS)})"
    else:
        prompt = f"Frame {state.frame_number} | All joints set — press n for next, u undo, r reset, q quit"

    cv2.rectangle(canvas, (0, 0), (width, 36), (0, 0, 0), -1)
    cv2.putText(canvas, prompt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(
        canvas,
        "s skip | u undo | r reset | n next frame | q quit/save",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
    )
    return canvas


def _save_frame_labels(video_id: str, state: FrameLabelState):
    deleteGroundTruthFrame(video_id, state.frame_number)
    for idx, (x, y) in state.labels.items():
        upsertGroundTruthJoint(video_id, state.frame_number, state.timestamp_ms, idx, x, y)
    print(
        f"Saved {len(state.labels)} joints for frame {state.frame_number} "
        f"({state.timestamp_ms:.0f} ms)"
    )


def _choose_frames(
    total_frames: int,
    fps: float,
    num_samples: int,
    start_ms: float | None = None,
    frames: list[int] | None = None,
    range_s: tuple[float, float] | None = None,
) -> list[int]:
    """Which 1-based frame numbers to label.

    frames   : exact frame numbers (wins over everything else)
    range_s  : (start, end) in seconds; num_samples evenly spaced frames inside it
    otherwise: num_samples evenly spaced over the whole video, optionally from start_ms on
    """
    if frames:
        return sorted({f for f in frames if 1 <= f <= total_frames})
    if range_s is not None:
        first = max(1, int(round(range_s[0] * fps)) + 1)
        last = min(total_frames, int(round(range_s[1] * fps)) + 1)
        if last < first:
            raise SystemExit(f"--range-s end must be after start: {range_s}")
        span = _sample_frame_numbers(last - first + 1, num_samples)
        return [first + f - 1 for f in span]
    frame_numbers = _sample_frame_numbers(total_frames, num_samples)
    if start_ms is not None:
        start_frame = max(1, int(start_ms / 1000.0 * fps) + 1)
        frame_numbers = [fn for fn in frame_numbers if fn >= start_frame]
        if not frame_numbers:
            frame_numbers = [min(start_frame, total_frames)]
    return frame_numbers


def _critical_window_reminder(video_id: str, frame_numbers: list[int]) -> bool:
    """Print the critical-window reminder and check the chosen frames. Returns False if the user quits."""
    window = f"{CRITICAL_FRAMES_BEFORE} frames before to {CRITICAL_FRAMES_AFTER} frames after ball contact"
    print(f"\nReminder: label at least {MIN_CRITICAL_LABELS} frames inside the critical window "
          f"({window}, the arm swing) for each rep.")
    chosen = set(frame_numbers)
    reps = known_contact_frames(video_id)
    short = []
    for rep in reps:
        if not chosen & set(range(rep["first"], rep["last"] + 1)):
            continue  # this rep isn't being labeled now
        lo, hi = rep["contact"] - CRITICAL_FRAMES_BEFORE, rep["contact"] + CRITICAL_FRAMES_AFTER
        inside = sorted(f for f in chosen if lo <= f <= hi)
        mark = "OK" if len(inside) >= MIN_CRITICAL_LABELS else "TOO FEW"
        print(f"  {rep['rep']}: contact at frame {rep['contact']}, window {lo}-{hi}: "
              f"{len(inside)} chosen frame(s) inside {inside} -> {mark}")
        if len(inside) < MIN_CRITICAL_LABELS:
            # evenly spread suggestions across the window, skipping frames already chosen
            need = MIN_CRITICAL_LABELS - len(inside)
            pool = [f for f in range(lo, hi + 1) if f not in chosen]
            step = max(1, len(pool) // (need + 1))
            short.append((rep["rep"], pool[step - 1::step][:need]))
    if not reps:
        print("  (No known contact frames for this video: check the window yourself.)")
    for name, add in short:
        print(f"  Suggest adding for {name}: --frames {' '.join(map(str, add))}")
    try:
        answer = input("Press Enter to start labeling, or q then Enter to quit and change the frames: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() != "q"


def label_video(
    video_path: Path,
    video_id: str,
    num_samples: int = 30,
    start_ms: float | None = None,
    frames: list[int] | None = None,
    range_s: tuple[float, float] | None = None,
):
    ensure_tables()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise SystemExit(f"Invalid video dimensions: {width}x{height}")

    frame_numbers = _choose_frames(total_frames, fps, num_samples, start_ms, frames, range_s)

    print(f"Labeling {video_id}")
    print(f"Video: {video_path} ({width}x{height}, {total_frames} frames @ {fps:.2f} fps)")
    print(f"Sampled frames: {frame_numbers}")
    if not _critical_window_reminder(video_id, frame_numbers):
        cap.release()
        print("Quit before labeling; nothing saved.")
        return

    window_name = "Ground Truth Labeler"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    click_point = {"xy": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_point["xy"] = (x, y)

    cv2.setMouseCallback(window_name, on_mouse)

    for frame_number in frame_numbers:
        # OpenCV POS_FRAMES is 0-indexed; our frame_number is 1-indexed.
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
        ok, frame = cap.read()
        if not ok:
            print(f"Skipping unreadable frame {frame_number}")
            continue

        timestamp_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        state = FrameLabelState(frame_number, timestamp_ms, frame)
        click_point["xy"] = None

        while True:
            canvas = _draw_overlay(state, width, height)
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF

            if click_point["xy"] is not None and state.joint_index < len(LABEL_JOINTS):
                px, py = click_point["xy"]
                click_point["xy"] = None
                joint = LABEL_JOINTS[state.joint_index]
                nx, ny = px / width, py / height
                state.labels[int(joint)] = (nx, ny)
                state.joint_index += 1

            if key == ord("s"):
                if state.joint_index < len(LABEL_JOINTS):
                    state.joint_index += 1
            elif key == ord("u"):
                if state.labels:
                    # Remove the most recently added joint among LABEL_JOINTS order.
                    for joint in reversed(LABEL_JOINTS[: state.joint_index]):
                        idx = int(joint)
                        if idx in state.labels:
                            del state.labels[idx]
                            state.joint_index = LABEL_JOINTS.index(joint)
                            break
            elif key == ord("r"):
                state.labels.clear()
                state.joint_index = 0
            elif key == ord("n"):
                _save_frame_labels(video_id, state)
                break
            elif key == ord("q"):
                _save_frame_labels(video_id, state)
                cap.release()
                cv2.destroyAllWindows()
                print("Quit — progress saved for current frame.")
                return

    cap.release()
    cv2.destroyAllWindows()
    print("Finished all sampled frames.")


def main():
    parser = argparse.ArgumentParser(description="Click ground-truth pose joints on sampled frames.")
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to the source video to label (prompts for one if omitted)",
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="video_id stored in the DB (defaults to the video filename)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=30,
        help="Number of evenly spaced frames to label",
    )
    parser.add_argument(
        "--start-ms",
        type=float,
        default=None,
        help="Optional earliest timestamp (ms) to include in sampling",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=None,
        help="Exact 1-based frame numbers to label (overrides sampling), e.g. --frames 9011 9021 9032",
    )
    parser.add_argument(
        "--range-s",
        type=float,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Only sample inside this time range (seconds), --num-samples frames evenly spaced",
    )
    args = parser.parse_args()

    video_path = args.video or prompt_for_video(PROJECT_ROOT, action="label")
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    video_id = args.video_id or video_path.name

    label_video(
        video_path,
        video_id,
        num_samples=args.num_samples,
        start_ms=args.start_ms,
        frames=args.frames,
        range_s=tuple(args.range_s) if args.range_s else None,
    )


if __name__ == "__main__":
    main()
