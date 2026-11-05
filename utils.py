from pathlib import Path
import dataclasses
import enum

from mediapipe.tasks.python.vision import PoseLandmark, PoseLandmarksConnections

# Joints drawn and saved by processVideo (23 of MediaPipe's 33).
# Eyes, ears, and mouth (indices 1–10) are left out.
MAIN_JOINTS = {
    PoseLandmark.LEFT_SHOULDER,
    PoseLandmark.RIGHT_SHOULDER,
    PoseLandmark.LEFT_ELBOW,
    PoseLandmark.RIGHT_ELBOW,
    PoseLandmark.LEFT_WRIST,
    PoseLandmark.RIGHT_WRIST,
    PoseLandmark.LEFT_HIP,
    PoseLandmark.RIGHT_HIP,
    PoseLandmark.LEFT_KNEE,
    PoseLandmark.RIGHT_KNEE,
    PoseLandmark.LEFT_ANKLE,
    PoseLandmark.RIGHT_ANKLE,
    PoseLandmark.LEFT_HEEL,
    PoseLandmark.RIGHT_HEEL,
    PoseLandmark.LEFT_FOOT_INDEX,
    PoseLandmark.RIGHT_FOOT_INDEX,
    PoseLandmark.NOSE,
    PoseLandmark.LEFT_INDEX,
    PoseLandmark.RIGHT_INDEX,
    PoseLandmark.LEFT_THUMB,
    PoseLandmark.RIGHT_THUMB,
    PoseLandmark.LEFT_PINKY,
    PoseLandmark.RIGHT_PINKY,
}

# Skeleton edges that only connect joints in MAIN_JOINTS.
MAIN_CONNECTIONS = [
    connection
    for connection in PoseLandmarksConnections.POSE_LANDMARKS
    if connection.start in MAIN_JOINTS and connection.end in MAIN_JOINTS
]

# Core body joints clicked in label_frames.py (ordered prompt list).
LABEL_JOINTS = [
    PoseLandmark.LEFT_SHOULDER,
    PoseLandmark.RIGHT_SHOULDER,
    PoseLandmark.LEFT_ELBOW,
    PoseLandmark.RIGHT_ELBOW,
    PoseLandmark.LEFT_WRIST,
    PoseLandmark.RIGHT_WRIST,
    PoseLandmark.LEFT_HIP,
    PoseLandmark.RIGHT_HIP,
    PoseLandmark.LEFT_KNEE,
    PoseLandmark.RIGHT_KNEE,
    PoseLandmark.LEFT_ANKLE,
    PoseLandmark.RIGHT_ANKLE,
]

# Torso joints used by evaluate_runs.py to measure torso length for PCK thresholds.
LEFT_SHOULDER = int(PoseLandmark.LEFT_SHOULDER)
RIGHT_SHOULDER = int(PoseLandmark.RIGHT_SHOULDER)
LEFT_HIP = int(PoseLandmark.LEFT_HIP)
RIGHT_HIP = int(PoseLandmark.RIGHT_HIP)

PROJECT_ROOT = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
# Output videos have skeletons drawn on them; skip them in the video picker.
EXCLUDED_VIDEO_DIRS = {".venv", ".git", "__pycache__", "outputVids"}


def find_project_videos(root: Path | None = None) -> list[Path]:
    """Source videos under the project folder, excluding outputVids and tooling dirs."""
    root = root or PROJECT_ROOT
    videos = []
    for path in root.rglob("*"):
        relative_parts = path.relative_to(root).parts
        if any(part in EXCLUDED_VIDEO_DIRS for part in relative_parts):
            continue
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(path)
    return sorted(videos, key=lambda p: str(p.relative_to(root)).lower())


def prompt_for_video(root: Path | None = None, action: str = "use") -> Path:
    """Ask in the terminal which video to use. Paths are relative to the project folder."""
    root = root or PROJECT_ROOT
    videos = find_project_videos(root)

    print(f"\nVideos in {root.name}/:")
    if videos:
        for number, video in enumerate(videos, start=1):
            print(f"  {number:2d}. {video.relative_to(root)}")
    else:
        print("  (no video files found)")

    while True:
        try:
            choice = input(
                f"\nEnter a number, or a path relative to {root.name}/ "
                f"to {action} (q to quit): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nNo video selected.")

        if choice.lower() in {"q", "quit", "exit"}:
            raise SystemExit("No video selected.")
        if not choice:
            continue

        if choice.isdigit():
            number = int(choice)
            if 1 <= number <= len(videos):
                return videos[number - 1]
            print(f"Pick a number between 1 and {len(videos)}.")
            continue

        path = Path(choice).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.is_file():
            return path.resolve()
        print(f"File not found: {path}")


def _normalize_analyze_timestamps(analyze_timestamps, fps):
    """Turn optional timestamp input into inclusive (start_ms, end_ms) ranges.

    Accepted forms (all values in milliseconds):
      None              -> analyze the whole video
      1500              -> nearest frame around 1500 ms
      (1000, 3000)      -> every frame in that range
      [1000, 2500]      -> nearest frames around each timestamp
      [(1000, 3000)]    -> every frame in that range
      [1000, (2000, 2500)] -> mix of single points and ranges
    """
    if analyze_timestamps is None:
        return None

    if isinstance(analyze_timestamps, (int, float)):
        analyze_timestamps = [analyze_timestamps]
    elif (
        isinstance(analyze_timestamps, tuple)
        and len(analyze_timestamps) == 2
        and all(isinstance(value, (int, float)) for value in analyze_timestamps)
    ):
        # Bare (start, end) means one range, not two single timestamps.
        analyze_timestamps = [analyze_timestamps]

    # Half a frame so a single ms value still matches one decoded frame.
    tolerance_ms = max(1, int(1000 / (2 * max(fps, 1))))
    ranges = []
    for item in analyze_timestamps:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and all(isinstance(value, (int, float)) for value in item)
        ):
            start_ms, end_ms = int(item[0]), int(item[1])
            if end_ms < start_ms:
                start_ms, end_ms = end_ms, start_ms
            ranges.append((start_ms, end_ms))
        else:
            ts = int(item)
            ranges.append((ts - tolerance_ms, ts + tolerance_ms))
    return ranges

# Checks if the frame timestamp should be analyzed based on the analyze_ranges
def _timestamp_should_be_analyzed(frame_timestamp_ms, analyze_ranges):
    if analyze_ranges is None:
        return True
    return any(start_ms <= frame_timestamp_ms <= end_ms for start_ms, end_ms in analyze_ranges)


def _format_confidence(value):
    return f"{float(value):.2f}".replace(".", "p")


def _build_run_tag(landmarkerModelChosen, landmarkerOptions, analyze_timestamps=None):
    """Build a filesystem-safe tag describing model + key settings for this run."""
    model_name = landmarkerModelChosen.__name__
    model_file = Path(landmarkerOptions.base_options.model_asset_path).stem

    parts = [model_name, model_file]

    if hasattr(landmarkerOptions, "num_poses"):
        parts.append(f"np{landmarkerOptions.num_poses}")
    if hasattr(landmarkerOptions, "min_pose_detection_confidence"):
        parts.append(f"det{_format_confidence(landmarkerOptions.min_pose_detection_confidence)}")
    if hasattr(landmarkerOptions, "min_pose_presence_confidence"):
        parts.append(f"pres{_format_confidence(landmarkerOptions.min_pose_presence_confidence)}")
    if hasattr(landmarkerOptions, "min_tracking_confidence"):
        parts.append(f"trk{_format_confidence(landmarkerOptions.min_tracking_confidence)}")
    if hasattr(landmarkerOptions, "min_pose_landmarks_confidence"):
        parts.append(f"lm{_format_confidence(landmarkerOptions.min_pose_landmarks_confidence)}")
    if hasattr(landmarkerOptions, "min_hand_landmarks_confidence"):
        parts.append(f"hand{_format_confidence(landmarkerOptions.min_hand_landmarks_confidence)}")
    if hasattr(landmarkerOptions, "min_face_detection_confidence"):
        parts.append(f"face{_format_confidence(landmarkerOptions.min_face_detection_confidence)}")

    if analyze_timestamps is not None:
        ranges = _normalize_analyze_timestamps(analyze_timestamps, fps=30)
        if ranges:
            range_bits = [f"{start}-{end}" for start, end in ranges]
            parts.append("ts" + "_".join(range_bits))

    return "_".join(parts)


def _collect_run_settings(landmarkerModelChosen, landmarkerOptions, analyze_timestamps=None):
    """Every option the landmarker was created with, as JSON-friendly values."""
    settings = {
        "model": landmarkerModelChosen.__name__,
        "model_file": Path(landmarkerOptions.base_options.model_asset_path).name,
    }
    for field in dataclasses.fields(landmarkerOptions):
        if field.name in ("base_options", "result_callback"):
            continue
        value = getattr(landmarkerOptions, field.name)
        settings[field.name] = value.name if isinstance(value, enum.Enum) else value
    settings["analyze_timestamps"] = analyze_timestamps
    return settings


def _with_run_settings_in_path(
    outputPath,
    landmarkerModelChosen,
    landmarkerOptions,
    analyze_timestamps=None,
    optionsName=None,
    videoName=None,
):
    """Insert the options variable name and model/settings tag into the output filename stem.

    optionsName goes right after the video name, e.g.
    3672TrackingCropped_output.mp4 -> 3672TrackingCropped_options3_output_<run tag>.mp4
    """
    outputPath = Path(outputPath)
    run_tag = _build_run_tag(landmarkerModelChosen, landmarkerOptions, analyze_timestamps)
    stem = outputPath.stem
    if optionsName:
        videoStem = Path(videoName).stem if videoName else None
        if videoStem and stem.startswith(videoStem):
            stem = f"{videoStem}_{optionsName}{stem[len(videoStem):]}"
        else:
            stem = f"{stem}_{optionsName}"
    return outputPath.with_name(f"{stem}_{run_tag}{outputPath.suffix}")
