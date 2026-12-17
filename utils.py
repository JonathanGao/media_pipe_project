from pathlib import Path
import dataclasses
import enum

from mediapipe.tasks.python.vision import PoseLandmark, PoseLandmarksConnections


@dataclasses.dataclass(frozen=True)
class ModelSettings:
    """Joint layout for one pose model.

    Scripts should read the active object from get_model_settings() instead of
    hard-coding MediaPipe joint numbers. A future YOLO layout can be another
    ModelSettings and selected by changing ACTIVE_MODEL.
    """

    name: str
    # Joints processVideo draws and saves. Membership is checked with the joint index.
    saved_joints: frozenset
    # Edges passed to the drawing helper. MediaPipe connection objects for now.
    skeleton_connections: tuple
    # Joints label_frames.py asks you to click, in order.
    label_joints: tuple
    left_shoulder: int
    right_shoulder: int
    left_hip: int
    right_hip: int

    def joint_name(self, idx: int) -> str:
        for joint in (*self.label_joints, *self.saved_joints):
            if int(joint) == int(idx):
                return getattr(joint, "name", str(idx))
        return str(idx)


def _mediapipe_settings() -> ModelSettings:
    # 23 of MediaPipe's 33 joints. Eyes, ears, and mouth (indices 1–10) are left out.
    saved = frozenset({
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
    })
    connections = tuple(
        connection
        for connection in PoseLandmarksConnections.POSE_LANDMARKS
        if connection.start in saved and connection.end in saved
    )
    label_joints = (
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
    )
    return ModelSettings(
        name="mediapipe",
        saved_joints=saved,
        skeleton_connections=connections,
        label_joints=label_joints,
        left_shoulder=int(PoseLandmark.LEFT_SHOULDER),
        right_shoulder=int(PoseLandmark.RIGHT_SHOULDER),
        left_hip=int(PoseLandmark.LEFT_HIP),
        right_hip=int(PoseLandmark.RIGHT_HIP),
    )


MEDIAPIPE_SETTINGS = _mediapipe_settings()

# Which joint layout the scripts use. Change this when another model is added.
ACTIVE_MODEL = "mediapipe"
MODEL_SETTINGS = {
    "mediapipe": MEDIAPIPE_SETTINGS,
}


def get_model_settings(name: str | None = None) -> ModelSettings:
    key = ACTIVE_MODEL if name is None else name
    try:
        return MODEL_SETTINGS[key]
    except KeyError:
        known = ", ".join(sorted(MODEL_SETTINGS))
        raise SystemExit(f"Unknown model settings {key!r}. Known: {known}") from None

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "holisticLandmarkerModelPath": PROJECT_ROOT / "models" / "holistic_landmarker.task",
    "PoseLandmarkerModelPath": PROJECT_ROOT / "models" / "pose_landmarker_full.task",
    "PoseLandmarkerLiteModelPath": PROJECT_ROOT / "models" / "pose_landmarker_lite.task",
    "PoseLandmarkerHeavyModelPath": PROJECT_ROOT / "models" / "pose_landmarker_heavy.task",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
# Output videos have skeletons drawn on them; skip them in the video picker.
EXCLUDED_VIDEO_DIRS = {".venv", ".git", "__pycache__", "outputVids"}

# The arm swing around ball contact: the frames that matter most for scoring pose (smoothing test, Task 5).
# label_frames.py reminds you to label at least MIN_CRITICAL_LABELS frames in this window per rep, and
# evaluation/pose/smoothing_breakdown.py measures the hitting-arm error inside it.
CRITICAL_FRAMES_BEFORE = 20
CRITICAL_FRAMES_AFTER = 10
MIN_CRITICAL_LABELS = 3
TRACKING_REFERENCE_DIR = PROJECT_ROOT / "evaluation" / "tracking" / "reference"


def known_contact_frames(video_id: str) -> list[dict]:
    """Test reps of this video with a known contact frame, from the tracking references.

    Each item: {"rep", "contact", "first", "last"} (1-based source frames). Contact = the frame where the
    athlete's box reaches highest (arm up at contact). Empty for videos without references.
    """
    import json

    reps = []
    for path in sorted(TRACKING_REFERENCE_DIR.glob("*_reference.json")):
        ref = json.loads(path.read_text())
        if ref.get("video_id") != video_id:
            continue
        frames = ref["frames"]
        tops = [f["target_xyxy"][1] if f["target_xyxy"] else float("inf") for f in frames]
        contact = frames[tops.index(min(tops))]["frame_number"]
        reps.append({"rep": path.stem.replace("_reference", ""), "contact": contact,
                     "first": frames[0]["frame_number"], "last": frames[-1]["frame_number"]})
    return reps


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


def sanitize_filename_component(text, *, max_len: int | None = None) -> str:
    """Make one filename piece safe: keep letters/digits, turn everything else into `_`.

    Used for player names, options labels, run-tag pieces, and any other stem segment.
    Returns "" if nothing usable remains after cleaning.
    Pass max_len (e.g. 40) for user-entered names; leave None for model/options tags.
    """
    if text is None:
        return ""
    cleaned = []
    prev_underscore = False
    for char in str(text).strip():
        # Keep letters, digits, and hyphens (hyphens appear in analyze_timestamps
        # tags like ts57000-90000 and match the pre-sanitizer filename style).
        if char.isalnum() or char == "-":
            cleaned.append(char)
            prev_underscore = False
        else:
            if not prev_underscore:
                cleaned.append("_")
                prev_underscore = True
    slug = "".join(cleaned).strip("_")
    if max_len is not None and max_len > 0:
        slug = slug[:max_len].rstrip("_")
    return slug


def join_filename_stem(*parts, max_len: int | None = None) -> str:
    """Sanitize each part and join with `_` (same style as pose output / run tags)."""
    pieces = []
    for part in parts:
        slug = sanitize_filename_component(part, max_len=max_len)
        if slug:
            pieces.append(slug)
    return "_".join(pieces)


def build_media_filename(*parts, suffix: str = ".mp4", max_len: int | None = None) -> str:
    """Join sanitized stem parts and add a file suffix (default `.mp4`)."""
    stem = join_filename_stem(*parts, max_len=max_len)
    if not stem:
        raise ValueError("Cannot build a media filename from empty parts")
    if not suffix.startswith("."):
        suffix = f".{suffix}"
    return f"{stem}{suffix}"


def unique_filename_component(text, used: set[str], *, max_len: int = 40) -> str:
    """Sanitize `text` and ensure it is not already in `used` (appends _2, _3, ...)."""
    base = sanitize_filename_component(text, max_len=max_len)
    if not base:
        return ""
    candidate = base
    n = 2
    while candidate.lower() in {item.lower() for item in used}:
        suffix = str(n)
        trimmed = sanitize_filename_component(
            base, max_len=max(1, max_len - len(suffix) - 1)
        )
        candidate = join_filename_stem(trimmed, suffix) or f"{base}_{suffix}"
        n += 1
    used.add(candidate)
    return candidate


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

    return join_filename_stem(*parts)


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

    All stem pieces go through sanitize_filename_component / join_filename_stem.
    """
    outputPath = Path(outputPath)
    run_tag = _build_run_tag(landmarkerModelChosen, landmarkerOptions, analyze_timestamps)
    stem = outputPath.stem
    if optionsName:
        videoStem = Path(videoName).stem if videoName else None
        if videoStem and stem.startswith(videoStem):
            remainder = stem[len(videoStem):].lstrip("_")  # usually "output"
            if remainder:
                stem = join_filename_stem(videoStem, optionsName, remainder)
            else:
                stem = join_filename_stem(videoStem, optionsName)
        else:
            stem = join_filename_stem(stem, optionsName)
    else:
        stem = join_filename_stem(stem)
    # stem and run_tag are already sanitized joins; concatenate without re-truncating.
    final_stem = f"{stem}_{run_tag}" if stem else run_tag
    suffix = outputPath.suffix if outputPath.suffix.startswith(".") else f".{outputPath.suffix}"
    return outputPath.with_name(f"{final_stem}{suffix}")
