"""Time MediaPipe Pose (lite + full) vs YOLOv8n-pose on the same video.

Stores one row per model in pose_speed_benchmarks. This is a speed test only —
YOLO's 17 COCO joints are not compared to MediaPipe accuracy or joint layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    PoseLandmarksConnections,
    drawing_styles,
    drawing_utils,
)
from ultralytics import YOLO

from sqlManager import (
    _connect,
    ensure_tables,
    next_pose_speed_batch_id,
    record_pose_speed_benchmark,
)
from utils import prompt_for_video

cwd = Path.cwd()
PoseLandmarkerModelPath = cwd / "models" / "pose_landmarker_full.task"
PoseLandmarkerLiteModelPath = cwd / "models" / "pose_landmarker_lite.task"
YOLO_POSE_WEIGHTS = "yolov8n-pose.pt"
PREVIEW_DIR = cwd / "outputVids" / "benchmark_previews"
WARMUP_FRAMES = 10
PREVIEW_FRAME_LIMIT = 5

baseOptions = mp.tasks.BaseOptions
visionRunningMode = mp.tasks.vision.RunningMode
poseLandmarker = mp.tasks.vision.PoseLandmarker
poseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions


@dataclass
class SpeedResult:
    model_name: str
    device: str
    width: int
    height: int
    frames_timed: int
    warmup_frames: int
    total_inference_ms: float
    mean_ms_per_frame: float
    estimated_fps: float
    frames_with_detection: int


def _load_frames(video_path: Path) -> tuple[list[tuple[int, np.ndarray]], int, int]:
    """Decode the whole video once so every model sees the same frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames: list[tuple[int, np.ndarray]] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        frames.append((timestamp_ms, frame.copy()))
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return frames, width, height


def _summarize(
    model_name: str,
    device: str,
    width: int,
    height: int,
    inference_ms_list: list[float],
    frames_with_detection: int,
    warmup_frames: int,
) -> SpeedResult:
    total_ms = float(sum(inference_ms_list))
    count = len(inference_ms_list)
    mean_ms = total_ms / count if count else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return SpeedResult(
        model_name=model_name,
        device=device,
        width=width,
        height=height,
        frames_timed=count,
        warmup_frames=warmup_frames,
        total_inference_ms=total_ms,
        mean_ms_per_frame=mean_ms,
        estimated_fps=fps,
        frames_with_detection=frames_with_detection,
    )


def _save_preview(model_name: str, video_stem: str, index: int, frame) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_")
    out_path = PREVIEW_DIR / f"{video_stem}_{safe_model}_frame{index:04d}.jpg"
    cv2.imwrite(str(out_path), frame)


def _time_mediapipe(
    model_name: str,
    model_path: Path,
    frames: list[tuple[int, np.ndarray]],
    width: int,
    height: int,
    video_stem: str,
) -> SpeedResult:
    options = poseLandmarkerOptions(
        base_options=baseOptions(model_asset_path=str(model_path)),
        running_mode=visionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.8,
        min_tracking_confidence=0.6,
    )

    inference_ms_list: list[float] = []
    frames_with_detection = 0
    previews_saved = 0

    with poseLandmarker.create_from_options(options) as landmarker:
        for frame_index, (timestamp_ms, frame) in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            start = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            if frame_index >= WARMUP_FRAMES:
                inference_ms_list.append(elapsed_ms)
                if result.pose_landmarks:
                    frames_with_detection += 1

            if previews_saved < PREVIEW_FRAME_LIMIT and result.pose_landmarks:
                preview = frame.copy()
                for person in result.pose_landmarks:
                    drawing_utils.draw_landmarks(
                        preview,
                        person,
                        PoseLandmarksConnections.POSE_LANDMARKS,
                        landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
                    )
                _save_preview(model_name, video_stem, frame_index + 1, preview)
                previews_saved += 1

    if not inference_ms_list:
        raise RuntimeError(
            f"{model_name}: video has {len(frames)} frames; need more than "
            f"{WARMUP_FRAMES} warmup frames to time."
        )

    return _summarize(
        model_name=model_name,
        device="cpu",
        width=width,
        height=height,
        inference_ms_list=inference_ms_list,
        frames_with_detection=frames_with_detection,
        warmup_frames=WARMUP_FRAMES,
    )


def _resolve_yolo_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _yolo_has_person(result) -> bool:
    if result.boxes is not None and len(result.boxes) > 0:
        return True
    if result.keypoints is None:
        return False
    xy = getattr(result.keypoints, "xy", None)
    return xy is not None and len(xy) > 0


def _time_yolo(
    model_name: str,
    frames: list[tuple[int, np.ndarray]],
    width: int,
    height: int,
    video_stem: str,
) -> SpeedResult:
    device = _resolve_yolo_device()
    model = YOLO(YOLO_POSE_WEIGHTS)

    inference_ms_list: list[float] = []
    frames_with_detection = 0
    previews_saved = 0

    for frame_index, (_timestamp_ms, frame) in enumerate(frames):
        start = time.perf_counter()
        results = model.predict(frame, device=device, verbose=False, max_det=1)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        result = results[0]
        has_person = _yolo_has_person(result)

        if frame_index >= WARMUP_FRAMES:
            inference_ms_list.append(elapsed_ms)
            if has_person:
                frames_with_detection += 1

        if previews_saved < PREVIEW_FRAME_LIMIT and has_person:
            preview = result.plot()
            _save_preview(model_name, video_stem, frame_index + 1, preview)
            previews_saved += 1

    if not inference_ms_list:
        raise RuntimeError(
            f"{model_name}: video has {len(frames)} frames; need more than "
            f"{WARMUP_FRAMES} warmup frames to time."
        )

    return _summarize(
        model_name=model_name,
        device=device,
        width=width,
        height=height,
        inference_ms_list=inference_ms_list,
        frames_with_detection=frames_with_detection,
        warmup_frames=WARMUP_FRAMES,
    )


def _print_results(video_id: str, batch_id: int, results: list[SpeedResult]) -> None:
    print("\n--------------- Pose speed benchmark ---------------")
    print(f"Video: {video_id}")
    print(f"Batch ID: {batch_id}")
    print(
        f"{'model':<24} {'device':<6} {'ms/frame':>10} {'est_fps':>10} "
        f"{'frames':>8} {'detected':>9}"
    )
    for result in results:
        print(
            f"{result.model_name:<24} {result.device:<6} "
            f"{result.mean_ms_per_frame:>10.2f} {result.estimated_fps:>10.2f} "
            f"{result.frames_timed:>8} {result.frames_with_detection:>9}"
        )
    print("----------------------------------------------------")
    if PREVIEW_DIR.exists():
        print(f"Preview frames (if any): {PREVIEW_DIR}")


def main() -> None:
    video_path = prompt_for_video(action="benchmark")
    video_id = video_path.name
    video_stem = video_path.stem

    print(f"\nDecoding frames from {video_path} ...")
    frames, width, height = _load_frames(video_path)
    print(f"Loaded {len(frames)} frames at {width}x{height}")

    if not PoseLandmarkerLiteModelPath.is_file():
        raise FileNotFoundError(f"Missing model: {PoseLandmarkerLiteModelPath}")
    if not PoseLandmarkerModelPath.is_file():
        raise FileNotFoundError(f"Missing model: {PoseLandmarkerModelPath}")

    results: list[SpeedResult] = []

    print("\nTiming MediaPipe Pose lite ...")
    results.append(
        _time_mediapipe(
            "mediapipe_pose_lite",
            PoseLandmarkerLiteModelPath,
            frames,
            width,
            height,
            video_stem,
        )
    )

    print("Timing MediaPipe Pose full ...")
    results.append(
        _time_mediapipe(
            "mediapipe_pose_full",
            PoseLandmarkerModelPath,
            frames,
            width,
            height,
            video_stem,
        )
    )

    print("Timing YOLOv8n-pose ...")
    results.append(
        _time_yolo("yolov8n-pose", frames, width, height, video_stem)
    )

    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    try:
        batch_id = next_pose_speed_batch_id(cursor)
        for result in results:
            record_pose_speed_benchmark(
                cursor,
                batch_id=batch_id,
                video_id=video_id,
                model_name=result.model_name,
                device=result.device,
                width=result.width,
                height=result.height,
                frames_timed=result.frames_timed,
                warmup_frames=result.warmup_frames,
                total_inference_ms=result.total_inference_ms,
                mean_ms_per_frame=result.mean_ms_per_frame,
                estimated_fps=result.estimated_fps,
                frames_with_detection=result.frames_with_detection,
            )
        conn.commit()
    finally:
        conn.close()

    _print_results(video_id, batch_id, results)


if __name__ == "__main__":
    main()
