"""pose_on_crops.py - run MediaPipe pose on crop videos and store the landmarks in source-video coordinates.

track_and_crop.py writes a crop video plus a JSON of per-frame crop windows. This script runs the
PoseLandmarker on the crop, maps every landmark back to the original video through that JSON, and
stores it in the database under the original video's video_id (e.g. 1213.mp4) and its 1-based frame
numbers. So evaluate_runs.py scores it against labels clicked on the original video, and later steps
(smoothing, metrics) work in one coordinate system whatever crop was used.

Unlike main.py processVideo:
  - landmarks are stored in source coordinates (x, y normalized to the source width / height),
  - MediaPipe's real visibility and presence are kept (main.py sets them to 1.0 for drawing),
  - frames where the athlete was lost (no crop window, or status not "found") are skipped: no landmarks,
    which evaluate_runs.py counts as a miss,
  - several crop videos of the same source (e.g. reps B, C, D) can go into one run; the pose tracker is
    restarted for each crop video. The run's settings_json lists the frame ranges it covers, and
    evaluate_runs.py scores only labeled frames inside them.

With --video it also writes, per crop video, the ORIGINAL footage with the stored skeleton drawn on it,
to outputVids/<crop video name>_pose_run<run id>.mp4, for checking by eye:
  green lines / dots   skeleton and joints MediaPipe rates visible (visibility >= 0.5)
  hollow dots          joints it rates not visible (guessed, e.g. hidden behind the body or out of frame)
  gray box             the crop window the pose came from
  top-left text        source frame, run id, crop mode; "ATHLETE LOST" (red) or "NO POSE" (orange) when
                       nothing was stored for that frame

Usage (from the repo root):
    python3 pose_on_crops.py vbPracticeFilm/tracked/<rep B crop>.mp4 vbPracticeFilm/tracked/<rep C crop>.mp4
    python3 pose_on_crops.py --model heavy <crop>.mp4 ...
    python3 pose_on_crops.py --video <crop>.mp4 ...
    python3 pose_on_crops.py --draw-run 33 <crop>.mp4 ...   # only draw a stored run; runs no pose, stores nothing
    python3 evaluate_runs.py --source-video vbPracticeFilm/1213.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

from sqlManager import _connect, ensure_tables, recordAndReturnRunId, recordSampleFrameLandmarks
from utils import MODEL_PATHS, PROJECT_ROOT, _build_run_tag, _collect_run_settings, get_model_settings

model_settings = get_model_settings()

MODEL_FILES = {
    "lite": "PoseLandmarkerLiteModelPath",
    "full": "PoseLandmarkerModelPath",
    "heavy": "PoseLandmarkerHeavyModelPath",
}
# Same thresholds as main.py options4/5/7 (num_poses=1: the crop holds one athlete).
OVERLAY_DIR = PROJECT_ROOT / "outputVids"
VISIBLE = 0.5  # visibility at or above this is drawn as a solid joint
DETECTION_CONFIDENCE = 0.6
PRESENCE_CONFIDENCE = 0.8
TRACKING_CONFIDENCE = 0.6


def make_options(model: str):
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATHS[MODEL_FILES[model]])),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=DETECTION_CONFIDENCE,
        min_pose_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )


def to_source(landmark, window: dict, out_wh: tuple[int, int], src_wh: tuple[int, int]) -> NormalizedLandmark:
    """One crop landmark -> the same landmark normalized to the source video.

    x, y: crop canvas pixel -> source pixel with the window's offset and scale (see the JSON's "mapping").
    z: MediaPipe gives z in the same units as x (crop canvas widths), so it is rescaled the same way as x.
    """
    (out_w, out_h), (src_w, src_h) = out_wh, src_wh
    x0, y0 = window["crop_xyxy"][0], window["crop_xyxy"][1]
    (off_x, off_y), (sx, sy) = window["offset_xy"], window["scale_xy"]
    src_x = x0 + (landmark.x * out_w - off_x) / sx
    src_y = y0 + (landmark.y * out_h - off_y) / sy
    return NormalizedLandmark(
        x=src_x / src_w,
        y=src_y / src_h,
        z=landmark.z * out_w / sx / src_w,
        visibility=landmark.visibility,
        presence=landmark.presence,
    )


def write_overlay(crop: dict, poses: dict, out_path: Path, caption: str) -> None:
    """Draw the stored skeletons on the original footage for this crop's frames.

    poses: source frame number -> {joint idx: NormalizedLandmark in source coordinates}.
    """
    src = cv2.VideoCapture(str(PROJECT_ROOT / crop["video"]))
    if not src.isOpened():
        raise SystemExit(f"Could not open the source video {crop['video']} for --video")
    first = crop["frames"][0]["frame_number"]
    src.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
    w_src, h_src = crop["width"], crop["height"]
    OVERLAY_DIR.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), crop["fps"], (w_src, h_src))
    green, gray, white = (0, 220, 0), (160, 160, 160), (255, 255, 255)
    for record in crop["frames"]:
        ok, frame = src.read()
        if not ok:
            break
        if record["crop_xyxy"]:
            x0, y0, x1, y1 = record["crop_xyxy"]
            cv2.rectangle(frame, (x0, y0), (x1, y1), gray, 2)
        joints = poses.get(record["frame_number"], {})
        px = {i: (int(round(l.x * w_src)), int(round(l.y * h_src))) for i, l in joints.items()}
        for c in model_settings.skeleton_connections:
            if c.start in px and c.end in px:
                cv2.line(frame, px[c.start], px[c.end], green, 3, cv2.LINE_AA)
        for i, point in px.items():
            solid = joints[i].visibility >= VISIBLE
            cv2.circle(frame, point, 6, green if solid else white, -1 if solid else 2, cv2.LINE_AA)
        lines = [(f"frame {record['frame_number']}  {caption}", white)]
        if record["status"] != "found" or not record["crop_xyxy"]:
            lines.append(("ATHLETE LOST", (0, 0, 255)))
        elif not joints:
            lines.append(("NO POSE", (0, 165, 255)))
        for n, (text, color) in enumerate(lines):
            y = 45 + 45 * n
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            cv2.rectangle(frame, (15, y - th - 10), (25 + tw, y + 10), (0, 0, 0), -1)
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
        writer.write(frame)
    src.release()
    writer.release()
    print(f"    wrote {out_path}")


def load_crop(video: Path) -> dict:
    json_path = video.with_suffix(".json")
    if not json_path.exists():
        raise SystemExit(
            f"No crop-window JSON next to {video.name}. Re-run track_and_crop.py on it: "
            "only crops written since Task 3 have one."
        )
    return json.loads(json_path.read_text())


def process(videos: list[Path], model: str, video_out: bool = False) -> int:
    crops = [load_crop(v) for v in videos]
    video_ids = {c["video_id"] for c in crops}
    if len(video_ids) != 1:
        raise SystemExit(f"All crops must come from one source video; got {sorted(video_ids)}.")
    video_id = crops[0]["video_id"]

    options = make_options(model)
    settings = _collect_run_settings(mp.tasks.vision.PoseLandmarker, options)
    settings.update({
        "coordinates": "source",
        "source": "pose_on_crops.py",
        "crop_videos": [v.name for v in videos],
        "crop_settings": crops[0]["settings"] if len({json.dumps(c["settings"], sort_keys=True)
                                                       for c in crops}) == 1 else [c["settings"] for c in crops],
        # Labeled frames inside these (inclusive, 1-based) are the ones this run is scored on.
        # From the frames themselves: JSONs written before 2026-12-17 have end_frame one too high.
        "frame_ranges": [[c["frames"][0]["frame_number"], c["frames"][-1]["frame_number"]] for c in crops],
    })
    crop_tag = "crop_" + crops[0]["settings"]["crop_mode"]
    run_tag = f"{_build_run_tag(mp.tasks.vision.PoseLandmarker, options)}_{crop_tag}"

    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    totals = {"frames": 0, "found": 0, "posed": 0}
    try:
        run_id = recordAndReturnRunId(cursor, video_id, run_tag, settings)
        conn.commit()
        for video, crop in zip(videos, crops):
            out_wh = tuple(crop["output_wh"])
            src_wh = (crop["width"], crop["height"])
            windows = {f["crop_frame_index"]: f for f in crop["frames"]}
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise SystemExit(f"Could not open {video}")
            found = posed = k = 0
            poses = {}  # for --video: source frame -> {idx: landmark in source coordinates}
            # A fresh landmarker per crop video: its tracking must not carry over between reps.
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    w = windows.get(k)
                    k += 1
                    if w is None or w["status"] != "found" or w["crop_xyxy"] is None:
                        continue  # athlete lost: no crop to analyse
                    found += 1
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
                        int(round(w["timestamp_ms"])),
                    )
                    if not result.pose_landmarks:
                        continue
                    posed += 1
                    for idx, landmark in enumerate(result.pose_landmarks[0]):
                        if idx in model_settings.saved_joints:
                            mapped = to_source(landmark, w, out_wh, src_wh)
                            recordSampleFrameLandmarks(
                                cursor, idx, run_id, mapped,
                                video_id, 0, w["frame_number"], w["timestamp_ms"],
                            )
                            poses.setdefault(w["frame_number"], {})[idx] = mapped
            cap.release()
            conn.commit()
            totals["frames"] += k
            totals["found"] += found
            totals["posed"] += posed
            print(f"  {video.name}: frames {crop['frames'][0]['frame_number']}-{crop['frames'][-1]['frame_number']}, athlete found on "
                  f"{found}/{k}, pose on {posed}")
            if video_out:
                write_overlay(crop, poses, OVERLAY_DIR / f"{video.stem}_pose_run{run_id}.mp4",
                              f"run {run_id}  {model}  crop {crop['settings']['crop_mode']}")
    finally:
        conn.commit()
        conn.close()
    print(f"Run {run_id} ({run_tag}) for {video_id}: pose on {totals['posed']} of {totals['found']} frames "
          f"with the athlete ({totals['frames']} frames in all).")
    return run_id


def draw_stored_run(videos: list[Path], run_id: int) -> None:
    """--draw-run: write overlay videos for a run already in the database (no pose, nothing stored)."""
    conn = _connect()
    ensure_tables(conn)
    row = conn.execute("SELECT video_id, model_version FROM runIds WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        conn.close()
        raise SystemExit(f"No run {run_id} in the database.")
    video_id, model_version = row
    for video in videos:
        crop = load_crop(video)
        if crop["video_id"] != video_id:
            conn.close()
            raise SystemExit(f"Run {run_id} is for {video_id}, but {video.name} is a crop of {crop['video_id']}.")
        first, last = crop["frames"][0]["frame_number"], crop["frames"][-1]["frame_number"]
        poses = {}
        for frame, idx, x, y, vis in conn.execute(
            "SELECT frame_number, idx, x, y, visibility FROM landmarks "
            "WHERE run_id = ? AND video_id = ? AND frame_number BETWEEN ? AND ?",
            (run_id, video_id, first, last),
        ):
            poses.setdefault(frame, {})[idx] = SimpleNamespace(x=x, y=y, visibility=vis)
        print(f"  {video.name}: run {run_id} has a pose on {len(poses)} of frames {first}-{last}")
        write_overlay(crop, poses, OVERLAY_DIR / f"{video.stem}_pose_run{run_id}.mp4", f"run {run_id}  {model_version[-40:]}")
    conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pose on crop videos, stored in source-video coordinates.")
    ap.add_argument("crops", nargs="+", type=Path, help="crop videos from track_and_crop.py (JSON alongside)")
    ap.add_argument("--model", choices=list(MODEL_FILES), default="full")
    ap.add_argument("--video", action="store_true",
                    help="also write the original footage with the skeleton drawn on, to outputVids/")
    ap.add_argument("--draw-run", type=int, metavar="RUN_ID",
                    help="only draw this stored run on the given crops' footage (no pose, nothing stored)")
    args = ap.parse_args()
    videos = [v if v.is_absolute() else (Path.cwd() / v).resolve() for v in args.crops]
    for v in videos:
        if not v.exists():
            raise SystemExit(f"Not found: {v}")
    if args.draw_run is not None:
        draw_stored_run(videos, args.draw_run)
    else:
        process(videos, args.model, args.video)


if __name__ == "__main__":
    main()
