# CLAUDE.md

Notes for Claude Code working in this repo. Keep this file current when decisions change.

## The project
A mobile volleyball coaching tool, MVP needed soon for a college application.
A player films hitting lines from the side of the court; the app locks onto one athlete,
crops the video to them, runs pose estimation, computes a few spike metrics, and returns
coaching feedback. I'm relatively new to this: when you use a term for the first time
(git, ML or Roboflow jargon), explain it in a sentence.

## Pipeline and status
1. Record (side of court, aim for 60 fps)
2. Track + crop one athlete: `track_and_crop.py` (YOLO + BoT-SORT with a frozen-appearance ReID profile,
   click-to-select). Now uses `yolo11s.pt` at `imgsz=1280` (was yolov8n at 640).
3. Pose: MediaPipe PoseLandmarker via `main.py` `processVideo` (settings live in `utils.py`)
4. Smooth joints (next)
5. Metrics (next): last-step timing, takeoff, jump height in body heights, elbow pull-back, contact height
6. Fault rules defined with coaches (later)
7. LLM writes feedback from flagged faults + coach drills only (later)

Accuracy is measured with `label_frames.py` (hand-clicked joints) → `evaluate_runs.py` (PCK, MPJPE,
correct_person_rate) → `plot_run_scores.py`. Data: `databases/sampleLandmarks.db` (not in git).

## What earlier testing found (1213.mp4, 30 fps, outside this repo's code)
A separate prototype (yolo11s @1280 + ByteTrack, trusting the track ID while visible and only using
appearance to re-acquire near the last position) stayed on the right athlete on all test reps.
`track_and_crop.py` (yolov8n @640, identity chosen by appearance every frame) did not reliably.
Test reps (1-based frame numbers, tap = pixel on the athlete in the first frame):

| Rep | Seconds | Frames | Tap (x, y) | Stress case |
|---|---|---|---|---|
| B | 298.8–303.8 | 8965–9114 | 1870, 680 | starts half out of frame |
| C | 450.3–456.3 | 13510–13689 | 1540, 800 | person walks in front of camera at the end |
| D | 457.5–463.5 | 13726–13905 | 1635, 700 | player with ball crosses during the pass |

Crop-size comparison on those reps (prototype tracker, MediaPipe full, label-free checks):
crop height = 1.5 × standing height, anchored at the feet, worked best. Tight (box + 10%) cut off
the hitting arm/head at contact; loose (2.0×) lost leg detail. Full-frame `num_poses=1` followed the
wrong person on ~14% of frames (a walker with a ball for the whole pass in rep D).

## Next tasks, in order
1. Detector-only test: run `track_and_crop.py` (current yolo11s @1280) on reps B, C, D; note whether it
   stays on the athlete. Compare with the old yolov8n @640 results.
2. Identity-logic test: add an option to keep the athlete's current track ID while it is visible and use the
   frozen-profile ReID only when the athlete is lost, restricted to people near the last position and of
   similar size. Run B, C, D again with the detector unchanged.
3. Save a per-frame crop window + athlete box (JSON) from `track_and_crop.py`, accounting for the
   letterbox offset, so pose landmarks from a crop can be mapped back to source-video coordinates and
   scored by `evaluate_runs.py` against labels on the original video. Add a feet-anchored 1.5× crop option
   next to the current box + 30% padding, and compare.
4. Pose on crops, stored in source coordinates under the source `video_id` and 1-based frame numbers,
   keeping MediaPipe's real visibility/presence (main.py currently overwrites them with 1.0); skip frames
   where the athlete was lost.
5. Smoothing test: save raw, smoothed (zero-lag low-pass, ~8 Hz to start), and outlier-removed-then-smoothed
   runs; pick the cutoff by lowest error on labeled frames.

## Conventions
- Never commit `.env`, `databases/`, `vbPracticeFilm/`, model weights (`*.pt`, `*.onnx`).
- `ROBOFLOW_API_KEY` comes from `.env` via python-dotenv. Roboflow model (NAS, run locally with the
  `inference` package, no credits): `jonathans-workspace-s21jr/track-volleyball-players-j5snu-1-rfdetr-nas-t1--346e7a`,
  classes "Significant Person", "Volleyball", "Hitter"/"Setter" (0 labels yet).
- Change one variable per experiment and record the result so it can be reported.
- `main.py` runs a pass on import; don't import it from other modules.
