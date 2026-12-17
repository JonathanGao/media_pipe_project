# [CLAUDE.md](http://CLAUDE.md)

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

   click-to-select). Uses `yolo11s.pt` at `imgsz=1280`, identity rule `keep_id` and crop `feet15_fit` by default.
    Writes a `.json` of per-frame crop windows next to each crop video (maps crop pixels back to the source).
    Command-line options (`--tap x,y` instead of clicking, `--crop pad30|feet15|feet15_fit`, ...) make runs repeatable.
3. Pose: MediaPipe PoseLandmarker via `main.py` `processVideo` (settings live in `utils.py`). For crops from
   `track_and_crop.py`, use `pose_on_crops.py`: stores landmarks in source-video coordinates under the source
   `video_id`, with real visibility/presence (results in `evaluation/pose/POSE_LOG.md`). `--video` / `--draw-run <id>`
   write the original footage with the skeleton drawn on to `outputVids/`
4. Smooth joints: `smooth_run.py <run id>` stores smoothed copies of a run (low-pass / outlier removal);
   Task 5 picked outlier removal + 6 Hz, but it blunts the arm at contact (see `evaluation/pose/POSE_LOG.md`)
5. Metrics (next): last-step timing, takeoff, jump height in body heights, elbow pull-back, contact height
6. Fault rules defined with coaches (later)
7. LLM writes feedback from flagged faults + coach drills only (later)

Accuracy is measured with `label_frames.py` (hand-clicked joints) → `evaluate_runs.py` (PCK, MPJPE,
correct_person_rate) → `plot_run_scores.py`. Data: `databases/sampleLandmarks.db` (not in git).
Critical frames = the arm swing, 20 frames before to 10 after ball contact (`utils.py` CRITICAL_FRAMES_*).
Label at least 3 frames in that window per rep; `label_frames.py` reminds you and checks reps with known contact frames.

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

## Tracking results on reps B, C, D (2026-12-15)

- Task 1 (detector only): yolov8n@640 vs yolo11s@1280 made little difference. With the original rule
(appearance match every frame) the crop went black from the approach/jump through the spike in all six
runs; in rep B it then switched to another player. Cause: the athlete's appearance during the jump stops
matching the standing enrollment views, so the match is rejected even though the track ID is still fine.
- Task 2 (identity rule only, yolo11s@1280, enroll 1 s, black when missing): new `keep_id` rule
(identity rule option 2, now the default) keeps the track ID while visible and re-acquires only people
near the last position with similar box height. Athlete found on frames / total:
  | Rep | Original rule | keep_id | keep_id notes (checked by eye) |
  |---|---|---|---|
  | B | 80/150, 3 ID switches (wrong player) | 149/150, 0 switches | right athlete throughout |
  | C | 75/180 | 147/180 | lost only when walker covers him after landing (13657–end) |
  | D | 127/180 | 141/180, 1 switch | lost 13757–13786 while walker blocks him; re-acquired correctly |

## Tracking results, rerun and scored (2026-12-16; details in `evaluation/tracking/TRACKING_LOG.md`)

- Tests 1 and 2 rerun with `evaluation/tracking/run_tracking_tests.py`: Test 1 reproduced within 1–2 frames.
Test 2 scored against the reference (share of frames on the athlete): keep_id B 98.0%, C 80.6%, D 77.2%,
spike visible in all, 0 wrong-person frames; original rule 38.7% / 41.7% / 69.4%, spike visible in none.
keep_id's black frames come after the spike: it re-acquires the athlete late (D) or never (C) after a walker passes.
- Test 3 (crop window): `feet15_fit` keeps the whole athlete in the crop on 100% of frames
(pad30 86–95%, plain feet15 70–100%), with the athlete ~15% smaller on the canvas. Pose on crops (2026-12-17),
mapped back through the JSON and scored against the 42 labeled frames in reps B/C/D: PCK@0.2 feet15_fit 0.827,
feet15 0.821, pad30 0.766 (gain mostly in rep B). feet15_fit is the default crop since 2026-12-17.
- MediaPipe needs the system package `libgles2` (installed 2026-12-17).
- Hand labels are backed up in git as `evaluation/labels/<video>_ground_truth.csv`
(`evaluation/labels/ground_truth_csv.py export|import`); 1213.mp4 has 66 labeled frames, 42 inside reps B/C/D.

## Next tasks, in order

Record every tracking test in `evaluation/tracking/TRACKING_LOG.md`, scored with `evaluation/tracking/check_crop_identity.py` against `evaluation/tracking/reference/`.

1. (done) Detector-only test: run `track_and_crop.py` (current yolo11s @1280) on reps B, C, D; note whether it

   stays on the athlete. Compare with the old yolov8n @640 results.
2. (done) Identity-logic test: add an option to keep the athlete's current track ID while it is visible and use the

   frozen-profile ReID only when the athlete is lost, restricted to people near the last position and of  
     similar size. Run B, C, D again with the detector unchanged.
3. (done) Save a per-frame crop window + athlete box (JSON) from `track_and_crop.py`, accounting for the

   letterbox offset, so pose landmarks from a crop can be mapped back to source-video coordinates and
      scored by `evaluate_runs.py` against labels on the original video. Add a feet-anchored 1.5× crop option  
      next to the current box + 30% padding, and compare.
    Status 2026-12-17: done (Test 3 in TRACKING_LOG.md). Labels are scored with `evaluate_runs.py`'s functions from
    `compare_crop_windows.py`; runs go into the database in Task 4.
4. (done) Pose on crops, stored in source coordinates under the source `video_id` and 1-based frame numbers,

   keeping MediaPipe's real visibility/presence (main.py currently overwrites them with 1.0); skip frames
      where the athlete was lost.
   Status 2026-12-17: done with `pose_on_crops.py`; runs 33 (feet15_fit, PCK@0.2 0.827) and 34 (pad30, 0.766) on
   reps B/C/D. `evaluate_runs.py` scores runs with `frame_ranges` only on labeled frames inside them.
5. (done) Smoothing test: save raw, smoothed (zero-lag low-pass, ~8 Hz to start), and outlier-removed-then-smoothed

   runs; pick the cutoff by lowest error on labeled frames.
   Status 2026-12-17: done. Lowest MPJPE: outlier removal (Hampel) + 6 Hz, run 43 (19.00 px vs raw 19.17; within noise).
   It halves jitter but adds ~1.7 px (+7%) to wrist/elbow error over the arm swing (20 frames before to 10 after
   contact; ~4 px right at contact). Next test suggested: smooth legs and arms differently.

## Conventions

- Never commit `.env`, `databases/`, `vbPracticeFilm/`, model weights (`*.pt`, `*.onnx`).
- `ROBOFLOW_API_KEY` comes from `.env` via python-dotenv. Roboflow model (NAS, run locally with the
`inference` package, no credits): `jonathans-workspace-s21jr/track-volleyball-players-j5snu-1-rfdetr-nas-t1--346e7a`,
classes "Significant Person", "Volleyball", "Hitter"/"Setter" (0 labels yet).
- If something needed to complete a task is missing from the system/env, immediately stop and notify the user. Do not improvise.
- Change one variable per experiment and record the result so it can be reported.
- `main.py` runs a pass on import; don't import it from other modules.
- When completing a task in the "Next Tasks" section, add "(done)" to the start of the line. Do not shorten the actual instructions for the task.
- Whenever something is modified in the repository, at the end of the output in the CLI include a summary of what was changed. Make sure to explicitly define anything you talk about before using a placeholder to describe it (for example, "a runner" refers to run_tracking_tests.py, a script that runs a test).
