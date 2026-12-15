# media_pipe_project

Pose landmark processing with MediaPipe. Processed videos are saved under `outputVids/`. Landmark data, ground-truth labels, and pose speed-benchmark rows are stored in `databases/sampleLandmarks.db`.

## Key terms

These names appear throughout this README. Each one is introduced here before any later section uses it.

| Name | What it is |
| --- | --- |
| `processVideo` | The main function in `main.py` that opens a video, runs MediaPipe, draws the skeleton, writes an output video, and saves landmarks to the database. The last line of `main.py` calls it. |
| `MODEL_PATHS` | Dictionary in `utils.py` containing the paths to every `.task` model under `models/`, keyed by the former `main.py` variable names. Processing and benchmark scripts use this shared dictionary. |
| Options variables (`options1`, `options2`, …) | Top-level variables in `main.py`. Each one is a MediaPipe options object that picks the model file (lite / full / heavy / holistic) and confidence settings for a run. Pass one of them as the options argument to `processVideo`. |
| `analyze_timestamps` | Optional argument to `processVideo`. When set, only frames inside the given time window(s) are analyzed, drawn, and written to the output. Values are in **milliseconds**. When omitted (`None`), the whole video is processed. |
| `video_id` | The source video's filename, e.g. `3672TrackingCropped.mp4`. The same string is stored on every `runIds`, `landmarks`, `ground_truth`, and `pose_speed_benchmarks` row for that video. |
| `ModelSettings` | One object's worth of joint rules for a pose model, defined in `utils.py`. `MEDIAPIPE_SETTINGS` is the MediaPipe layout: which joints are saved, which joints you click, how the skeleton is drawn, and which joints form the torso for scoring. |
| `ACTIVE_MODEL` | Which layout the scripts use. It is `"mediapipe"` today. `get_model_settings()` returns that object. A future model (for example YOLO) would be another `ModelSettings` chosen here. |
| Settings tag | A compact, underscore-joined summary of *how* a run was configured. Built by `_build_run_tag` in `utils.py`. Full explanation in the next subsection. |
| Filename helpers | Shared naming in `utils.py`: `sanitize_filename_component`, `join_filename_stem`, `build_media_filename`, `unique_filename_component`. Pose output names and tracked player crops both use these. |
| Ground truth (GT) | Joint positions you click by hand in `label_frames.py`. Evaluation compares each run's landmarks against these clicks. |

### Filename helpers

Every filesystem stem piece (player names, options labels, model tags) goes through the same rules in `utils.py`:

| Helper | Role |
| --- | --- |
| `sanitize_filename_component` | Keep letters, digits, and hyphens (so tags like `ts57000-90000` stay unchanged); turn every other character into `_`; collapse repeats; strip edge `_`. Optional `max_len` (player names use 40). |
| `join_filename_stem` | Sanitize each piece and join with `_`. |
| `build_media_filename` | `join_filename_stem` plus a suffix such as `.mp4`. |
| `unique_filename_component` | Like sanitize, but appends `_2`, `_3`, … if that slug is already used. |

`_build_run_tag` and `_with_run_settings_in_path` (used when `processVideo` writes under `outputVids/`) build their stems with these helpers. `track_and_crop.py` uses the same helpers for its source, timeframe, enrollment, missing-behavior, player-name, detector-weights, and image-size segments.

### Settings tag

The settings tag answers: "which MediaPipe task, which weights file, and which confidence / pose-count options did this run use?" It does **not** include the video name or the options variable name (`options3`). Those sit in front of it in the output filename.

`processVideo` builds the tag once per run and uses it in three places:

1. **Output filename** — appended after `_output_`, so two runs of the same clip with different settings don't overwrite each other.
2. `runIds.model_version` — so evaluation charts can label each bar with the setup that produced it.
3. **Chart labels** — `plot_run_scores.py` reads `model_version` and shows it under `run {id}`.

It is built by reading the landmarker class and the options object you passed in, then joining pieces with `_`:

```text
{ModelClass}_{model_file}_{np...}_{det...}_{pres...}_{trk...}_{optional ts...}
```

Worked example for `options3` (lite Pose Landmarker, 4 people, no time window):

```text
PoseLandmarker_pose_landmarker_lite_np4_det0p60_pres0p80_trk0p60
│              │                      │   │       │       └─ min_tracking_confidence = 0.60
│              │                      │   │       └─ min_pose_presence_confidence = 0.80
│              │                      │   └─ min_pose_detection_confidence = 0.60
│              │                      └─ num_poses = 4
│              └─ stem of models/pose_landmarker_lite.task
└─ landmarker class passed to processVideo (poseLandmarker)
```

Rules of thumb:

- Pieces are included only when that setting exists on the options object. Pose Landmarker gets `np` / `pres` / `trk`; Holistic gets `lm` / `hand` / `face` instead (see Optional / model-specific tags below).
- Confidence values use `p` for the decimal point (`0.60` → `0p60`) so the string is safe as a filename.
- If you pass `analyze_timestamps`, a `ts...` piece is added at the end (for example `ts57000-90000`). If you omit it, that piece is left out and the whole video was processed.
- Changing an options variable in `main.py` and re-running produces a **new** tag. Evaluation treats that as a different setup.

The settings tag is a short label, not a full dump of every option. The complete options object (including defaults you didn't set by hand) is stored separately as JSON in `runIds.settings_json`.

### `analyze_timestamps` forms

All values are milliseconds from the start of the video:

| Form | Meaning |
| --- | --- |
| `None` (omit the argument) | Analyze the whole video |
| `1500` | Analyze the nearest frame around 1500 ms |
| `(1000, 3000)` | Analyze every frame from 1000 ms through 3000 ms |
| `[1000, 2500]` | Analyze the nearest frame around each listed time |
| `[(1000, 3000)]` | Same as a single range |
| `[1000, (2000, 2500)]` | Mix of single times and ranges |

Example call that only processes one window:

```python
processVideo(
    film3672TrackingCroppedVideoName,
    film3672TrackingCroppedOutputPath,
    poseLandmarker,
    options3,
    filmVideoPath,
    analyze_timestamps=(57000, 90000),
)
```

## Output filename key

Each run builds a filename in two layers: a base name that identifies the clip and which options variable you used, then the **settings tag** (everything after `_output_`) that describes the actual MediaPipe setup:

```text
{video_name}_{options_variable}_output_{settings_tag}.mp4
```

### Example

```text
3672TrackingCropped_options3_output_PoseLandmarker_pose_landmarker_lite_np4_det0p60_pres0p80_trk0p60.mp4
└── base name ──────────────┘       └── settings tag ─────────────────────────────────────────────┘
```

| Segment | Meaning |
| --- | --- |
| `3672TrackingCropped` | Source video name (stem of the file passed as `videoPath`) |
| `options3` | Name of the options variable from `main.py` that was passed to `processVideo` (see Key terms). Left out if the options weren't stored in a top-level variable. Older output files don't have this segment. |
| `output` | Rest of the base output name you passed in |
| `PoseLandmarker` … `trk0p60` | The settings tag (see Key terms). Broken down piece by piece below. |
| `PoseLandmarker` | MediaPipe task class (`PoseLandmarker` or `HolisticLandmarker`) |
| `pose_landmarker_lite` | `.task` model file stem (weights used) |
| `np4` | `num_poses=4` (max people to detect; Pose Landmarker only) |
| `det0p60` | `min_pose_detection_confidence=0.60` |
| `pres0p80` | `min_pose_presence_confidence=0.80` (Pose Landmarker only) |
| `trk0p60` | `min_tracking_confidence=0.60` (Pose Landmarker only) |

### Confidence formatting

Decimals use `p` instead of `.` so filenames stay filesystem-safe:

- `0.60` → `0p60`
- `0.80` → `0p80`

### Optional / model-specific tags

These appear only when that option exists on the chosen model, or when `analyze_timestamps` was passed to `processVideo` (see Key terms):

| Tag | Setting |
| --- | --- |
| `lm0p70` | `min_pose_landmarks_confidence` (Holistic) |
| `hand0p70` | `min_hand_landmarks_confidence` (Holistic) |
| `face0p70` | `min_face_detection_confidence` (Holistic) |
| `ts57000-90000` | One analyzed time window from `analyze_timestamps`, in milliseconds |
| `ts1000-1000_5000-5000` | Multiple analyzed times / windows from `analyze_timestamps` |

If `analyze_timestamps` is omitted, there is no `ts...` segment and the whole video is processed.

## Track → crop → pose

Use this when a full practice clip has several people and you want MediaPipe to see **one player per video** (`num_poses=1`).

1. **Track and crop** (YOLOv8 person detection + BoT-SORT with a dedicated ReID encoder). No full-frame tracking video is saved—only the selected-player crops:

```bash
python3 track_and_crop.py
```

- Pick a source video, then optionally enter start and end times. Times accept seconds (`90`) or clock format (`1:30`).
- Choose how long the initial, trusted appearance profile is enrolled: selected frame, first second, first three seconds, until first loss, or all four as separate comparison runs.
- Choose whether uncertain frames are black (`black`) or continue showing the last crop location (`hold`).
- In the selection window, use `a` / `d` or left / right to move one frame; use `w` / `s` or up / down to jump one second. Changing frames clears current clicks.
- Click one or more person boxes and press Enter.
- Type a name for each player before tracking runs. Names are sanitized with the shared filename helpers (unsafe characters become `_`; duplicates get `_2`, …).

The selected player's initial appearance profile is frozen after enrollment. Later detections are compared with that frozen profile; they are not added to it. This prevents an incorrect switch from teaching the tracker that the wrong person is the target.

### What `botsort_reid.yaml` does

`track_and_crop.py` passes [`botsort_reid.yaml`](botsort_reid.yaml) to
Ultralytics on every `model.track(...)` call. The file pins the BoT-SORT
configuration used to assign a persistent track ID to each detected person, so
tracking behavior does not silently change when Ultralytics updates its default
settings.

- `tracker_type: botsort` selects BoT-SORT.
- `track_high_thresh`, `track_low_thresh`, and `new_track_thresh` control which
  detections can update an existing track or start a new one.
- `track_buffer: 120` keeps a lost track available for 120 frames, giving the
  tracker time to reconnect someone after a temporary obstruction or missed
  detection.
- `match_thresh` and `fuse_score` control detection-to-track association using
  location, overlap, and detection confidence.
- `gmc_method: sparseOptFlow` compensates for camera movement, which is useful
  for handheld or panning volleyball footage.
- `with_reid: True` enables appearance-based re-identification.
  `yolo26n-reid.onnx` supplies the appearance embeddings and is downloaded by
  Ultralytics on first use. `proximity_thresh` and `appearance_thresh` govern
  when location and appearance are strong enough to associate identities.

The YAML configures BoT-SORT itself. The additional
`REID_RECONNECT_SIMILARITY`, `REID_AMBIGUITY_MARGIN`, and enrollment logic in
`track_and_crop.py` form a second safeguard specifically for the player you
clicked: they compare active BoT-SORT embeddings against that player's frozen
initial profile before accepting a new track ID.

### `track_and_crop.py` terminal-output key

- `Froze Alex's initial appearance profile (4 sample(s), first 1 second)` — enrollment is complete. Those samples are now the permanent identity reference for this run.
- `ReID reconnected Alex: id1 -> id12 (initial-profile similarity 0.62)` — this is a switch from one BoT-SORT ID to another. The new ID passed the frozen-profile confidence and ambiguity checks. It does not prove the switch is correct, so review the resulting crop.
- `frame 500: Alex->id12` — the periodic status line says ID 12 was confidently accepted on that frame.
- `frame 500: Alex->id12 (missing 37f)` — no current detection confidently matches Alex. `37f` is the number of frames since the last accepted match. The output is black or holds the previous crop according to the startup choice.
- `Warning: never matched a BoT-SORT id for: Alex` — the clicked box could not be associated with an initial track.
- `Bound Alex to track id 12` — the last stored ID when processing ended. This is not a guarantee that every frame was matched.
- `QFontDatabase: Cannot find font directory ...` — an OpenCV/Qt font warning; it does not indicate a tracking failure.

### Tracked-crop filename key

Tracked crops are written under `vbPracticeFilm/tracked/`:

```text
{source}_{optional timeframe}_{enrollment}_{missing behavior}_{player}_{detector}_{imgsz}.mp4
```

Example:

```text
TheSpikeTORQVB_0s-10s_enroll_1s_black_Alex_yolo11s_imgsz1280.mp4
```

- `TheSpikeTORQVB` — source-video stem.
- `0s-10s` — optional requested timeframe; omitted for the whole video.
- `enroll_frame`, `enroll_1s`, `enroll_3s`, or `enroll_until_lost` — trusted appearance-enrollment policy.
- `black` or `hold` — output behavior while no identity is confidently accepted.
- `Alex` — sanitized player name.
- `yolo11s` — stem of `YOLO_DETECT_WEIGHTS` in `track_and_crop.py` (`yolo11s.pt`). The file suffix is dropped so the weights name stays one piece.
- `imgsz1280` — `YOLO_IMGSZ` passed to detection and tracking. Changing either constant changes this ending, so two runs of the same player do not overwrite each other.

Choosing “all four” writes four files, one for each enrollment policy, and processes the video four times. A tracked filename becomes the `video_id` used by later labeling and evaluation.

2. **Pose** — point `processVideo` at a crop with `options4` or `options5` (`num_poses=1`). [`main.py`](main.py) already has example constants `trackedVideoPath`, `filmTrackedExampleVideoName`, and `filmTrackedExampleOutputPath` (change the player slug to match the name you typed).

```python
processVideo(
    filmTrackedExampleVideoName,
    filmTrackedExampleOutputPath,
    poseLandmarker,
    options5,
    trackedVideoPath,
)
```

The drawn output under `outputVids/` still follows the usual  
`{video}_{options}_output_{settings_tag}.mp4` pattern, with every segment sanitized by the same helpers.

## Accuracy evaluation (3672)

Three scripts, three jobs:

| Script | What it does |
| --- | --- |
| `label_frames.py` | You click joints. Those clicks are saved in the database as ground truth. |
| `main.py` | MediaPipe runs on the video. Predicted joints are saved in the database. An output video is also written under `outputVids/` so you can watch it — that file is **not** used for scoring. |
| `evaluate_runs.py` | Loads your clicks and every saved run for that video from the database, then scores them. |
| `plot_run_scores.py` | Turns the score CSV into a chart. |

**Important:** `evaluate_runs.py` never opens an output video. When it asks which video to use, pick the **original** source clip (the same one you labeled and processed), e.g. `vbPracticeFilm/3672TrackingCropped.mp4`. It uses that name as `video_id` to find rows in the database. If you processed the clip three times with different options, one evaluate run scores all three sets of landmarks — not by reading three files in `outputVids/`, but by reading three runs in the `landmarks` table.

Output videos can have different filenames (settings tags) or lengths (timestamp windows). That does not matter for evaluation.

### 1. Label ground truth

```bash
python3 label_frames.py
```

The script lists the videos in the project folder (skipping `outputVids/`, since those have skeletons drawn on them) and asks which one to label. Enter its number, or type a path relative to `media_pipe_project/`, e.g. `vbPracticeFilm/3672TrackingCropped.mp4`. Enter `q` to quit.

To skip the prompt, pass the video directly:

```bash
python3 label_frames.py \
  --video vbPracticeFilm/3672TrackingCropped.mp4 \
  --video-id 3672TrackingCropped.mp4 \
  --num-samples 30
```

Controls:

| Key / action | Meaning |
| --- | --- |
| Left click | Place the current joint |
| `s` | Skip this joint |
| `u` | Undo last joint on this frame |
| `r` | Reset the frame |
| `n` | Save frame and go to next sample |
| `q` | Save current frame and quit |

Default joints: shoulders, elbows, wrists, hips, knees, ankles (12). Coordinates are stored normalized (0–1).

**Important:** the `--video-id` you store (defaults to the filename) must match the `video_id` `processVideo` used when recording landmarks for that clip. Otherwise evaluation won't find matching runs.

### 2. Process setups you want to compare

Set the input constants in the final block of `main.py`, then run it. The
`POSE_COMPARISON_OPTIONS` tuple processes Lite (`options4`), Full (`options5`),
and Heavy (`options7`) with the same settings and saves each run under the same
`video_id`.

### 3. Evaluate

This step only **scores** data already in the database. It does not label joints and it does not read `outputVids/`.

```bash
python3 evaluate_runs.py
```

The script lists videos under `media_pipe_project/` (skipping `outputVids/`) and asks which **original** source clip to score. That choice sets `video_id` (defaults to the file’s name). The source file itself is only opened to read width and height so coordinates can be turned into pixels.

It then checks that:

- The file exists and can be opened with a valid size
- The path is not under `outputVids/`
- Ground-truth clicks exist for that `video_id`
- At least one `main.py` run exists for that `video_id`

If any check fails, it prints the problems and stops without writing a CSV.

To skip the prompt:

```bash
python3 evaluate_runs.py \
  --source-video vbPracticeFilm/3672TrackingCropped.mp4 \
  --video-id 3672TrackingCropped.mp4
```

Results go to `evaluation/run_scores_<video_id without extension>.csv`. Pass `--output-csv` to choose a different path.

A run with no overlapping labeled joints is warned and ranks poorly / empty.

### Metrics

| Metric | Meaning | Better |
| --- | --- | --- |
| **MPJPE** | Mean pixel distance between your ground-truth click and the model joint (matched joints only) | Lower |
| **median_error_px** | Middle joint error in pixels. A few wrong-player frames barely move it, unlike MPJPE | Lower |
| **PCK@0.1** | Fraction of labeled joints within 0.1 × torso length of the ground-truth click | Higher |
| **PCK@0.2** | Same with 0.2 × torso length | Higher |
| **detection_rate** | Fraction of labeled frames where the run has any pose | Higher |
| **correct_person_rate** | Fraction of labeled frames where the skeleton was on the labeled player (median joint error within 0.5 × torso length) | Higher |

Torso length = shoulder midpoint → hip midpoint from ground truth on that frame. Missing predictions count as PCK misses and are excluded from MPJPE.

Ranking order: higher `pck_0_2`, then lower `mpjpe_px`, then higher `detection_rate`.

### 4. Visualize

```bash
python3 plot_run_scores.py
```

Turns every `evaluation/run_scores_*.csv` into a matching PNG in `evaluation/` (e.g. `run_scores_3672TrackingCropped.png`), with one bar per run for PCK, mean and median joint error, and detection and correct-person rate. Rank 1 is at the top. Pass specific CSV paths to plot only those, or `--show` to also open the chart in a window.

## Pose speed benchmark (Lite vs Full vs Heavy)

`benchmark_pose_speed.py` times **inference only** for three models on the **same** decoded frames:

1. MediaPipe Pose lite (`pose_landmarker_lite.task`, `num_poses=1`)
2. MediaPipe Pose full (`pose_landmarker_full.task`, `num_poses=1`)
3. MediaPipe Pose heavy (`pose_landmarker_heavy.task`, `num_poses=1`)

It prints ms/frame and estimated FPS, then stores **one database row per model** in `pose_speed_benchmarks` (see Database below). Rows from the same script run share a `batch_id`. This is a **speed test only**; use `evaluate_runs.py` for accuracy. It does not write pose landmarks or change `main.py`.

```bash
python3 benchmark_pose_speed.py
```

Pick a source video when prompted (same picker as labeling/evaluation). A few overlay preview frames may be written under `outputVids/benchmark_previews/`.

## Database (`databases/sampleLandmarks.db`)

The SQLite database has four tables. All of them are created automatically by `ensure_tables()` in `sqlManager.py` the first time any script writes to the database, so you never need to create them by hand.

- `runIds`: one row per processing run (which video, which model setup).
- `landmarks`: the joint positions MediaPipe predicted during each run.
- `ground_truth`: the joint positions you clicked by hand in `label_frames.py`.
- `pose_speed_benchmarks`: one row per model timed by `benchmark_pose_speed.py` (speed only; not used by evaluation).

`evaluate_runs.py` compares `landmarks` against `ground_truth`, and uses `runIds` to label each run in the results.

### `runIds`

Each call to `processVideo` in `main.py` inserts one row into this table before it reads the first frame, then uses the returned `run_id` for every landmark it saves. The row is written even if no pose is ever detected, or if you stop the run early with Ctrl+C, so some runs may have few or no landmarks.

| Column | Meaning |
| --- | --- |
| `run_id` | Unique number for the run, assigned automatically (1, 2, 3, ...). Links to `landmarks.run_id`. |
| `video_id` | Filename of the source video that was processed, e.g. `IMG_3672.MOV`. |
| `model_version` | The run's settings tag (see Key terms), built by `_build_run_tag` in `utils.py`, e.g. `PoseLandmarker_pose_landmarker_full_np4_det0p60_pres0p80_trk0p60`. Uses the same format as the output filename key above. Runs recorded before this was added only store the class name (`PoseLandmarker`). |
| `created_at` | When the run started, set automatically by SQLite (UTC). |
| `settings_json` | Every option the landmarker was created with, as JSON, built by `_collect_run_settings` in `utils.py`. Includes the model class, model file, running mode, every confidence and other option on the options object, and `analyze_timestamps` when it was set. Empty for runs recorded before this column was added. `evaluate_runs.py` copies it into the results CSV. |

### `landmarks`

`processVideo` writes these rows while it loops over the video. For every analyzed frame where MediaPipe finds a pose, it saves one row per joint, per detected person. Frames outside `analyze_timestamps` (when that argument was set) are skipped, and so are frames with no pose detected.

Only the joints in `MEDIAPIPE_SETTINGS.saved_joints` are saved (23 of MediaPipe's 33). The eye, ear, and mouth points (indices 1–10) are not stored.

| Column | Meaning |
| --- | --- |
| `run_id` | Which run produced this row (matches `runIds.run_id`). |
| `video_id` | Source video filename, same value as in `runIds`. |
| `person_id` | Position of the person in MediaPipe's results for that frame (0 = first person). This is **not** a stable identity: person 0 on one frame may be a different athlete on the next frame. Always 0 when `num_poses=1`. |
| `frame_number` | Frame count within the video, starting at 1 for the first frame. |
| `timestamp` | Frame time in milliseconds, read from OpenCV. |
| `idx` | Which joint this is, as a MediaPipe `PoseLandmark` index (11 = left shoulder, 25 = left knee, etc.). |
| `x`, `y` | Joint position as a fraction of the frame width and height (0 = left/top edge, 1 = right/bottom edge). Values can fall slightly outside 0–1 when MediaPipe estimates a joint that is off-screen. |
| `z` | MediaPipe's estimated depth relative to the hips, on roughly the same scale as `x`. Smaller values are closer to the camera. Less reliable than `x` and `y`. |
| `visibility`, `presence` | Always `1.0` in the current code. `main.py` overwrites MediaPipe's real scores with 1.0 so that `draw_landmarks` draws every joint, and the overwrite happens before the row is saved. These columns do not currently hold confidence information. |

A row is identified by `(run_id, person_id, frame_number, idx)`, so each joint can appear only once per person, per frame, per run.

### `ground_truth`

`label_frames.py` writes these rows. When you press `n` or `q`, it deletes any existing labels for that frame and then saves one row for each joint you clicked. Joints you skipped with `s` are not saved. Labeling the same frame again replaces the old labels.

| Column | Meaning |
| --- | --- |
| `video_id` | Video the labels belong to. Defaults to the video filename, or whatever you pass with `--video-id`. Must match `landmarks.video_id` for evaluation to find the runs. |
| `frame_number` | Frame count within the video, starting at 1, so it lines up with `landmarks.frame_number`. |
| `timestamp_ms` | Frame time in milliseconds, read from OpenCV. |
| `idx` | Which joint you clicked, as a `PoseLandmark` index (same numbering as `landmarks.idx`). |
| `x`, `y` | Where you clicked, as a fraction of the frame width and height (same scale as `landmarks.x` and `landmarks.y`). |

A row is identified by `(video_id, frame_number, idx)`, so there is at most one label per joint per frame.

### `pose_speed_benchmarks`

`benchmark_pose_speed.py` inserts these rows after it finishes timing. Each timed model in one script invocation gets its own row; they share a `batch_id` so you can compare them as a group. These rows are independent of `runIds` / `landmarks`.

| Column | Meaning |
| --- | --- |
| `benchmark_id` | Unique number for the row, assigned automatically. |
| `batch_id` | Groups every model timed in the same script run (lite, full, and heavy all share one batch). |
| `video_id` | Filename of the source video that was timed, e.g. `IMG_3677Cropped.mp4`. |
| `model_name` | Which model was timed: `mediapipe_pose_lite`, `mediapipe_pose_full`, or `mediapipe_pose_heavy`. |
| `device` | Where inference ran (`cpu` or `cuda`). |
| `width`, `height` | Frame size used for the timed run. |
| `frames_timed` | Frames included in the average (after discarding the warmup frames). |
| `warmup_frames` | How many leading frames were skipped so load / first-frame cost does not dominate. |
| `total_inference_ms` | Sum of per-frame inference times for the timed frames. |
| `mean_ms_per_frame` | Average inference milliseconds per timed frame. |
| `estimated_fps` | `1000 / mean_ms_per_frame`. |
| `frames_with_detection` | Timed frames where at least one person was found (sanity check). |
| `created_at` | When the row was inserted (UTC). |

Example query:

```sql
SELECT batch_id, video_id, model_name, device, mean_ms_per_frame, estimated_fps, frames_timed
FROM pose_speed_benchmarks
ORDER BY batch_id DESC, mean_ms_per_frame;
```
