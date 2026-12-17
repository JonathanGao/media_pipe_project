# Tracking experiments

Does `track_and_crop.py` stay on the selected athlete through a whole rep? One entry per test,
newest last. Change one thing per test so each result has a clear cause.

## How to run a test
Since Test 3, one command reruns a whole test with no clicking (a tap point replaces the click; the
taps and setups are listed at the top of the script):
```bash
python3 evaluation/tracking/run_tracking_tests.py test2_identity     # or no name = all tests
python3 evaluation/tracking/run_tracking_tests.py --reuse test2_identity   # rescore existing videos only
```
It runs `track_and_crop.py` on reps B, C and D (enrollment first second, black when missing, frames
exactly as in `reference/`), then scores each crop video with `check_crop_identity.py` two ways:
- `sift`: finds the crop in the source frame by image matching and checks the crop's centre (Test 1 method).
- `window_json`: reads the JSON that `track_and_crop.py` now writes next to each video and checks whether
  the box the tracker followed overlaps the reference athlete best (IoU >= 0.5). No image matching, so
  no blur mis-flags, and it works for crops that are not centred on the athlete (feet-anchored crops).
  **Use this one as the main number.** It judges who was followed, not how well the crop is framed;
  framing is measured by `compare_crop_windows.py` (Test 3).

Then spot-check frames flagged `X` or `?` by eye, fix wrong flags in the per-frame CSV (with a note),
and add an entry below. The runner will not overwrite a per-frame file with notes unless given `--force`.

To run one video by hand:
```bash
python3 evaluation/tracking/check_crop_identity.py --crop vbPracticeFilm/tracked/<video>.mp4 \
    --ref evaluation/tracking/reference/repB_reference.json --test <testN_name> --rep repB --label <what changed> \
    [--windows vbPracticeFilm/tracked/<video>.json]
```

Crop videos are not in git (too large). They stay in `vbPracticeFilm/tracked/`; back that folder up.

## Test reps (1213.mp4, 30 fps)

| Rep | Seconds | Source frames | Spike frame (in clip) | Stress case |
|---|---|---|---|---|
| B | 298.8–303.8 | 8965–9115 | 89 (≈3.0 s) | athlete starts half out of frame |
| C | 450.3–456.3 | 13510–13690 | 80 (≈2.7 s) | someone walks in front of the camera at the end |
| D | 457.5–463.5 | 13726–13906 | 111 (≈3.7 s) | player with a ball crosses in front during the pass |

`reference/` holds where the athlete is in every frame of these reps. It came from a prototype tracker
(yolo11s @1280 + ByteTrack, re-acquiring only near the last position) and was checked by eye. It is a
reference, not hand-labeled ground truth.

## Metrics
- **pct_on_athlete**: share of frames centred on the athlete. Not 100% even when perfect: the athlete is
  sometimes hidden or walks out of shot at the end of a clip.
- **spike_visible**: whether the athlete is shown in the frames around the spike (the most important moment).
- **wrong_person**: frames centred on someone else. Worse than black, because pose would analyse the wrong player.

---

## Test 1: detector size (2026-12-15)

**Changed:** `YOLO_DETECT_WEIGHTS` yolov8n → yolo11s, `YOLO_IMGSZ` 640 → 1280 (commit 89fd767).
Everything else as on `player_tracking_test` (BoT-SORT + frozen-appearance ReID, enrollment 1 s, black).

| Rep | Setup | On athlete | Black | Wrong person | Spike visible |
|---|---|---|---|---|---|
| B | yolov8n @640 | 32.5% | 94 | 3 | no |
| B | yolo11s @1280 | 38.4% | 71 | **18** | no |
| C | yolov8n @640 | 40.9% | 107 | 0 | no |
| C | yolo11s @1280 | 41.4% | 106 | 0 | no |
| D | yolov8n @640 | 68.5% | 48 | **9** | no |
| D | yolo11s @1280 | 69.1% | 54 | 0 | no |

Files: `results/test1_detector_summary.csv`, `results/test1_detector_perframe.csv`
(frames corrected by eye are marked in the `note` column).

**What happened**
- In all six runs the crop goes black from the approach or jump through the spike (B ≈2.8–3.9 s,
  C 2.5 s to the end, D ≈3.5–4.2 s).
- Rep B, yolo11s: after losing the athlete it locked onto a different player (gray shirt holding a ball)
  for ≈0.6 s (3.9–4.5 s).
- Rep D, yolov8n: while the athlete was hidden behind the walker, the crop showed the walker (≈1.0–1.3 s).
  yolo11s went black there, which is the correct behaviour.

**Conclusion:** the bigger detector removed one wrong-person error (D) but added another (B) and did not fix
the main failure. The athlete is dropped when his appearance changes during the approach and jump (arms up,
motion blur), so he no longer matches the profile enrolled in the first second. The identity logic is the
problem, not the detector. Keep yolo11s @1280 (it handled the occlusion in D correctly) and change one thing next.

**Next:** Test 2, identity logic: follow the athlete's track ID while it is visible; use the frozen appearance
profile only to re-acquire after he is lost, and only among people near his last position and of similar size.

---

## Test 1 rerun: detector size (2026-12-16)

**Changed:** nothing. Same setups as Test 1 (original identity rule `appearance_every_frame`, pad30 crop),
rerun with `run_tracking_tests.py` to check the result is repeatable. Clips now end on the reference's last
frame (150 / 180 / 180 frames; Test 1 had one extra frame per clip).

| Rep | Setup | On athlete | Black | Wrong person | Spike visible | Test 1 (on / black / wrong) |
|---|---|---|---|---|---|---|
| B | yolov8n @640 | 34.7% | 93 | 1 | no | 32.5% / 94 / 3 |
| B | yolo11s @1280 | 38.7% | 70 | **19** | no | 38.4% / 71 / 18 |
| C | yolov8n @640 | 41.1% | 106 | 0 | no | 40.9% / 107 / 0 |
| C | yolo11s @1280 | 41.7% | 105 | 0 | no | 41.4% / 106 / 0 |
| D | yolov8n @640 | 68.9% | 47 | **9** | no | 68.5% / 48 / 9 |
| D | yolo11s @1280 | 69.4% | 53 | 0 | no | 69.1% / 54 / 0 |

Method `window_json` after by-eye corrections; `sift` gives the same numbers within 2 frames (both are in
the CSVs). Files: `results/test1_detector_rerun_summary.csv`, `results/test1_detector_rerun_perframe.csv`.

**What happened:** Test 1 reproduces to within a frame or two. The same failures appear at the same moments: the
crop goes black from the approach through the spike in all six runs; B yolo11s follows the gray-shirt
player with a ball (frames 116–133); D yolov8n shows the walker while the athlete is hidden (frames 30–38).
By eye: D frames 40–45 (yolov8n) and 44–45 (yolo11s) are false flags (athlete visible next to the walker).
B yolov8n frames 85–87: the tracker had the athlete, but the smoothed crop window lagged after a gap, so frame
85 shows him only at the edge (marked off-centre). Cause: the box smoothing restarts from the old window when
the *same* track ID returns after a gap (it resets only on an ID change). Not seen in keep_id runs; worth
fixing later.

**Conclusion:** Test 1's conclusion stands: the detector is not the problem; the identity rule is.

---

## Test 2: identity rule (2026-12-16)

**Changed:** identity rule only, `appearance_every_frame` (original) → `keep_id` (keep the track ID while it is
visible; re-acquire by appearance only among people near the last position with similar box height).
Detector yolo11s @1280, pad30 crop.

| Rep | Rule | On athlete | Black | Wrong person | Spike visible |
|---|---|---|---|---|---|
| B | original | 38.7% | 70 | **19** | no |
| B | keep_id | **98.0%** | 1 | 0 | **yes** |
| C | original | 41.7% | 105 | 0 | no |
| C | keep_id | **80.6%** | 33 | 0 | **yes** |
| D | original | 69.4% | 53 | 0 | no |
| D | keep_id | **77.2%** | 39 | 0 | **yes** |

Files: `results/test2_identity_summary.csv`, `results/test2_identity_perframe.csv`.

**What happened**
- keep_id shows the athlete through the whole approach, jump and spike in all three reps, with no wrong-person
  frames. The tracker's own counts match 2026-12-15 (found 149/150, 147/180, 141/180).
- Its black frames all come after the spike, when a walker covers the athlete. The reference shows he
  reappears after about 0.3 s (C from frame 156, D from frame 38), but keep_id re-acquires him only in D, at
  frame 61 (≈0.8 s late), and never in C. So most of those frames are misses, not hidden frames.
- C frame 145: the followed box drifts onto the walker for one frame as he covers the athlete (by eye: crop
  mostly shows the walker; marked off-centre).

**Conclusion:** keep_id fixes the main failure (losing the athlete during the jump) and adds no wrong-person
frames. Keep it as the default. Next tracking weakness: slow re-acquisition after an occlusion (after the spike,
so it matters less for metrics).

---

## Test 3: crop window (2026-12-16)

**Changed:** crop window only. yolo11s @1280, keep_id, so tracking is identical in every run (identity
scores are the same for all three: B 98.0%, C 80.6%, D 77.2%, spike visible in all).
- `pad30`: athlete box + 30% padding (current default)
- `feet15`: height = 1.5 × standing height (median box height over the last 3 s), bottom 5% below the feet,
  shaped like the 480×640 canvas, slid (not shrunk) to stay inside the frame
- `feet15_fit`: feet15, but the window grows or slides so it always contains the athlete's current raw box +5%

Every crop video now has a JSON next to it with, per source frame: the crop window in source pixels, the
letterbox offset and scale on the canvas, and the athlete box. `source_x = crop_x1 + (u - offset_x) / scale_x`
maps a crop pixel back to the source video (this is what Task 4 needs).

Framing, from `compare_crop_windows.py --no-pose` (frames where the crop is on the athlete):

| Rep | Crop | Whole athlete in crop | Top cut | Feet cut | Spike ±3 frames whole | Athlete height on canvas |
|---|---|---|---|---|---|---|
| B | pad30 | 85.7% | 3 | 2 | 7/7 | 496 px |
| B | feet15 | 70.3% | 24 | 12 | 7/7 | 406 px |
| B | feet15_fit | **100%** | 0 | 0 | 7/7 | 406 px |
| C | pad30 | 93.2% | 0 | 0 | 7/7 | 487 px |
| C | feet15 | 100% | 0 | 0 | 7/7 | 402 px |
| C | feet15_fit | **100%** | 0 | 0 | 7/7 | 402 px |
| D | pad30 | 95.0% | 0 | 0 | 7/7 | 482 px |
| D | feet15 | 81.8% | 0 | 3 | 7/7 | 420 px |
| D | feet15_fit | **100%** | 0 | 0 | 7/7 | 420 px |

"Cut" = the reference athlete box sticks out of the crop window by more than 3% of its height.
Files: `results/test3_crop_window_compare.csv`, `results/test3_crop_window_summary.csv` (identity),
`results/test3_crop_window_rep{B,C,D}_spike_landmarks.jpg` (crop windows drawn on the spike frame).

**What happened**
- pad30's misses are at the sides: the smoothed box lags when the athlete runs (B, C, D approach), and in B
  a few frames cut the raised arm (77–79) or feet (16–17).
- Plain feet15 was worse in B and D. B: the athlete runs toward the camera (box 310 → 630 px in ≈1 s), and the
  3 s median "standing height" lags behind, so the window is shorter than he is (top cut, frames 21–44).
  D: smoothing lag on landing cuts the feet (118–120).
- feet15_fit removes both problems: the whole athlete is in the crop on every frame of all three reps. Cost:
  he is ≈15% smaller on the canvas than with pad30 (≈410 vs ≈490 px tall). His size also stays steadier
  (pad30's window grows and shrinks with the box as the arms go up).

**Pose on the crops (2026-12-17)**, after installing `libgles2` so MediaPipe loads. MediaPipe full, `num_poses=1`
(main.py options5 thresholds). Landmarks are mapped back to the source video through the JSON and scored against
the hand labels in `evaluation/labels/1213_ground_truth.csv` (labeled frames inside each rep: B 14, C 15, D 13,
including each spike frame), using `evaluate_runs.py`'s own functions, so PCK, MPJPE and correct person mean the same
as there. Labels are scored straight from the CSV; nothing is written to the database (storing runs is Task 4).

| Rep | Crop | Pose found | Pose at spike ±3 | PCK@0.1 | PCK@0.2 | MPJPE | Correct person |
|---|---|---|---|---|---|---|---|
| B | pad30 | 92.6% | 6/7 | 0.500 | 0.769 | 19.9 px | 13/14 |
| B | feet15 | 81.9% | 7/7 | 0.500 | 0.906 | 16.2 px | 14/14 |
| B | feet15_fit | 87.9% | 7/7 | **0.550** | **0.931** | **15.1 px** | 14/14 |
| C | pad30 | 100% | 7/7 | 0.412 | 0.697 | 23.9 px | 12/15 |
| C | feet15 | 99.3% | 7/7 | 0.418 | 0.703 | 23.5 px | 12/15 |
| C | feet15_fit | 99.3% | 7/7 | 0.418 | **0.715** | 23.9 px | 12/15 |
| D | pad30 | 97.2% | 7/7 | 0.567 | 0.840 | **15.5 px** | 13/13 |
| D | feet15 | 99.3% | 7/7 | 0.600 | **0.860** | 16.1 px | 13/13 |
| D | feet15_fit | 97.9% | 7/7 | 0.600 | 0.840 | 19.0 px | 13/13 |
| **All** | pad30 | | | 0.491 | 0.766 | 19.7 px | 38/42 |
| **All** | feet15 | | | 0.503 | 0.821 | 18.5 px | 39/42 |
| **All** | feet15_fit | | | **0.520** | **0.827** | 19.2 px | 39/42 |

PCK@0.2 = share of labeled joints within 0.2 torso lengths of the click (a missing pose counts as a miss).
"Pose found" is over all frames with a crop; the other columns are over labeled frames only. Files:
`results/test3_crop_window_compare.csv`, `results/test3_crop_window_rep{B,C,D}_spike_landmarks.jpg` (mapped
landmarks of all three crops drawn on the spike frame: they land on the athlete, so the mapping works).

- The difference is mostly rep B (the athlete runs toward the camera): pad30 missed the pose on one labeled
  frame (148 of 160 joints predicted) and was further off on others; PCK@0.2 0.769 vs 0.931 for feet15_fit.
- C and D are close to a tie. In D, feet15_fit's MPJPE is higher (19.0 vs 15.5 px) with equal PCK@0.2, so a few
  joints are further off; not looked into yet.
- C's 3 wrong-person frames are the same for every crop: labeled frames after the walker passes, where keep_id
  has not re-acquired the athlete (black), so they are tracking misses, not crop misses.
- Caveat: 42 labeled frames is a small sample; differences of a few PCK points are within noise.

**Conclusion:** feet15_fit is the best crop window: it is the only one that never cuts the athlete, and it has the
best pooled PCK (0.520 / 0.827 vs pad30's 0.491 / 0.766), the gain coming from the hardest rep (B). The smaller
athlete on the canvas did not cost accuracy. Made the default in `track_and_crop.py` (2026-12-17).
`run_tracking_tests.py` still pins pad30 for Tests 1 and 2, so their reruns stay comparable.

