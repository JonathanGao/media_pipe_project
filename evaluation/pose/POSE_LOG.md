# Pose experiments

Pose runs on the test reps of `vbPracticeFilm/1213.mp4` (B, C, D; see `evaluation/tracking/TRACKING_LOG.md`),
scored by `evaluate_runs.py` against the hand labels (`evaluation/labels/1213_ground_truth.csv`; 42 labeled
frames inside the reps). One entry per test, newest last. Change one thing per test.

## How to run
```bash
# crops: track_and_crop.py (default crop feet15_fit), one per rep; then one pose run over all three
python3 pose_on_crops.py vbPracticeFilm/tracked/<rep B crop>.mp4 <rep C crop>.mp4 <rep D crop>.mp4
python3 evaluate_runs.py --source-video vbPracticeFilm/1213.mp4
# watch a run: original footage with the stored skeleton drawn on, written to outputVids/ (not in git)
python3 pose_on_crops.py --video <crops>          # new run + videos
python3 pose_on_crops.py --draw-run 33 <crops>    # videos of a stored run only; runs no pose, stores nothing
```
In the videos: green = joints MediaPipe rates visible, hollow white = rated not visible, gray box = crop window,
red "ATHLETE LOST" / orange "NO POSE" = nothing stored for that frame.
`pose_on_crops.py` stores landmarks under video_id `1213.mp4` and source frame numbers, in source coordinates,
with MediaPipe's own visibility/presence, and nothing on frames where the athlete was lost. Its runs record
the frame ranges they cover (`frame_ranges` in settings_json); `evaluate_runs.py` scores only labeled frames
inside them, so labels elsewhere in the video don't count as misses.

## Metrics (`evaluate_runs.py`)
- **pck_0_2 / pck_0_1**: share of labeled joints within 0.2 / 0.1 torso lengths of the click (no pose = miss). Main number.
- **mpjpe_px**: mean joint error in source pixels, over joints that were predicted.
- **detection_rate**: labeled frames with a pose. **correct_person_rate**: labeled frames whose median joint error
  is within 0.5 torso lengths.

---

## Task 4: pose on crops stored in source coordinates (2026-12-17)

**What:** first runs from `pose_on_crops.py` (MediaPipe full, num_poses=1, detection 0.6 / presence 0.8 /
tracking 0.6 as main.py options5). Crops: keep_id, yolo11s @1280, reps B + C + D in one run per crop window.

| Run | Crop | PCK@0.1 | PCK@0.2 | MPJPE | Median error | Detection | Correct person |
|---|---|---|---|---|---|---|---|
| 33 | feet15_fit | **0.520** | **0.827** | **19.2 px** | 11.4 px | 40/42 | 39/42 |
| 34 | pad30 | 0.491 | 0.766 | 19.7 px | 11.8 px | 39/42 | 38/42 |

File: `task4_run_scores_1213.csv` (copy of `evaluation/run_scores_1213.csv`, which is overwritten on each evaluation).

**Checks**
- The scores equal Test 3's, which computed them without the database (`compare_crop_windows.py`), so storing and
  reading back changes nothing.
- Stored visibility is MediaPipe's (mean 0.75, none forced to 1.0); presence mean 0.99. 23 joints per frame
  (`utils.py` saved_joints). No landmarks on frames where the athlete was lost.
- Some x values are slightly above 1 (up to 1.12) in rep B, where the athlete is half out of the frame: MediaPipe
  estimates joints outside the image. Kept as they are.
- The misses that remain are mostly tracking: C has 3 labeled frames after the walker passes where the athlete is
  not re-acquired (black, so no pose).

**Next:** Task 5, smoothing test on run 33 (feet15_fit).

---

## Task 5: smoothing test (2026-12-17)

**Changed:** only the filter applied to run 33's stored joints (feet15_fit crops, reps B/C/D, MediaPipe full), with
`smooth_run.py 33`. Every run has the same frames, visibility and presence as run 33.
- **lp N Hz**: zero-lag low-pass, 2nd-order Butterworth at cutoff N Hz, run forward then backward (`filtfilt`).
  The video is 30 fps, so 15 Hz is the highest possible cutoff.
- **hampel**: outlier removal. A joint whose x or y is more than 3× the local spread from the 7-frame median is
  replaced by the median. It replaced 208 of 9,545 joint positions (2%), the largest a 250 px jump.
- Each continuous stretch of frames is filtered on its own; stretches under 10 frames stay raw (12 frames at the
  start of rep B, where the athlete is half out of frame). Gaps are not filled.

Scores (`evaluate_runs.py`, 42 labeled frames) plus two checks from `smoothing_breakdown.py 33`:
**jitter** = median frame-to-frame acceleration of all joints (shakiness), and **arm swing** = mean error of
wrists + elbows on labeled frames from 20 frames before to 10 frames after each rep's contact (the whole swing):
67 labeled arm joints, on frames −12, −8, −3, 0, +2, +10 from contact in each rep (no labels yet from −20 to −13).

| Run | Filter | MPJPE | PCK@0.2 | PCK@0.1 | Jitter | Arm swing |
|---|---|---|---|---|---|---|
| 33 | raw | 19.17 px | 0.827 | 0.520 | 8.05 px | **23.9 px** |
| 35 | hampel | 19.11 px | **0.832** | 0.518 | 7.82 px | **23.9 px** |
| 36 / 37 | lp3 / hampel+lp3 | 20.46 / 20.15 | 0.787 / 0.794 | 0.461 / 0.461 | 2.72 / **2.58** | 30.7 / 29.8 |
| 38 / 39 | lp4 / hampel+lp4 | 19.67 / 19.28 | 0.800 / 0.806 | 0.488 / 0.495 | 3.40 / 3.22 | 27.8 / 26.9 |
| 40 / 41 | lp5 / hampel+lp5 | 19.48 / 19.03 | 0.806 / 0.815 | 0.518 / 0.520 | 3.91 / 3.71 | 26.7 / 25.7 |
| 42 / 43 | lp6 / hampel+lp6 | 19.50 / **19.00** | 0.802 / 0.813 | 0.518 / 0.518 | 4.33 / 4.15 | 26.6 / 25.6 |
| 44 / 45 | lp8 / hampel+lp8 | 19.78 / 19.22 | 0.806 / 0.815 | 0.510 / 0.512 | 5.17 / 4.93 | 27.5 / 26.3 |
| 46 / 47 | lp10 / hampel+lp10 | 19.97 / 19.45 | 0.808 / 0.817 | 0.499 / 0.501 | 6.26 / 5.91 | 27.5 / 26.5 |
| 48 / 49 | lp12 / hampel+lp12 | 19.83 / 19.46 | 0.811 / 0.821 | 0.510 / 0.514 | 7.49 / 7.10 | 26.1 / 25.5 |

Files: `task5_run_scores_1213.csv` (evaluate_runs ranking), `task5_smoothing_breakdown.csv` (jitter, arm swing).
(First version of this check used ±5 frames around contact, 33 arm joints: raw 30.5 px, hampel + 6 Hz 34.8 px.
Widened 2026-12-17 to −20/+10 frames because the whole swing matters.)
Videos (not in git): `outputVids/*_pose_run33.mp4` (raw) and `*_pose_run43.mp4` (hampel + 6 Hz), per rep.

**What happened**
- On labeled frames, smoothing barely matters: MPJPE ranges 19.0–20.5 px. 3 Hz is clearly too strong (worst on
  every measure); 5–12 Hz are within ±0.5 px of raw, which is noise on 42 frames.
- Outlier removal helps a little and consistently: with it, MPJPE is 0.3–0.5 px lower at every one of the 7 cutoffs
  (arm swing error 0.6–1.2 px lower too), and alone it has the best PCK@0.2. Alone, it doesn't change the arm swing.
- The low-pass trades jitter for arm accuracy: hampel + 6 Hz halves jitter (8.05 → 4.15 px) but adds ≈1.7 px (+7%)
  to the wrist/elbow error over the swing; every cutoff adds some (12 Hz +1.6 px, 3 Hz +5.9 px). The cost is largest
  at contact itself (±5 frames: +4 px, +14%): at 30 fps the arm moves so fast there that the filter averages in the
  frames before and after; in the rep B video the smoothed arm stops short of the hand.
- Caveat: 42 labeled frames (18 inside the swing windows), 30 fps footage.

**Pick (the task's rule, lowest error on labeled frames):** outlier removal + 6 Hz (run 43, MPJPE 19.00 px). But it
lowers the hitting arm at contact, which matters for the contact-height metric. Suggested next test (one
variable): smooth by body part: hampel + 6 Hz for hips, knees, ankles and feet (approach timing, takeoff, jump
height), hampel only for shoulders, elbows and wrists (arm pull-back, contact height). Filming at 60 fps
(as planned) should also let a higher cutoff keep the arm swing.
