# CLAUDE.md

Notes for Claude Code working in this repo. Keep this file current when decisions change.
What to build and how each part is checked: `PRD.md`. This file says how to work here and what to do next.

## The project
A volleyball spike coaching tool for solo practice. A player picks one action (approach footwork, full approach
with arm swing, or toss, approach and catch), films a set of 10–20 reps from the side, and gets one thing to
focus on, judged across the whole set so one odd rep doesn't count as a habit. Then they do another set and see
whether it improved. v1 is a web page; a native app comes later.

I'm relatively new to this: when you use a term for the first time (git, ML or Roboflow jargon), explain it in
a sentence. Before writing code for a task, tell me your plan and which existing scripts you'll reuse.

## Pipeline and status
| Step | Script | Status |
|---|---|---|
| Track + crop one athlete | `track_and_crop.py` (yolo11s @1280, BoT-SORT, `keep_id`, `feet15_fit` crop, per-frame crop window JSON) | Done on team-practice footage |
| Pose on the crop | `pose_on_crops.py` (MediaPipe PoseLandmarker; source coordinates, real visibility) | Done: PCK@0.2 0.827, median error 11.4 px on 42 labeled frames |
| Smoothing | `smooth_run.py` (outlier removal + zero-lag low-pass) | Tested: low-pass only on legs; it blunts the arm swing |
| Accuracy checks | `label_frames.py` (hand labels, `--frames`, `--range-s`) → `evaluate_runs.py` (PCK, MPJPE, by `frame_ranges`); `check_crop_identity.py` for tracking | In use; results in `evaluation/pose/POSE_LOG.md`, `evaluation/tracking/TRACKING_LOG.md` |
| Solo-set demo on CPU (task 0) | `app.py` (Streamlit page) on `spike/`: `pose_video.py` → `reps.py` → `steps.py` → `measurements.py` (registry) → `set_summary.py` + `rules.json` → `clips.py`, run by `pipeline.py` | Works on one set, IMG_3772 (30 fps): 7/7 reps, arm swings rejected. Cutoff not set: pending coach review |

Test reps from team practice (1213.mp4, 30 fps; tap = pixel on the athlete in the first frame). Still used to
check tracking and pose; solo test sets (PRD, Evaluation) are needed for everything from Milestone 2 on.

| Rep | Seconds | Frames | Tap (x, y) | Stress case |
|---|---|---|---|---|
| B | 298.8–303.8 | 8965–9114 | 1870, 680 | starts half out of frame |
| C | 450.3–456.3 | 13510–13689 | 1540, 800 | person walks in front of camera at the end |
| D | 457.5–463.5 | 13726–13905 | 1635, 700 | player with ball crosses during the pass |

## Next tasks, in order
0. **CPU demo (now, on the laptop without a GPU), for the mentor and the MIT application due Jan 4.** A thin,
   honest end-to-end slice of v1, built so it becomes the real thing rather than throwaway code:
   - One action: approach footwork. One cue: "big step, then quick-quick" (rhythm of the last two steps).
   - Solo set, so skip the detector and tracker: run MediaPipe pose on the full frame (`num_poses=1`), downscaled
     to 720p if needed, on CPU. Log the time per stage. If someone else walks into frame, say so rather than guess.
   - Find the reps from hip movement (approach start, takeoff, landing). Cut each rep as a short clip with the
     skeleton drawn on.
   - Measure the last-two-steps rhythm on every rep; summarize the set (median, reps measured, reps past the
     threshold). The threshold is provisional, set from my own sets, and shown as "provisional, pending coach
     review" wherever it appears.
   - Streamlit page run locally: upload a set, pick hitting arm, see the gallery of rep clips (all playing at once,
     tap to leave one out), then the focus card ("X of Y reps"), a typical rep, and a second set compared with the
     first. Match the mockup's screens where it's cheap.
   - Put the measurement, rep finding and set summary in modules the PRD milestones can keep (registry-style, as
     PRD's measurement framework describes), not in the page code.
   - Check: on 2–3 sets I film, reps found match my hand count, and the result for each set is either judged with
     "X of Y reps" or not judged with a specific reason.
   - Status 2026-12-28: built and checked on IMG_3772.MOV only (7 full approaches; the rep-finder and step limits were
     tuned on it, so new sets are the real test). Run `streamlit run app.py`; tests `python3 -m pytest tests`; foot
     plants vs marks `python3 -m evaluation.events.check_events`. Results go to `demo_data/` (git-ignored).
   - Still to do: a coach judges the rep clips, then set `threshold` (and `same_band`, for comparing sets) in
     `spike/rules.json`; film more sets at 60 fps.
1. Then follow the milestones in `PRD.md` from Milestone 1, back on the GPU PC, adding the tracker for sets with
   other people in frame.

## Conventions
- Never commit `.env`, `databases/`, `vbPracticeFilm/`, uploaded or test videos, model weights (`*.pt`, `*.onnx`).
- Coaches are referred to only as Coach A, B, C in the repo. Names, contact details and form answers stay in my
  private Drive; credited names for the app come from a private file outside git.
- `ROBOFLOW_API_KEY` comes from `.env` via python-dotenv. Roboflow model (NAS, run locally with the `inference`
  package, no credits): `jonathans-workspace-s21jr/track-volleyball-players-j5snu-1-rfdetr-nas-t1--346e7a`.
- Install packages inside the venv with `python3 -m pip`.
- Change one variable per experiment and record the result so it can be reported.
- `main.py` runs a pass on import; don't import it from other modules.
- Never present a provisional threshold or sample text as a coach's judgment.
