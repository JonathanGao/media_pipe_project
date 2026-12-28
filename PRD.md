# PRD: volleyball spike feedback, v1 web MVP

This file is the plan: what to build and how to check each part is done. Follow it for scope and acceptance
checks. How to work in the repo (conventions, test reps, logging results): `CLAUDE.md`.
The mentor reviews a copy of this plan in Google Docs. Her comments are brought back here by hand, so this
file is always the current version.
The backend milestones follow the mentor's plan (Phase 1: data quality and feature extraction; Phase 2: movement
analysis, validation and backend finalization). Revised 2026-12-19 after an outside review, and 2026-12-28
after the first coach responses: v1 is now solo practice sets (see "Product principle").

## Summary
v1 is a web page for solo practice outside team practice. A player picks one action to work on (for example
their approach footwork, or a self-toss, approach and catch to practice timing), props their phone at the side,
and does a set of 10–20 reps. They upload the set and
get back a skeleton video, how each rep went, and one thing to focus on, based on what they did across the set,
not on one rep. They do the next set with that focus and see whether it improved. It is served from the GPU PC
and works in a phone's browser. Reviewing footage from team practice comes after v1, then a native app.

| Stage | Status | Result (reps B, C, D of 1213.mp4, 30 fps) |
|---|---|---|
| Track one athlete (`track_and_crop.py`, yolo11s @1280, `keep_id`) | Done | Spike visible 3/3; on athlete 98% / 81% / 77% of frames; 0 wrong-person frames |
| Crop (`feet15_fit`) | Done | Whole athlete in the crop on all 431 frames where he was tracked (B 147/150, C 145/180, D 139/180) |
| Pose on crop (`pose_on_crops.py`, MediaPipe full) | Done | PCK@0.2 0.827, median error 11.4 px, 42 labeled frames |
| Smoothing (`smooth_run.py`) | Tested | Outlier removal helps slightly; low-pass blunts the arm at contact |
| Solo test sets | Not filmed | Needed for every acceptance check from Milestone 2 on |
| Rep finding in a set | Not started | |
| Features, quality flags, phase segmentation | Not started | |
| Validated backend output (JSON) | Not started | |
| Web page | Not started | |
| Coach-defined metrics, fault rules, feedback writer (LLM) | Not started | |
| Coach input (Form 1) | 3 responses | All 3 rate approach timing and the last two steps as important |

Work order: backend first (data quality and measurement framework), film the solo test sets, then rep finding
and the first coach cue end to end (rhythm of the last two steps) with its set summary, then
segmentation/validation/JSON, the web page with the next-set loop, then the remaining cues and feedback.
Which metrics matter is decided with coaches, not by this PRD.

## Users
Players aged 15–17 who want more technical feedback than they get at practice and are willing to put in extra
work on their own. Survey (21 players, Sept 2026): all want more technical feedback; most record themselves but
only watch it themselves. v1 assumes they can find a small open space (a driveway, a backyard, a gym before
practice) and a way to prop a phone.

## Product principle (from coach input, 2026-12-27)
A college coach with 10+ years' experience told us drills mostly build reps and efficiency; what improves
technique is one-on-one time, a coach watching and saying how, when and why to move. Players who want extra reps
generally need to do so without that. v1 plays that coach for solo practice:
- **Sets, not single reps.** The player repeats one action 10–20 times, then gets feedback once. No checking the
  phone between reps.
- **Judge the set, not a fluke.** Feedback is based on what the player did across the set (the typical value and
  how many reps showed the fault), so one odd rep is not treated as a habit.
- **One focus.** Lead with the single most important cue, in a few words, with a one-line why. Other assessed
  cues are listed below it, collapsed.
- **Next set.** The next set keeps the same focus and shows whether it improved.
- **Drills are optional.** Shown only when a coach supplied one for that cue.
- **Wrong is worse than silent.** Abstain rather than guess.
- **Honest pitch:** a coach's eye for the extra work you do on your own, not a replacement for a coach.
This rests on one coach so far; check it with others (open questions).

## Goals and success metrics
**v1 is done when** a teammate films a set of 10–20 reps of one action on their phone, uploads it, and gets
either one coach-reviewed focus cue with its why, how many reps showed it and a replayable typical rep, or a
specific reason the cue couldn't be assessed; then does a second set, uploads it, and sees that cue compared with
the first set; and these outcomes have been shown on sets filmed in a different place from the test sets.

| Metric | How measured | Needs a coach? | v1 target |
|---|---|---|---|
| Agreement with coaches | v1's result on each set vs the coach's label for it, from the coach review below. Report raw counts: supported flags, contradicted flags, missed faults, abstentions | Yes (coach review) | Set after the pilot coach review and before scoring the held-out sets |
| Wrong feedback | Flags the coach labelled "not a habit" (contradicted flags), counted from the same labels | Yes (same review) | As close to 0 as possible; abstain rather than guess |
| Set-to-set comparison | v1's "improved / same / worse" on each pair of sets vs the coach's answer for the same pair, from the same review | Yes (same review) | Report counts; "couldn't compare" whenever either set wasn't judged |
| Rep finding | Reps found vs reps counted by hand, per set; missed and extra reps | No | Report per set; aim for every rep found and no extras |
| Coverage | Share of reps where each cue could be measured, and share of sets where it could be judged | No | Report per cue; set after the pilot |
| Arm pose accuracy | Wrist/elbow error during the arm swing, vs hand labels | No | Report it (raw now 23.9 px on practice footage) |
| Time to results | Upload done → feedback shown, one set of 20 reps, GPU PC | No | Measure; must be under 5 min, aim for 2 min |

**A habit** is a fault the player shows in most reps of the set, so a coach would correct them on it; a fault in
only one or two reps is not a habit. This is the coach's version of the app's rule, which fires only when the fault
shows in at least its share of the measured reps (for example 60%, set with the coach). The coach judges by eye and
does not count reps.

**One coach review gives all three coach metrics.** The coach watches each player's set 1 and set 2 back to back,
before seeing v1's output, and for each cue being tested answers three questions in one pass: set 1 (habit / not
a habit / can't judge), set 2 (the same), and set 2 compared with set 1 (better / same / worse / can't judge).
Agreement and wrong feedback come from the set labels; set-to-set comparison comes from the third answer. The
coach watches each video once and never labels the same footage twice.

## Scope
In v1:
1. Pick one action: approach footwork (no ball); full approach with jump and arm swing (no ball); or toss,
   approach and catch (the player tosses the ball high, approaches and jumps, and catches it at the top, in front
   of the hitting shoulder), which practices timing against the ball and reaching the ball high and in front.
   Coach C: a self-toss is good for warm-ups, timing and hand-to-ball contact, but not for learning where to take
   off, because its path differs from a set. So toss and catch never judges the take-off spot. A fourth, arm swing on its own (for example
   against a wall), only if coaches say it's worth practicing alone.
2. Filming setup: tips plus a framing check on the first seconds of the video (whole body visible, side-on).
3. Upload one set (10–20 reps, up to 5 min) or record it in the page, and pick the hitting arm. If more than one person appears, tap
   yourself once.
4. Find each rep in the set automatically and show each as a short video from its start to its landing; the
   player can remove a wrong one.
5. Track, crop and run pose on the player; skeleton drawn on the original video.
6. Turn landmarks into measurements over time, with per-frame quality flags; split each rep into phases
   (approach, preparation and takeoff, arm swing, landing) with simple rules.
7. Measure each cue on each rep, then judge the set: typical value, spread, and how many reps showed the fault.
8. Return everything as one validated JSON object read by the page and the feedback writer.
9. Flag faults with coach rules applied to the set, and return one focus cue (with its why, and a drill only if
   the coach gave one), written by an LLM from the fault records only.
10. Next set: the next upload in the same browser session keeps the focus and compares it with the last set.

Not in v1: reviewing team-practice footage (other players, a setter), cues that need a setter or a real hit
("loaded before the set" against a setter, contact on a hit ball), spike speed, progress across sessions, accounts, native app, other
skills (passing, setting, serving), a trained action-recognition model, training a
custom pose model, keeping files longer than 7 days.

## User flow
1. Open the page; pick what to work on. Each action says what it needs (space, a ball or not, room to jump) and
   which cues it checks.
2. Read the setup tips: phone propped at hip height, side-on, 4–6 m away; whole body in view from the first step
   to the landing; 60 fps if available. Do 10–20 reps, walking back to the same start mark each time.
3. Upload the set or choose to start recording, and pick the hitting arm. The page checks the first seconds: if the body isn't fully visible
   or the angle isn't side-on, it says how to fix the setup before the whole set is processed.
4. Wait; page shows progress.
5. "We found 15 reps": each rep plays as a short looping video from its start to its landing, so the player
   can see exactly what was counted as one rep; remove any that aren't real reps.
6. Results: "Next set, focus on…" with the coach's cue, a one-line why, how many reps showed it ("12 of 15") and
   a replay of a typical rep (or, if no fault, what was assessed and looked good); a strip of reps marked
   good / work on it / couldn't measure; the other cues below, each assessed or not assessed with the reason; a
   drill only where the coach gave one.
7. Next set: same action, same focus, hitting arm pre-filled. Results lead with the focus cue: improved / same /
   worse vs the last set, or "couldn't compare" with the reason.
8. Download skeleton video and feedback.

A rep's cue is not measured when anything it needs is uncertain inside its own evidence window: the player's
identity, an event's timing or the landmarks. A set's cue is not judged when too few reps were measured (minimum
set with coaches, for example 6, or half the set). The page says how to film the next set.

## Requirements
Each is done when its check passes on the solo test sets and on 2–3 held-out sets filmed somewhere else, never
used while building or tuning. Reps B, C, D of 1213.mp4 stay as extra checks for tracking and pose.

| ID | Requirement | Acceptance check |
|---|---|---|
| R1 | Upload MP4/MOV up to 5 min / ~1 GB, or record in the page with the phone's camera (stops at 5 min); pick action and hitting arm; reject other files with a clear message | Upload and recording both work from a phone browser; upload works from a laptop browser |
| R2 | Framing check on the first seconds: whole body visible and roughly side-on, else a specific fix shown before full processing. If more than one person is found, ask for one tap (same logic as `--tap`) | Badly framed test clips get the right message; a clip with a passer-by asks for a tap |
| R3 | Reuse `track_and_crop.py` (yolo11s @1280, `keep_id`, `feet15_fit`, black when lost) over the whole set | Player tracked through every rep of the test sets; results logged like `check_crop_identity.py` |
| R4 | Pose model choice: compare MediaPipe lite / full / heavy on the crops, scored on the hand labels, plus inference time per frame | Choice and numbers recorded in `POSE_LOG.md` |
| R5 | Reuse `pose_on_crops.py`: source coordinates, source frame numbers, timestamps, real visibility/presence, nothing on lost frames | Same PCK@0.2 as run 33 for MediaPipe full |
| R6 | Per-frame quality flags: low-visibility joint, no pose, player lost, player re-acquired (possible wrong person) | Every frame of the test sets flagged |
| R7 | Outlier removal on all joints; low-pass only on hips, knees, ankles, feet; arms not low-passed | Arm-swing error not worse than raw; leg jitter below raw |
| R8 | Measurement framework (below): registry, shared helpers, per-metric evidence windows, summaries, CSV/JSON fields, plots; 1–2 example measurements only, no final measurements until coaches are interviewed | Adding a measurement needs only its function, a registry entry and a test; a metric whose window has a lost frame or missing landmark returns not_measured with a reason |
| R9 | Rep finding: split the set into reps from the player's movement (approach start from forward hip speed, takeoff and landing from hip height; for toss and catch, starting at the toss), each with start and end frames. The page shows each rep as a short looping clip cut from the original video (start to landing, with the skeleton), and the player can remove a rep | Reps found match hand counts on every test set; no rep split in two or merged; each clip starts before the first step (or the toss) and ends after the landing |
| R10 | Events per rep: approach start, second-to-last step, last step, takeoff, jump peak, landing (and arm-swing events for the full-approach and toss actions), plus for toss and catch three ball events: toss release, ball apex and catch. Each has a source (auto / confirmed / unknown). Build first the events the first coach cue needs | Each automatic event within ±100 ms of the hand-marked time; unknowns counted, not guessed |
| R10b | Ball detection for toss and catch: find the one ball in each frame (detector class "sports ball" or the Roboflow model) and track it from toss to catch; frames where it isn't found are flagged, not filled in | Ball found on most frames from toss to catch on the test sets (report the share); ball events within ±100 ms |
| R11 | Set summary: per rep, each metric's value or not_measured; per set, median, spread (interquartile range), reps measured and reps showing each fault | Values for the test sets recorded and spot-checked against the skeleton video |
| R12 | Backend output: one JSON object per set as specified below (including `reps` and `faults` records), plus a schema file in the repo | Validates against the schema; reruns with the same version give identical output |
| R13 | Results page: skeleton video, rep strip, one focus cue with why, rep count and typical-rep replay, other cues assessed / not assessed with reasons, download | Works in a phone browser |
| R14 | Coach-defined rules (versioned file, each with an ID) applied to the set turn metrics into `faults` records. A rule fires only if enough reps were measured and the fault shows in at least its share of them (for example 60%, set with the coach). Each rule holds the cue, a one-line why, optional drills, a priority, the coach's ID (A, B, C…) and a credit type (word for word with name / own words, no name). Coach names live in a private file outside git | Every fault traces to a rule ID and version, per-rep values and the share of reps; a single bad rep never fires a rule on its own; an "own words, no name" rule never shows the coach's wording or name |
| R15 | LLM input generated only from `faults` records (cue, why, rep counts, any drills); no video in; cannot add faults; if its text fails validation, show the coach-written cue directly | Output names only recorded faults and their drills; a forced validation failure shows the coach text |
| R16 | Next set: the server keeps the last set's result for the browser session; the next set reuses its focus rule and reports improved / same / worse from the set medians (and the change in reps showing the fault), with a "same" band set by the measurement's noise and the sets' spread; "couldn't compare" if either set was not judged | On pairs of test sets, every comparison traces to two medians; a set not judged always gives "couldn't compare" |

## Measurements and metrics
Coaches decide which metrics matter; the pipeline supplies the measurements those metrics are built from.

> **Note: exact measurements are on hold.** We don't yet know what elite coaches will actually want, and we
> don't want to build on assumptions. Until the coach interviews are done, build the **measurement framework**
> (below) so that adding a measurement later is a small, contained change, not the measurements themselves.
> The candidate table further down is a starting list for those interviews, not a spec.

How metrics get defined:
1. Ask coaches what they look for in a spike, how they spot each on video, and what a player should practice alone.
2. For each cue, write which measurement and phase would show it, whether a side-on phone camera can see it, and
   whether it can be practiced without a ball.
3. Build only those metrics. Cues the camera can't measure reliably are listed as limitations, not guessed.

Measurement framework (build now):
- **One registry.** Each measurement is a small function plus a registry entry that declares its name, unit,
  the landmarks it needs, the hitting-arm side if any, the phases and the actions it applies to.
- **Evidence windows.** Each metric also declares the events and the time window (in ms around an event) it is
  judged on in each rep. It is eligible only if the player's identity, those events and those landmarks are all
  reliable inside that window; otherwise that rep returns not_measured with a reason (player lost, re-acquired,
  low visibility, event unknown, no standing-height baseline). Problems outside the window don't count.
- **Set level is generic.** The framework, not each measurement, computes the per-set median, spread, reps
  measured and reps past a threshold.
- **Everything else is generic.** The framework handles flagging frames where a required landmark is below the
  visibility threshold, per-phase summary statistics (min, max, peak, timing of the peak, % usable frames), the
  per-frame CSV columns, the JSON fields and the plots.
- **Adding a measurement** = one function + one registry entry + one test on a labeled frame. No changes to the
  summary, set-level, JSON, CSV or plotting code.
- **Enabled measurements** are listed in a config file and recorded in the output's `version.settings`.
- **Shared helpers** (angle between three landmarks, position relative to a landmark in standing heights,
  standing height) live in one place for future measurements to reuse.
- **Example measurements only:** the framework ships with 1–2 examples (e.g. elbow angle, knee flexion) to test
  it end to end and produce the Milestone 1 plots. They are marked as examples, are not product metrics, and may
  be replaced after the coach interviews.

Coach input so far (Form 1, 3 responses; cues paraphrased; who each coach is stays in the private Drive sheet):

| Coach | Level | Main cue | Can a side-on phone video show it? |
|---|---|---|---|
| A | College, 5–10 yrs | Last two steps get the hitter to the ball; bad sign: no body control in the air | Yes |
| B | High school, 2–5 yrs | Footwork; high elbow with a good draw back; hips pointing to the setter | Yes |
| C | College, 10+ yrs | Be fully loaded before the setter touches the ball. Also: arms match the leg drive, low to high, landing. A big jump doesn't mean a good attack | Not sure |

All three rate approach timing and the last two steps as important. Load depth, contact point and arm
extension: 2 of 3 important. Elbow height on the draw: 1 important, 2 sometimes.

Candidate measurements to discuss with coaches (not implemented yet; a value per frame, then summarized per
phase, per rep and per set):

| Measurement | Joints | Unit | Coach cues it could support | Without a ball? |
|---|---|---|---|---|
| Last-two-steps rhythm | Ankles, feet (step events) | ms, ratio of last to second-to-last step time; step length in standing heights | "Big, then quick" last two steps (coaches A, B, C). First cue for Milestone 2 | Yes |
| Arm lift vs leg drive | Both wrists, hips, knees around takeoff | ms between arm swing-up and leg extension | "Arms match the explosive moves" (coach C) | Yes |
| Elbow relative to shoulder | Hitting elbow, shoulder | standing heights | High elbow, draw (coach B) | Yes |
| Knee flexion | Hip, knee, ankle | degrees | Load before takeoff | Yes |
| Landing control | Ankles, hips | standing heights forward of takeoff, ms between feet | Two-footed, balanced landing; not drifting forward (coaches A, C) | Yes |
| Elbow angle | Hitting shoulder, elbow, wrist | degrees | Arm extension, swing shape | Yes |
| Shoulder line vs hip line | Both shoulders, both hips | degrees in the image | Torso rotation (limited in 2D) | Yes |
| Hip height | Both hips | standing heights | Jump height | Yes |
| Wrist relative to shoulder | Hitting wrist, shoulder | standing heights | Draw; contact point needs the ball | Partly |
| Approach start vs the toss | Approach start and last step vs ball apex | ms | Timing, "be loaded before the ball comes down" (coaches A, B, C; coach C agrees a self-toss works for timing) | Toss and catch |
| Catch at the top | Catch time vs jump peak; hand height at catch | ms; standing heights | Meeting the ball at the highest point | Toss and catch |
| Catch in front | Catching hand vs hitting shoulder at catch | standing heights | Contact point in front of the hitting shoulder | Toss and catch |
| Take-off spot vs the ball | Take-off position vs where the ball comes down | standing heights | Getting behind the ball. Not from a self-toss: its path differs from a set (coach C) | No: after v1 |
| Loading vs a real set | Arm backswing and approach events vs the setter's touch | ms | "Loaded before the setter touches the ball" (coach C) | No: after v1 |

- Jump height is reported, if at all, as jump height only. It is never used to judge the attack: coach C has
  seen players with very high verticals who can't hit hard.
- Standing height: median nose-to-ankle-midpoint distance while the player stands at the start mark before each
  rep. No baseline → metrics that need it return not_measured.
- Hitting arm: the arm the user picks at upload.
- Usable: a landmark counts on a frame only if its visibility ≥ 0.5 (tune on labeled frames); otherwise the
  frame is flagged, not filled in.
- Times, not frames: windows and tolerances are set in milliseconds so they mean the same at 30 and 60 fps;
  source frame numbers are kept for labeling and replay.
- 2D angles are measured in the image and equal the real joint angle only when the limb moves roughly parallel
  to the camera. Test sets are filmed side-on; comparisons are made between sets from the same position.
- Wrist/elbow values: outlier-removed, not low-passed (R7).

## Backend output
Input: video file, action (approach_footwork, full_approach, toss_catch), hitting arm, optional tap point,
removed reps, and for the next set the last set's result ID.
Output: one JSON object per set. The page reads all of it. The feedback writer's input is generated only from
the `faults` records and the `not_assessed` list. The annotated video (skeleton, crop window, rep numbers and
phase names on the original footage) is saved next to it; frame-by-frame data is also written as a CSV.

```json
{
  "version": {"code_commit": "f225897", "detector": "yolo11s @1280", "pose_model": "pose_landmarker_full", "rules_version": "2026-12-xx", "settings": {"enabled_measurements": []}},
  "input": {"video": "set1.mp4", "fps": 60, "width": 1920, "height": 1080, "action": "approach_footwork", "hitting_arm": "right", "tap": null, "removed_reps": []},
  "annotated_video": "set1_annotated.mp4",
  "frames": [
    {"frame": 120, "t_ms": 2000, "rep": 1, "crop_xywh": [0, 0, 0, 0], "athlete_box": [0, 0, 0, 0],
     "landmarks": {"right_ankle": [0.0, 0.0, 0.0]},
     "measurements": {"knee_flexion_deg": null},
     "flags": ["low_visibility:right_ankle"]}
  ],
  "reps": [
    {"rep": 1, "start_frame": 100, "end_frame": 340, "source": "auto",
     "clip": "set1_rep1.mp4",
     "events": {"last_step": {"frame": 250, "source": "auto"}, "takeoff": {"frame": 262, "source": "auto"}, "ball_apex": {"frame": null, "source": "unknown"}},
     "phases": [{"name": "approach", "start_frame": 100, "end_frame": 262, "duration_ms": 2700}],
     "metrics": {"<coach-defined metric>": {"value": null, "unit": "", "status": "not_measured", "reason": "last step unknown", "window_ms": [-500, 100], "evidence_frame": null}}}
  ],
  "set_summary": {"<coach-defined metric>": {"median": null, "iqr": null, "reps_measured": 0, "reps_total": 15, "reps_past_threshold": 0, "typical_rep": null}},
  "faults": [
    {"rule_id": "R-001", "rule_version": "1", "metric_id": "<metric>", "median": 0, "threshold": 0, "unit": "", "reps_showing": 12, "reps_measured": 15, "min_share": 0.6, "typical_rep": 7, "priority": 1, "cue": "<coach cue>", "why": "<one line>", "coach": "C", "credit": "own_words_no_name", "drill_ids": []}
  ],
  "focus": {"rule_id": "R-001", "kept_from_previous": false},
  "comparison": {"previous_result_id": null, "rule_id": "R-001", "previous_median": null, "median": null, "result": "couldn't compare", "reason": "no previous set"},
  "not_assessed": [{"rule_id": "R-002", "reason": "only 4 of 15 reps measured"}],
  "quality": {"usable_frames_pct": 0, "lost_frames": [], "reacquired_frames": [], "low_visibility_joints": {}},
  "limitations": ["Camera not side-on: elbow angle is a 2D projection"]
}
```
Values are placeholders showing the shape, not results. Field names may change in Milestone 3, but only
together with the schema file.

## Feedback and abstention rules
1. Faults come from rules, not the LLM. Each rule (written with a coach) has an ID and a version, and names a
   metric, a threshold, the share of reps that must show it, the coach's cue, a one-line why, a priority, the
   coach's ID and credit type and any drills the coach gave, in a versioned file. A rule that fires on the set
   writes a `faults` record.
2. Judge the set: a rule fires only when at least the minimum number of reps were measured and the fault shows
   in at least its share of them. One odd rep never fires a rule. Not enough reps measured → the rule is listed
   in `not_assessed` with the reason, which the page shows.
3. Evidence with every fault: the median, the threshold, "X of Y reps", and the typical rep (the one closest to
   the median), linked to that moment in the skeleton video.
4. One focus: the highest-priority fault leads ("Next set, focus on…"); at most 2 more are listed below it.
5. Next set: the focus stays the same rule until it no longer fires on a set or the player picks another cue.
   The comparison uses only that rule's metric on both sets; if either set wasn't judged, it says
   "couldn't compare" and why.
6. The LLM gets only text built from the `faults` records (cues, why, rep counts, listed drills), is told not to
   add faults, drills or numbers, and its output is checked against its input. If the check fails, the page
   shows the coach-written cue as it is. A rule marked "own words, no name" is always paraphrased and uncredited.
7. No faults → say so, show what was assessed, suggest the next thing to work on.
8. No medical or injury claims.

## Architecture
Browser (pick action, upload, arm choice, optional tap, rep review, results) → server on the GPU PC: framing check
→ track and crop → pose on crop → smooth → rep finding, events, phases, quality flags → per-rep metrics and set
summary (new) → coach-defined fault rules (new) → feedback writer (new) → LLM API (text in, text out) → results
page. One set at a time; all files for a set deleted after 7 days. Framework is the developer's choice (e.g.
FastAPI or Streamlit) but must call the repo's scripts as functions, not copies. A tunnel (Cloudflare Tunnel or
ngrok) gives testers a link while the PC is on. Speed: a 20-rep set must be back in under 5 min (aim 2 min), so
load the models once at server start, skip frames between reps where the player is standing still only if pose
quality allows, and log the time per stage.

## Privacy and safety
- Invited testers only; parent's permission for anyone under 18.
- Uploads and outputs stay on the server PC, never in git. All files for a set (original upload, skeleton
  video, CSV and JSON) are deleted after 7 days.
- Coach names, contact details and form answers stay in the private Drive sheet; the repo refers to coaches only
  as A, B, C. Names shown in the app for credited coaches come from a private file outside git.
- Only the player is analyzed; anyone else in the video is blurred or darkened in the skeleton video (v1 if
  feasible, else before wider testing).
- The LLM never receives video, images or names.
- Tunnel link shared only with testers. API keys in `.env` only.

## Evaluation
- Test sets: film 2–3 pairs of sets per action yourself (set 1, then set 2 with the focus cue in mind) (toss and catch: high enough that the whole ball path stays in view) (10–20 reps, side-on, 60 fps if possible), plus 2–3 held-out sets
  by a teammate somewhere else, never used while building or tuning. Hand-count the reps in each.
- Tracking: `check_crop_identity.py`-style checks per rep, not pooled; log in `evaluation/tracking/TRACKING_LOG.md`.
- Pose: `evaluate_runs.py`; log in `evaluation/pose/POSE_LOG.md`. Still to add: labeled frames from the solo
  sets; full-frame baseline on the same labeled frames (store it with the same `frame_ranges`); repeat labeling
  of ~10 frames for label consistency; bootstrap ranges on main numbers.
- Rep finding: reps found vs hand count per set; missed, extra, split and merged reps listed.
- Angles: automated angles vs angles calculated from hand-labeled joints on the same frames; mean and largest
  difference per angle.
- Events: hand-marked event frames per rep in a CSV per set (`rep, event, frame`); ms off per automatic event;
  unknowns counted.
- Failure cases: each failing set or rep written up with a frame, cause and whether fixable; these feed `limitations`.
- Coach review (one pass, see Goals): test and held-out sets are filmed in pairs (set 1 and set 2 by the same
  player). The coach watches each pair once, before seeing v1's output, and answers the three questions per
  cue. Report supported flags, contradicted flags, missed faults, abstentions and the pair comparisons as raw
  counts; "couldn't compare" counted separately. A short pilot (2–3 pairs) first; targets fixed after it and
  before the held-out sets are scored.

## Milestones (in order; dates once the application deadline is confirmed)
1. Data quality and measurement framework (R4–R8), and film the solo test sets. Deliverable: framework module
   plus plots for 3–5 reps from the example measurements, with phases shaded from hand-marked events, plus
   landmark confidence and missing frames, raw vs smoothed. Check: plots look right against skeleton videos;
   adding a dummy measurement touches only its function, registry entry and test.
2. Rep finding and the first coach cue end to end (R9, part of R10, R11): find the reps in each test set, then the
   rhythm of the last two steps (coaches A, B, C): its metric on every rep, the step events it needs, the set
   summary, its rule with cue and why, the `faults` record, the focus, and the not-assessed path. Check: reps
   found match hand counts; the cue is judged on each set with "X of Y reps" and a typical rep, or not judged with
   a specific reason; one forced bad rep in a good set does not fire the rule.
3. Segmentation, validation, backend output (R10–R12): remaining events and phases, summary statistics, full JSON;
   event labels, angle checks, the held-out sets, failure cases written up. Check: events within ±100 ms; JSON
   validates; reruns identical.
4. Web page and next set (R1–R3, R13, R16), reading the JSON. Check: a teammate does two sets end to end without
   help; time to results logged.
5. Toss and catch and more cues (R10b, R14, R15): ball detection and the ball events, the timing cues for toss
   and catch, the other coach cues, LLM feedback and its fallback. Check: every fault traces to a rule; no unlisted drill; credit types respected.
6. Results: the coach review (one pass over the set pairs), full-frame baseline, label consistency,
   held-out results, and the definition of done shown on sets filmed somewhere else.

In parallel from Milestone 1: keep collecting coach responses (Form 1, now also asking what they say to a player
between reps and what they would have a player practice alone), and follow up with coach C.

After v1: review of team-practice footage (other players, the setter; "loaded before the set" against a real
setter; finding the player's reps in a long video), then progress across sessions and a native app.

## Open questions
- What coaches say to a player between reps (the exact words the app should use)
- What coaches would have a player practice alone, and whether a standing arm swing (e.g. against a wall) helps
- Toss and catch vs toss and hit (into a net or wall): coach C says a self-toss helps hand-to-ball contact,
  which a catch doesn't practice; worth adding as an action?
- Whether other coaches agree that feedback on your own reps beats drills (so far one coach)
- How many reps a set needs, and what share of reps makes something a habit (start: 10–20 reps, 60%)
- What "loaded" means to coach C (for after v1)
- Which coach cues a side-on phone camera can measure reliably (torso rotation is the most doubtful)
- How the mentor wants 2D angle limits handled in validation and in what the app claims
- Which LLM, and its cost per set
- Frame rates of likely users' phones (60 / 120 / 240)
- Bystander blurring in v1 or later
- Product name and the "unlike existing alternatives" line, after checking existing apps
- Application date the demo is for
