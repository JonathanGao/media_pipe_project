# Tracking experiments

Does `track_and_crop.py` stay on the selected athlete through a whole rep? One entry per test,
newest last. Change one thing per test so each result has a clear cause.

## How to run a test
1. Run `track_and_crop.py` on reps B, C and D of `vbPracticeFilm/1213.mp4` (times below),
   enrollment option 2 (first second), missing-player output 1 (black).
2. For each crop video:
   ```bash
   python3 evaluation/tracking/check_crop_identity.py --crop vbPracticeFilm/tracked/<video>.mp4 \
       --ref evaluation/tracking/reference/repB_reference.json --test <testN_name> --rep repB --label <what changed>
   ```
3. Spot-check frames flagged `X` or `?` by eye, fix any wrong flags in the per-frame CSV (with a note),
   and add an entry below.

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
