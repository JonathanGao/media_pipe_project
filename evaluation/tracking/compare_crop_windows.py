"""
compare_crop_windows.py - compare crop-window options (e.g. pad30 vs feet15).

For each crop video + its JSON from track_and_crop.py, against a reference track (reference/):
  Framing (from the JSON crop windows and the reference athlete box)
    in_crop_pct     frames on the athlete where his whole box fits in the crop window
    top_cut         ... frames where the top of the box (head / raised hand) is cut off
    bottom_cut      ... frames where the feet are cut off
    spike_in_crop   frames around the spike (+-3) where the whole box fits
    athlete_px      median athlete height on the output canvas, in pixels (more = more detail)
  Pose (MediaPipe PoseLandmarker full, num_poses=1, the same thresholds as main.py options5)
    pose_pct        frames with a crop where a pose was found
    on_athlete_pct  ... where the landmarks, mapped back to the source video with the JSON,
                    sit on the reference athlete (median landmark inside his box)
    spike_pose      frames around the spike with a pose on the athlete
    mean_visibility MediaPipe's own visibility, averaged over landmarks and frames
  Accuracy against hand labels (evaluation/labels/<video>_ground_truth.csv, frames inside the rep),
  defined exactly as in evaluate_runs.py (its functions are reused):
    label_frames    labeled frames inside this rep
    pck_0_1/0_2     share of labeled joints within 0.1 / 0.2 torso lengths (missing pose = miss)
    mpjpe_px        mean joint error in source pixels, over joints that were predicted
    correct_person  labeled frames whose median joint error is within 0.5 torso lengths
    matched_joints / labeled_joints   for pooling reps (PCK hits are pck x labeled_joints)
The mapping back to the source is what Task 4 will use to store landmarks; landing on the
reference box checks it. A picture of the spike frame with the mapped landmarks is saved too.

Usage (from the repo root):
    python3 evaluation/tracking/compare_crop_windows.py --ref evaluation/tracking/reference/repB_reference.json \
        --run pad30=vbPracticeFilm/tracked/<pad30 video>.mp4 --run feet15=vbPracticeFilm/tracked/<feet15 video>.mp4 \
        --test test3_crop_window --rep repB
Appends one row per run to results/<test>_compare.csv. Add --no-pose to skip MediaPipe (pose
columns are then left empty); it is also skipped, with a message, if MediaPipe cannot load.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ROOT / "evaluation" / "labels"
RESULTS = HERE / "results"
MODEL = ROOT / "models" / "pose_landmarker_full.task"
SPIKE_WINDOW = 3
CUT_TOLERANCE = 0.03  # of box height: a few pixels of box outside the crop don't count as a cut
COLORS = [(0, 220, 0), (255, 0, 255), (0, 200, 255)]


def to_source(u, v, w):
    """Crop-video pixel -> source-video pixel, using one frame's JSON window."""
    return (w["crop_xyxy"][0] + (u - w["offset_xy"][0]) / w["scale_xy"][0],
            w["crop_xyxy"][1] + (v - w["offset_xy"][1]) / w["scale_xy"][1])


def inside(box, x, y, pad=0.0):
    bw, bh = box[2] - box[0], box[3] - box[1]
    return box[0] - pad * bw <= x <= box[2] + pad * bw and box[1] - pad * bh <= y <= box[3] + pad * bh


def make_landmarker():
    """MediaPipe pose landmarker, or None (with the reason printed) if it cannot load."""
    try:
        import mediapipe as mp
        return mp, _create(mp)
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"MediaPipe could not load, so pose columns are left empty: {exc}")
        return None, None


def _create(mp):
    o = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.6, min_pose_presence_confidence=0.8, min_tracking_confidence=0.6)
    return mp.tasks.vision.PoseLandmarker.create_from_options(o)


def load_labels(ref):
    """frame_number -> {idx: (x, y) normalized} for labeled frames inside the rep, or {}."""
    path = LABELS / f"{Path(ref['video_id']).stem}_ground_truth.csv"
    if not path.exists():
        return {}
    first, last = ref["frames"][0]["frame_number"], ref["frames"][-1]["frame_number"]
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            f = int(r["frame_number"])
            if r["video_id"] == ref["video_id"] and first <= f <= last:
                out.setdefault(f, {})[int(r["idx"])] = (float(r["x"]), float(r["y"]))
    return out


def score_labels(labels, preds, width, height):
    """PCK / MPJPE / correct person as evaluate_runs.py defines them. preds: frame -> {idx: (px, py)}."""
    import math
    import statistics
    import sys
    sys.path.insert(0, str(ROOT))
    from evaluate_runs import CORRECT_PERSON_TORSO_RATIO, _pixel_distance, _torso_length_px

    torsos = [t for t in (_torso_length_px(g, width, height) for g in labels.values()) if t]
    typical = statistics.median(torsos) if torsos else 0.25 * math.hypot(width, height)
    errors, hits1, hits2, total, correct = [], 0, 0, 0, 0
    for frame, gt in labels.items():
        torso = _torso_length_px(gt, width, height)
        thr = torso if torso is not None else 0.25 * math.hypot(width, height)
        pred = preds.get(frame, {})
        frame_err = []
        for idx, (gx, gy) in gt.items():
            total += 1
            if idx not in pred:
                continue
            px, py = pred[idx][0] / width, pred[idx][1] / height
            e = _pixel_distance(gx, gy, px, py, width, height)
            errors.append(e)
            frame_err.append(e)
            hits1 += e <= 0.1 * thr
            hits2 += e <= 0.2 * thr
        if frame_err and statistics.median(frame_err) <= CORRECT_PERSON_TORSO_RATIO * (torso or typical):
            correct += 1
    return {
        "label_frames": len(labels),
        "pck_0_1": round(hits1 / total, 3) if total else None,
        "pck_0_2": round(hits2 / total, 3) if total else None,
        "mpjpe_px": round(sum(errors) / len(errors), 1) if errors else None,
        "correct_person": f"{correct}/{len(labels)}",
        "matched_joints": len(errors),
        "labeled_joints": total,
    }


def score_run(video, ref, spike, use_pose=True):
    windows = json.load(open(Path(video).with_suffix(".json")))
    out_w, out_h = windows["output_wh"]
    by_frame = {f["frame_number"]: f for f in windows["frames"]}
    fps = windows["fps"]
    cap = cv2.VideoCapture(str(video))
    mp, lm = make_landmarker() if use_pose else (None, None)
    rows, spike_pts = [], None
    labels = load_labels(ref) if use_pose else {}
    label_preds = {}
    for i, r in enumerate(ref["frames"]):
        ok, img = cap.read()
        if not ok:
            break
        w = by_frame.get(r["frame_number"])
        box = r["target_xyxy"]
        row = {"i": i, "crop": bool(w and w["crop_xyxy"]), "on": False, "fits": None, "top": False,
               "bottom": False, "px": None, "pose": False, "pose_on": False, "vis": None}
        if row["crop"] and box:
            cx0, cy0, cx1, cy1 = w["crop_xyxy"]
            row["on"] = inside(box, (cx0 + cx1) / 2, (cy0 + cy1) / 2, pad=0.2)
            tol = CUT_TOLERANCE * (box[3] - box[1])
            row["top"] = box[1] < cy0 - tol
            row["bottom"] = box[3] > cy1 + tol
            row["fits"] = not (row["top"] or row["bottom"] or box[0] < cx0 - tol or box[2] > cx1 + tol)
            row["px"] = (box[3] - box[1]) * w["scale_xy"][1]
        if row["crop"] and lm is not None:
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                                      int(round(i * 1000 / fps)))
            if res.pose_landmarks:
                pts = [to_source(p.x * out_w, p.y * out_h, w) for p in res.pose_landmarks[0]]
                row["pose"] = True
                row["vis"] = float(np.mean([p.visibility for p in res.pose_landmarks[0]]))
                if box:
                    mx, my = np.median(np.array(pts), axis=0)
                    row["pose_on"] = inside(box, mx, my)
                if i == spike:
                    spike_pts = pts
                if r["frame_number"] in labels:
                    label_preds[r["frame_number"]] = dict(enumerate(pts))
        rows.append(row)
    if lm is not None:
        lm.close()

    on = [r for r in rows if r["on"]]
    crop = [r for r in rows if r["crop"]]
    near = [r for r in rows if abs(r["i"] - spike) <= SPIKE_WINDOW]
    pct = lambda n, d: round(100 * n / d, 1) if d else None
    summary = {
        "frames": len(rows), "with_crop": len(crop),
        "in_crop_pct": pct(sum(r["fits"] for r in on), len(on)),
        "top_cut": sum(r["top"] for r in on), "bottom_cut": sum(r["bottom"] for r in on),
        "spike_in_crop": f"{sum(bool(r['fits']) for r in near)}/{len(near)}",
        "athlete_px": round(float(np.median([r["px"] for r in on])), 0) if on else None,
        "pose_pct": pct(sum(r["pose"] for r in crop), len(crop)) if lm else None,
        "on_athlete_pct": pct(sum(r["pose_on"] for r in crop), len(crop)) if lm else None,
        "spike_pose": f"{sum(r['pose_on'] for r in near)}/{len(near)}" if lm else None,
        "mean_visibility": round(float(np.mean([r["vis"] for r in crop if r["vis"] is not None])), 3)
        if any(r["vis"] is not None for r in crop) else None,
    }
    if labels and lm is not None:
        summary.update(score_labels(labels, label_preds, windows["width"], windows["height"]))
    return summary, spike_pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", action="append", required=True, help="label=crop video path (JSON alongside)")
    ap.add_argument("--test", required=True)
    ap.add_argument("--rep", required=True)
    ap.add_argument("--no-pose", action="store_true", help="framing metrics only, no MediaPipe")
    args = ap.parse_args()

    ref = json.load(open(args.ref))
    tops = [f["target_xyxy"][1] if f["target_xyxy"] else float("inf") for f in ref["frames"]]
    spike = int(np.argmin(tops))

    src = cv2.VideoCapture(str(ROOT / ref["video"]))
    src.set(cv2.CAP_PROP_POS_FRAMES, ref["start_frame"] - 1 + spike)
    ok, spike_img = src.read()
    box = ref["frames"][spike]["target_xyxy"]
    cv2.rectangle(spike_img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 255), 2)

    out_rows = []
    for n, item in enumerate(args.run):
        label, video = item.split("=", 1)
        summary, pts = score_run(video, ref, spike, use_pose=not args.no_pose)
        row = {"test": args.test, "rep": args.rep, "setup": label, "spike_frame": spike, **summary}
        out_rows.append(row)
        print(row)
        color = COLORS[n % len(COLORS)]
        for x, y in pts or []:
            cv2.circle(spike_img, (int(x), int(y)), 6, color, -1)
        if args.no_pose or summary["pose_pct"] is None:  # no landmarks: draw the crop window
            w = next(f for f in json.load(open(Path(video).with_suffix(".json")))["frames"]
                     if f["frame_number"] == ref["start_frame"] + spike)
            if w["crop_xyxy"]:
                x0, y0, x1, y1 = w["crop_xyxy"]
                cv2.rectangle(spike_img, (x0, y0), (x1, y1), color, 4)
        cv2.putText(spike_img, f"{label}{'' if pts else ' (crop window)'}", (30, 60 + 50 * n),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.test}_compare.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        if new:
            w.writeheader()
        w.writerows(out_rows)
    pic = RESULTS / f"{args.test}_{args.rep}_spike_landmarks.jpg"
    cv2.imwrite(str(pic), cv2.resize(spike_img, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"Wrote {path.relative_to(ROOT)} and {pic.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
