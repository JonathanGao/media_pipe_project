"""
check_crop_identity.py - check, frame by frame, whether a crop video from track_and_crop.py shows
the right athlete, by finding where each crop came from in the original video and comparing that
with the athlete's position in a reference track (evaluation/tracking/reference/).

Usage (from the repo root):
    python3 evaluation/tracking/check_crop_identity.py \
        --crop vbPracticeFilm/tracked/<crop video>.mp4 \
        --ref evaluation/tracking/reference/repB_reference.json \
        --test test2_identity --rep repB --label yolo11s_imgsz1280_trackfirst

It prints a summary and appends to evaluation/tracking/results/<test>_perframe.csv and
<test>_summary.csv (created if missing).

Per-frame status:
    athlete       crop is centred on the athlete
    black         black frame (tracker not confident)
    wrong_person  crop is centred on someone else
    off_center    crop is centred on nobody
    unclear       the crop couldn't be located in the source frame (often heavy motion blur),
                  or the athlete is hidden in the reference

How it locates a crop (method "sift", the default): SIFT features (distinctive image points) in the crop are matched to the
source frame, and RANSAC fits the scale + shift that maps one onto the other. Spot-check flagged
frames by eye: the check can occasionally mis-flag a frame right after the athlete reappears.

With --windows <crop video>.json (written by track_and_crop.py next to each crop video), it reads
each frame's crop window and the box the tracker followed from that file instead (method
"window_json"): no image matching, so no mis-flags from blur. A frame is "athlete" when the followed
box overlaps the reference athlete box best (IoU >= 0.5, IoU = overlap area / combined area),
"wrong_person" when it overlaps someone else best. This works for any crop shape, including the
feet-anchored crop, whose centre sits above a crouched athlete. Black = no crop window that frame.

Assumes the crop video starts at the reference's first frame and runs at the source frame rate,
which is how track_and_crop.py writes it when given the reference's start time.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SPIKE_WINDOW = 3  # frames each side of the spike frame that must show the athlete


def content_box(frame):
    """Bounding box of the non-black (non-letterbox) part of a crop, or None if all black."""
    m = frame.max(axis=2) > 12
    rows = np.where(m.mean(1) > 0.02)[0]
    cols = np.where(m.mean(0) > 0.02)[0]
    if len(rows) < 10 or len(cols) < 10:
        return None
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def locate(crop_gray, src_gray, sift, matcher):
    """Centre of the crop in source-frame pixels (src_gray is half size), or None."""
    k1, d1 = sift.detectAndCompute(crop_gray, None)
    k2, d2 = sift.detectAndCompute(src_gray, None)
    if d1 is None or d2 is None or len(k1) < 8:
        return None
    good = [m for m, n in matcher.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    M, mask = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=4)
    if M is None or mask is None or mask.sum() < 8:
        return None
    h, w = crop_gray.shape
    corners = np.hstack([np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.ones((4, 1))])
    pts = (corners @ M.T) * 2
    return pts[:, 0].mean(), pts[:, 1].mean()


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def judge_followed_box(followed, target, people, min_iou=0.5):
    """Status from the tracker's followed box vs the reference boxes of that frame."""
    if target is None:
        return "unclear"
    best = max(people + [target], key=lambda b: iou(followed, b))
    if iou(followed, best) < min_iou:
        return "off_center"
    return "athlete" if best is target or iou(followed, target) >= min_iou else "wrong_person"


def inside(box, x, y, pad=0.2):
    bw, bh = box[2] - box[0], box[3] - box[1]
    return box[0] - pad * bw <= x <= box[2] + pad * bw and box[1] - pad * bh <= y <= box[3] + pad * bh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--source", default=None, help="original video; default: the reference's 'video'")
    ap.add_argument("--test", required=True, help="e.g. test2_identity")
    ap.add_argument("--rep", required=True, help="e.g. repB")
    ap.add_argument("--label", required=True, help="what was run, e.g. yolo11s_imgsz1280_trackfirst")
    ap.add_argument("--windows", default=None,
                    help="crop-window JSON from track_and_crop.py; use it instead of SIFT matching")
    args = ap.parse_args()
    method = "window_json" if args.windows else "sift"
    windows = None
    if args.windows:
        wj = json.load(open(args.windows))
        windows = {f["frame_number"]: f for f in wj["frames"]}

    ref = json.load(open(args.ref))
    frames = ref["frames"]
    fps = ref["fps"]
    src = cv2.VideoCapture(args.source or ref["video"])
    src.set(cv2.CAP_PROP_POS_FRAMES, ref["start_frame"] - 1)
    cap = cv2.VideoCapture(args.crop)
    sift, matcher = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher()

    # spike frame = where the athlete's box reaches highest (arms up at contact)
    tops = [f["target_xyxy"][1] if f["target_xyxy"] else float("inf") for f in frames]
    spike = int(np.argmin(tops))

    statuses, rows, i = [], [], 0
    while True:
        ok, crop = cap.read()
        ok2, frame = src.read()
        if not ok or not ok2:
            break
        r = frames[min(i, len(frames) - 1)]
        cb = content_box(crop)
        if windows is not None:
            w = windows.get(ref["start_frame"] + i)
            if w is None or w["crop_xyxy"] is None:
                s = "black"
            elif w.get("athlete_xyxy"):
                s = judge_followed_box(w["athlete_xyxy"], r["target_xyxy"], r["people_xyxy"])
            else:  # crop held at the last window ("last_crop" mode): judge by its centre
                x0, y0, x1, y1 = w["crop_xyxy"]
                c = ((x0 + x1) / 2, (y0 + y1) / 2)
                s = ("unclear" if r["target_xyxy"] is None
                     else "athlete" if inside(r["target_xyxy"], *c)
                     else "wrong_person" if any(inside(b, *c, pad=0.0) for b in r["people_xyxy"])
                     else "off_center")
        elif cb is None or crop.mean() < 3:
            s = "black"
        else:
            x0, y0, x1, y1 = cb
            c = locate(cv2.cvtColor(crop[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY),
                       cv2.cvtColor(cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2)), cv2.COLOR_BGR2GRAY),
                       sift, matcher)
            if c is None or r["target_xyxy"] is None:
                s = "unclear"
            elif inside(r["target_xyxy"], *c):
                s = "athlete"
            elif any(inside(b, *c, pad=0.0) for b in r["people_xyxy"]):
                s = "wrong_person"
            else:
                s = "off_center"
        statuses.append(s)
        rows.append({"test": args.test, "rep": args.rep, "setup": args.label, "method": method,
                     "frame_index": i,
                     "clip_time_s": round(i / fps, 3), "source_frame": ref["start_frame"] + i,
                     "status": s, "note": ""})
        i += 1

    win = statuses[max(spike - SPIKE_WINDOW, 0):spike + SPIKE_WINDOW + 1]
    summary = {"test": args.test, "rep": args.rep, "setup": args.label, "method": method,
               "frames": len(statuses),
               **{k: statuses.count(k) for k in ["athlete", "black", "wrong_person", "off_center", "unclear"]},
               "pct_on_athlete": round(100 * statuses.count("athlete") / max(len(statuses), 1), 1),
               "spike_frame": spike,
               "spike_visible": "yes" if win.count("athlete") >= len(win) - 2 else "no"}

    RESULTS.mkdir(exist_ok=True)
    for name, data in [(f"{args.test}_perframe.csv", rows), (f"{args.test}_summary.csv", [summary])]:
        path = RESULTS / name
        new = not path.exists()
        fields = list(data[0].keys())
        if not new:  # keep an existing file's columns (older files have no "method" column)
            with open(path, newline="") as fh:
                fields = next(csv.reader(fh))
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(data)
    code = {"athlete": ".", "black": "B", "wrong_person": "X", "off_center": "?", "unclear": "u"}
    print(summary)
    print("".join(code[s] for s in statuses))
    print(". athlete  B black  X wrong person  ? off-centre  u unclear")


if __name__ == "__main__":
    main()
