"""
smoothing_breakdown.py - two checks the labeled-frame scores of evaluate_runs.py can't make, for a raw
pose run and the smoothed runs made from it by smooth_run.py:

  jitter_px       median frame-to-frame acceleration of every joint, in source pixels
                  (|x[t+1] - 2 x[t] + x[t-1]|, over runs of 3 consecutive frames). Shows how shaky the
                  tracks are; velocity- and timing-based metrics need this low.
  arm_err_px      mean error of the wrists and elbows on labeled frames from FRAMES_BEFORE frames before to
                  FRAMES_AFTER frames after each rep's spike (contact): the whole arm swing, where the arm
                  moves fastest and a low-pass filter could blunt it.
  arm_joints      how many labeled arm joints that is.

Usage (from the repo root):  python3 evaluation/pose/smoothing_breakdown.py 33
Writes evaluation/pose/task5_smoothing_breakdown.csv (overwritten).
"""
import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from utils import CRITICAL_FRAMES_AFTER, CRITICAL_FRAMES_BEFORE, known_contact_frames  # noqa: E402
DB = ROOT / "databases" / "sampleLandmarks.db"
# Arm swing window around contact (utils.py): 20 frames before to 10 after (0.67 s / 0.33 s at 30 fps).
FRAMES_BEFORE, FRAMES_AFTER = CRITICAL_FRAMES_BEFORE, CRITICAL_FRAMES_AFTER
ARM = {13, 14, 15, 16}  # left/right elbow, left/right wrist (MediaPipe indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_run", type=int)
    args = ap.parse_args()
    conn = sqlite3.connect(DB)
    video_id = conn.execute("SELECT video_id FROM runIds WHERE run_id = ?", (args.raw_run,)).fetchone()[0]
    runs = [(args.raw_run, "raw")] + [
        (r, json.loads(s)["filter"]["kind"].replace("lp", f"lp{json.loads(s)['filter']['cutoff_hz'] or 0:g}hz")
         if json.loads(s)["filter"]["cutoff_hz"] else "hampel")
        for r, s in conn.execute(
            "SELECT run_id, settings_json FROM runIds WHERE json_extract(settings_json, '$.derived_from') = ? "
            "ORDER BY run_id", (args.raw_run,))]
    width, height = 1920, 1080
    import cv2
    cap = cv2.VideoCapture(str(ROOT / "vbPracticeFilm" / video_id))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    spikes = [r["contact"] for r in known_contact_frames(video_id)]
    labels = {}
    with open(ROOT / "evaluation" / "labels" / f"{Path(video_id).stem}_ground_truth.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            f, i = int(r["frame_number"]), int(r["idx"])
            if i in ARM and any(-FRAMES_BEFORE <= f - s <= FRAMES_AFTER for s in spikes):
                labels[(f, i)] = (float(r["x"]) * width, float(r["y"]) * height)

    rows = []
    for run_id, name in runs:
        pts = {(f, i): (x * width, y * height) for f, i, x, y in conn.execute(
            "SELECT frame_number, idx, x, y FROM landmarks WHERE run_id = ?", (run_id,))}
        acc = []
        for (f, i), p in pts.items():
            a, b = pts.get((f - 1, i)), pts.get((f + 1, i))
            if a and b:
                acc.append(np.hypot(b[0] - 2 * p[0] + a[0], b[1] - 2 * p[1] + a[1]))
        errs = [np.hypot(pts[k][0] - g[0], pts[k][1] - g[1]) for k, g in labels.items() if k in pts]
        rows.append({"run_id": run_id, "filter": name, "jitter_px": round(float(np.median(acc)), 2),
                     "arm_err_px": round(float(np.mean(errs)), 1) if errs else None, "arm_joints": len(errs)})
        print(rows[-1])
    out = HERE / "task5_smoothing_breakdown.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Spike frames {spikes}; {len(labels)} labeled arm joints near them. Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
