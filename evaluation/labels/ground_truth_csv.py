"""
ground_truth_csv.py - copy hand-clicked labels (the ground_truth table) between the database and CSV.

The database (databases/sampleLandmarks.db) is not in git, so labels made with label_frames.py would
be lost with it. Exporting them to evaluation/labels/<video>_ground_truth.csv puts them in git; importing
puts them back into a database (e.g. on another computer or after a reset).

Usage (from anywhere):
    python3 evaluation/labels/ground_truth_csv.py export 1213.mp4
    python3 evaluation/labels/ground_truth_csv.py import evaluation/labels/1213_ground_truth.csv
    python3 evaluation/labels/ground_truth_csv.py import <csv> --replace

Import adds or updates joints (same rule as label_frames.py: one row per video, frame, joint). With
--replace it first deletes the database's labels for the videos in the file, so the database ends up
exactly like the CSV. Either way it happens in one step: if any row is bad, nothing is changed.

CSV columns: video_id, frame_number (1-based), timestamp_ms, idx (MediaPipe joint 0-32), joint
(name, for reading only; ignored on import), x, y (normalized 0-1 in the source video).
"""
import argparse
import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "databases" / "sampleLandmarks.db"
LABELS = Path(__file__).resolve().parent
FIELDS = ["video_id", "frame_number", "timestamp_ms", "idx", "joint", "x", "y"]

# MediaPipe Pose landmark order.
JOINTS = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

CREATE = """
CREATE TABLE IF NOT EXISTS ground_truth (
    video_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_ms REAL NOT NULL,
    idx INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    PRIMARY KEY (video_id, frame_number, idx)
)"""


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute(CREATE)
    return conn


def export(video_id, out):
    conn = connect()
    rows = conn.execute(
        "SELECT video_id, frame_number, timestamp_ms, idx, x, y FROM ground_truth "
        "WHERE video_id = ? ORDER BY frame_number, idx", (video_id,)).fetchall()
    conn.close()
    if not rows:
        sys.exit(f"No ground_truth rows for video_id {video_id!r} in {DB}.")
    out = Path(out) if out else LABELS / f"{Path(video_id).stem}_ground_truth.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for vid, frame, ts, idx, x, y in rows:
            # repr-precision floats, so import gives back exactly the same numbers
            w.writerow([vid, frame, ts, idx, JOINTS[idx] if 0 <= idx < len(JOINTS) else "", x, y])
    frames = len({r[1] for r in rows})
    print(f"Exported {len(rows)} joints on {frames} frames of {video_id} to {out}")


def parse(path):
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"video_id", "frame_number", "timestamp_ms", "idx", "x", "y"} - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"{path}: missing columns {sorted(missing)}")
        for line, r in enumerate(reader, start=2):
            try:
                row = (r["video_id"].strip(), int(r["frame_number"]), float(r["timestamp_ms"]),
                       int(r["idx"]), float(r["x"]), float(r["y"]))
            except (ValueError, AttributeError) as exc:
                sys.exit(f"{path} line {line}: {exc}")
            if not row[0] or row[1] < 1 or not 0 <= row[3] < len(JOINTS):
                sys.exit(f"{path} line {line}: bad video_id, frame_number or idx: {r}")
            rows.append(row)
    if not rows:
        sys.exit(f"{path}: no rows")
    return rows


def import_csv(path, replace):
    rows = parse(path)
    videos = sorted({r[0] for r in rows})
    conn = connect()
    with conn:  # one transaction: all rows or none
        if replace:
            for v in videos:
                n = conn.execute("DELETE FROM ground_truth WHERE video_id = ?", (v,)).rowcount
                print(f"Deleted {n} existing joints for {v}")
        conn.executemany("""
            INSERT INTO ground_truth (video_id, frame_number, timestamp_ms, idx, x, y)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id, frame_number, idx) DO UPDATE SET
                timestamp_ms = excluded.timestamp_ms, x = excluded.x, y = excluded.y""", rows)
    conn.close()
    print(f"Imported {len(rows)} joints for {', '.join(videos)} into {DB}")


def main():
    ap = argparse.ArgumentParser(description="Export/import ground_truth labels as CSV.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="database -> CSV")
    e.add_argument("video_id", help="e.g. 1213.mp4 (as stored in the database)")
    e.add_argument("--out", help="default: evaluation/labels/<video stem>_ground_truth.csv")
    i = sub.add_parser("import", help="CSV -> database")
    i.add_argument("csv")
    i.add_argument("--replace", action="store_true",
                   help="first delete the database's labels for the videos in the CSV")
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.video_id, args.out)
    else:
        import_csv(args.csv, args.replace)


if __name__ == "__main__":
    main()
