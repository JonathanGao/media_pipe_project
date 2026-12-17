"""smooth_run.py - make smoothed copies of a stored pose run, for the smoothing test (Task 5).

Reads a run's landmarks from the database and stores new runs next to it (same video_id, frames,
visibility and presence; nothing is overwritten):
  lp<f>hz            zero-lag low-pass: 2nd-order Butterworth filter at cutoff f Hz, run forward and
                     then backward (scipy filtfilt), so the smoothed motion is not delayed
  hampel             outlier removal only (Hampel filter, below)
  hampel_lp<f>hz     outlier removal, then the low-pass
Each joint's x, y and z is filtered over time. Runs have gaps (athlete lost, or no pose); each continuous
stretch of frames is filtered on its own, nothing is filled in, and stretches shorter than
MIN_SEGMENT_FRAMES stay raw (too short to filter).

Hampel filter: for each joint and frame, take the median of the HAMPEL_HALF_WINDOW frames on each side;
if x or y is further from it than HAMPEL_SIGMAS x the local spread (1.4826 x median absolute deviation,
at least HAMPEL_MIN_PX pixels), the joint is an outlier and x, y, z are replaced by the medians.

New runs keep the source run's settings_json (so evaluate_runs.py scores the same frame_ranges) and add
"derived_from" and "filter". Usage (from the repo root):
    python3 smooth_run.py 33                         # default cutoffs, all three kinds
    python3 smooth_run.py 33 --cutoffs 6 8 --kinds lp
    python3 evaluate_runs.py --source-video vbPracticeFilm/1213.mp4
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.signal import butter, filtfilt

from sqlManager import _connect, ensure_tables

DEFAULT_CUTOFFS = [3, 4, 5, 6, 8, 10, 12]
FILTER_ORDER = 2
MIN_SEGMENT_FRAMES = 10
HAMPEL_HALF_WINDOW = 3  # 7-frame window
HAMPEL_SIGMAS = 3.0
HAMPEL_MIN_PX = 3.0


def load_run(conn, run_id):
    row = conn.execute("SELECT video_id, model_version, settings_json FROM runIds WHERE run_id = ?",
                       (run_id,)).fetchone()
    if row is None:
        raise SystemExit(f"No run {run_id} in the database.")
    video_id, model_version, settings_json = row
    rows = conn.execute(
        "SELECT person_id, frame_number, timestamp, idx, x, y, z, visibility, presence FROM landmarks "
        "WHERE run_id = ? ORDER BY person_id, idx, frame_number", (run_id,)).fetchall()
    if not rows:
        raise SystemExit(f"Run {run_id} has no landmarks.")
    if len({r[0] for r in rows}) > 1:
        raise SystemExit(f"Run {run_id} has more than one person; smoothing needs one tracked person (num_poses=1).")
    settings = json.loads(settings_json) if settings_json else {}
    return video_id, model_version, settings, rows


def segments(frames: np.ndarray) -> list[slice]:
    """Index ranges of consecutive frame numbers."""
    breaks = np.where(np.diff(frames) != 1)[0] + 1
    edges = [0, *breaks.tolist(), len(frames)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def hampel(xyz: np.ndarray, width: int, height: int) -> tuple[np.ndarray, int]:
    """Replace outlier frames of one joint (rows of x, y, z) by local medians. Returns (cleaned, count)."""
    out = xyz.copy()
    n, k = len(xyz), HAMPEL_HALF_WINDOW
    scale = np.array([width, height])
    flagged = 0
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        window = xyz[lo:hi]
        med = np.median(window, axis=0)
        spread = 1.4826 * np.median(np.abs(window[:, :2] - med[:2]), axis=0) * scale
        limit = np.maximum(HAMPEL_SIGMAS * spread, HAMPEL_MIN_PX)
        if np.any(np.abs(xyz[i, :2] - med[:2]) * scale > limit):
            out[i] = med
            flagged += 1
    return out, flagged


def lowpass(xyz: np.ndarray, cutoff: float, fps: float) -> np.ndarray:
    b, a = butter(FILTER_ORDER, cutoff / (fps / 2.0))
    return filtfilt(b, a, xyz, axis=0, padlen=min(3 * max(len(a), len(b)), len(xyz) - 1))


def make_variant(rows, kind: str, cutoff: float | None, fps: float, width: int, height: int):
    """Return filtered landmark rows and how many joint-frames Hampel replaced."""
    data = np.array([r[4:7] for r in rows], dtype=float)
    keys = np.array([(r[3], r[1]) for r in rows])  # (idx, frame), sorted by idx then frame
    result = data.copy()
    replaced = 0
    for idx in np.unique(keys[:, 0]):
        sel = np.where(keys[:, 0] == idx)[0]
        frames = keys[sel, 1]
        for seg in segments(frames):
            part = data[sel[seg]]
            if len(part) < MIN_SEGMENT_FRAMES:
                continue
            if kind.startswith("hampel"):
                part, n = hampel(part, width, height)
                replaced += n
            if cutoff is not None:
                part = lowpass(part, cutoff, fps)
            result[sel[seg]] = part
    out = [(r[0], r[1], r[2], r[3], *result[i], r[7], r[8]) for i, r in enumerate(rows)]
    return out, replaced


def main() -> None:
    ap = argparse.ArgumentParser(description="Store smoothed copies of a pose run.")
    ap.add_argument("run_id", type=int)
    ap.add_argument("--cutoffs", type=float, nargs="+", default=DEFAULT_CUTOFFS, help="low-pass cutoffs in Hz")
    ap.add_argument("--kinds", nargs="+", choices=["lp", "hampel", "hampel_lp"],
                    default=["lp", "hampel", "hampel_lp"])
    args = ap.parse_args()

    conn = _connect()
    ensure_tables(conn)
    video_id, model_version, settings, rows = load_run(conn, args.run_id)
    import cv2
    from utils import PROJECT_ROOT
    source = PROJECT_ROOT / "vbPracticeFilm" / video_id
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not fps or not width:
        raise SystemExit(f"Could not read the frame rate / size of {source}; both are needed for filtering.")
    for cutoff in args.cutoffs:
        if not 0 < cutoff < fps / 2:
            raise SystemExit(f"Cutoff {cutoff} Hz must be between 0 and {fps / 2} Hz (half the {fps} fps frame rate).")

    variants = []
    if "hampel" in args.kinds:
        variants.append(("hampel", None))
    for cutoff in args.cutoffs:
        if "lp" in args.kinds:
            variants.append(("lp", cutoff))
        if "hampel_lp" in args.kinds:
            variants.append(("hampel_lp", cutoff))

    with conn:
        for kind, cutoff in variants:
            new_rows, replaced = make_variant(rows, kind, cutoff, fps, width, height)
            tag = kind.replace("lp", f"lp{cutoff:g}hz") if cutoff is not None else kind
            filt = {"kind": kind, "cutoff_hz": cutoff, "order": FILTER_ORDER, "zero_lag": True,
                    "min_segment_frames": MIN_SEGMENT_FRAMES, "fps": fps}
            if kind.startswith("hampel"):
                filt.update({"hampel_half_window": HAMPEL_HALF_WINDOW, "hampel_sigmas": HAMPEL_SIGMAS,
                             "hampel_min_px": HAMPEL_MIN_PX, "hampel_replaced": replaced})
            new_settings = {**settings, "derived_from": args.run_id, "filter": filt}
            run_id = conn.execute(
                "INSERT INTO runIds (video_id, model_version, settings_json) VALUES (?, ?, ?) RETURNING run_id",
                (video_id, f"{model_version}_{tag}", json.dumps(new_settings, sort_keys=True)),
            ).fetchone()[0]
            conn.executemany(
                "INSERT INTO landmarks (run_id, video_id, person_id, frame_number, timestamp, idx, x, y, z, "
                "visibility, presence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(run_id, video_id, *r) for r in new_rows],
            )
            extra = f", Hampel replaced {replaced} joint-frames" if kind.startswith("hampel") else ""
            print(f"Run {run_id}: {tag} of run {args.run_id}{extra}")
    conn.close()


if __name__ == "__main__":
    main()
