"""
run_tracking_tests.py - rerun the tracking tests on reps B, C, D with no clicking, and score them.

For every setup of a test and every rep it runs track_and_crop.py from the command line (the tap
point replaces the click), then scores the crop video with check_crop_identity.py twice:
    method "sift"         locates each crop in the source frame by image matching (as in Test 1)
    method "window_json"  reads the exact crop window from the JSON track_and_crop.py now writes
Results go to evaluation/tracking/results/<test>_summary.csv and <test>_perframe.csv.

Usage (from the repo root):
    python3 evaluation/tracking/run_tracking_tests.py                       # all tests
    python3 evaluation/tracking/run_tracking_tests.py test3_crop_window
    python3 evaluation/tracking/run_tracking_tests.py --reuse test2_identity  # rescore existing videos

A test's result files are rewritten each run. If a per-frame file has notes (frames corrected by
eye), the test is skipped unless --force is given, so corrections are not lost by accident.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
PY = sys.executable

# 1-based source frames come from reference/; taps are pixels on the athlete in the first frame.
REPS = {
    "repB": {"tap": "1870,680"},
    "repC": {"tap": "1540,800"},
    "repD": {"tap": "1635,700"},
}

# Shared defaults; each setup changes one of them.
BASE = {"detector": "yolo11s.pt", "imgsz": 1280, "identity": "keep_id", "crop": "pad30",
        "enroll": "first_second", "missing": "black"}

TESTS = {
    "test1_detector_rerun": {  # Test 1 again: detector only, original identity rule
        "yolov8n_imgsz640": {"detector": "yolov8n.pt", "imgsz": 640, "identity": "appearance_every_frame"},
        "yolo11s_imgsz1280": {"identity": "appearance_every_frame"},
    },
    "test2_identity": {  # identity rule only, yolo11s @1280
        "reid_every_frame": {"identity": "appearance_every_frame"},
        "keep_id": {},
    },
    "test3_crop_window": {  # crop window only, yolo11s @1280 + keep_id
        "pad30": {},
        "feet15": {"crop": "feet15"},
        "feet15_fit": {"crop": "feet15_fit"},
    },
}


def run_tracker(cfg, rep, ref, reuse, cache):
    key = (tuple(sorted(cfg.items())), rep)
    if key in cache:
        return cache[key]
    start, end = ref["start_frame"], ref["frames"][-1]["frame_number"]
    cmd = [PY, "track_and_crop.py", "--video", ref["video"], "--start-frame", str(start),
           "--end-frame", str(end), "--tap", REPS[rep]["tap"], "--name", rep,
           "--detector", cfg["detector"], "--imgsz", str(cfg["imgsz"]), "--identity", cfg["identity"],
           "--crop", cfg["crop"], "--enroll", cfg["enroll"], "--missing", cfg["missing"]]
    if reuse:
        found = find_existing(cfg, rep)
        if found:
            cache[key] = found
            return found
    print("  $", " ".join(cmd[1:]), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stdout + out.stderr)
    for line in out.stdout.splitlines():
        if line.startswith("Summary "):
            print("   ", line.strip())
    video = Path([l for l in out.stdout.splitlines() if l.startswith("Wrote ")][-1][6:].strip())
    cache[key] = video
    return video


def find_existing(cfg, rep):
    tags = {"appearance_every_frame": "reid_every_frame", "keep_id": "keep_id"}
    det = Path(cfg["detector"]).stem
    crop_tag = cfg["crop"].replace("_", "")  # feet15_fit is written as feet15fit
    pattern = f"*_{tags[cfg['identity']]}_{cfg['missing']}_{crop_tag}_{rep}_{det}_imgsz{cfg['imgsz']}.mp4"
    hits = sorted((ROOT / "vbPracticeFilm" / "tracked").glob(pattern))
    return hits[-1] if hits and hits[-1].with_suffix(".json").exists() else None


def has_notes(path):
    if not path.exists():
        return False
    with open(path, newline="") as fh:
        return any(row.get("note") for row in csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*", default=list(TESTS))
    ap.add_argument("--reuse", action="store_true", help="score existing crop videos instead of re-tracking")
    ap.add_argument("--force", action="store_true", help="overwrite result files that have by-eye notes")
    args = ap.parse_args()

    cache = {}
    for test in args.tests:
        perframe, summary = RESULTS / f"{test}_perframe.csv", RESULTS / f"{test}_summary.csv"
        if has_notes(perframe) and not args.force:
            print(f"Skipping {test}: {perframe.name} has by-eye notes (use --force to overwrite).")
            continue
        perframe.unlink(missing_ok=True)
        summary.unlink(missing_ok=True)
        print(f"\n== {test}")
        for setup, change in TESTS[test].items():
            cfg = {**BASE, **change}
            for rep in REPS:
                ref_path = HERE / "reference" / f"{rep}_reference.json"
                ref = json.load(open(ref_path))
                video = run_tracker(cfg, rep, ref, args.reuse, cache)
                for extra in ([], ["--windows", str(video.with_suffix(".json"))]):
                    out = subprocess.run(
                        [PY, str(HERE / "check_crop_identity.py"), "--crop", str(video), "--ref", str(ref_path),
                         "--test", test, "--rep", rep, "--label", setup, *extra],
                        cwd=ROOT, capture_output=True, text=True)
                    if out.returncode:
                        sys.exit(out.stdout + out.stderr)
                    lines = out.stdout.strip().splitlines()
                    print(f"  {rep} {setup:18s} {'json' if extra else 'sift'}  {lines[-2]}")
        print(f"  -> {summary.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
