"""Whole pipeline for one solo set: pose -> reps -> steps -> measurements -> summary -> clips -> result.json

    python3 -m spike.pipeline vbPracticeFilm/IMG_3772.MOV --action full_approach --arm right

Everything goes to demo_data/<video name>/ (git-ignored). A stored pose file is reused if the video has not
changed. Frame numbers in result.json are 1-based source frames, like the rest of the repo.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from spike.clips import write_clips
from spike.measurements import REGISTRY, RepContext, measure
from spike.pose_video import DATA_DIR, PoseTrack, run_pose
from spike.reps import find_candidates
from spike.set_summary import compare, judge, load_rules, summarize
from spike.signals import body_height, clean
from spike.steps import last_three
from utils import PROJECT_ROOT, sanitize_filename_component

ACTIONS = {"approach_footwork": "Approach footwork", "full_approach": "Full approach + arm swing"}
CLIP_PAD_MS = 400
STEP_EVENTS = ("third_last_plant", "second_last_plant", "last_plant")


def _commit() -> str:
    run = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return run.stdout.strip() or "unknown"


def load_or_run_pose(video: Path, folder: Path, model: str, progress=None) -> tuple[PoseTrack, bool]:
    path, source = folder / f"pose_{model}.npz", folder / f"pose_{model}.source.json"
    stamp = {"name": video.name, "size": video.stat().st_size}
    if path.exists() and source.exists() and json.loads(source.read_text()) == stamp:
        return PoseTrack.load(path), True
    track = run_pose(video, model, progress)
    track.save(path)
    source.write_text(json.dumps(stamp))
    return track, False


def analyze(track: PoseTrack, action: str, arm: str) -> dict:
    """Everything after pose; no files read or written except rules.json."""
    config = load_rules()
    xy, t = clean(track), track.t_ms
    candidates = find_candidates(track, arm, xy)
    measurements = [m for m in REGISTRY.values() if action in m.actions]
    reps, others = [], []
    for c in candidates:
        if not c.is_rep:
            others.append({"t_ms": round(float(t[c.at])), "frame": c.at + 1, "reason": c.reason})
            continue
        height = body_height(xy, t, c.takeoff)
        plants, why = last_three(xy, t, c.takeoff, height, c.direction, arm)
        events = {"approach_start": c.start, "takeoff": c.takeoff, "landing": c.landing,
                  **dict(zip(STEP_EVENTS, [p.frame for p in plants] if plants else [None] * 3))}
        if plants:   # hip speed starts after the first foot moves
            events["approach_start"] = min(c.start, plants[0].onset)
        context = RepContext(xy, track.vis, t, height, arm, events, why, track.two_people_ms)
        reps.append({
            "rep": len(reps) + 1, "source": "auto",
            "start_frame": events["approach_start"] + 1, "end_frame": c.landing + 1,
            "events": {k: {"frame": None if v is None else v + 1, "t_ms": None if v is None else round(float(t[v])),
                           "source": "unknown" if v is None else "auto"} for k, v in events.items()},
            "metrics": {m.id: measure(m, context) for m in measurements},
        })
    result = {
        "version": {"code_commit": _commit(), "rules_version": config["version"],
                    "settings": {"enabled_measurements": [m.id for m in measurements]}},
        "input": {"fps": round(track.fps, 2), "width": track.width, "height": track.height, "action": action,
                  "hitting_arm": arm, "removed_reps": []},
        "reps": reps, "other_movements": others,
        "limitations": ["Step times are only as fine as one video frame "
                        f"({1000 / track.fps:.0f} ms at {track.fps:.0f} fps)."],
    }
    if track.fps < 45:
        result["limitations"].append("Filmed at 30 fps: film at 60 fps for more reliable step times.")
    return result


def judge_set(result: dict, removed: set[int] = frozenset(), previous: dict | None = None) -> dict:
    """Set-level part. Cheap, so the page reruns it when a rep is left out."""
    config, action = load_rules(), result["input"]["action"]
    reps = [r for r in result["reps"] if r["rep"] not in removed]
    values = lambda metric: {r["rep"]: r["metrics"][metric]["value"] for r in reps}
    rules = sorted((r for r in config["rules"] if action in r["actions"]), key=lambda r: r["priority"])
    judged, faults, not_assessed = {}, [], []
    for rule in rules:
        summary = summarize(values(rule["metric_id"]), rule)
        judgement = judge(summary, rule, config)
        judged[rule["rule_id"]] = {"rule": rule, "summary": summary, "judgement": judgement}
        if judgement["status"] == "not_judged":
            not_assessed.append({"rule_id": rule["rule_id"], "reason": judgement["reason"]})
        elif judgement["status"] == "fault":
            faults.append({k: rule[k] for k in ("rule_id", "rule_version", "metric_id", "threshold", "min_share",
                                                "priority", "cue", "why", "coach", "drill_ids")}
                          | {"median": summary["median"], "reps_showing": summary["reps_past_threshold"],
                             "reps_measured": summary["reps_measured"], "typical_rep": summary["typical_rep"]})
    focus = (faults[0] if faults else rules[0])["rule_id"] if rules else None
    before = previous["judged"].get(focus) if previous else None
    return {
        "judged": judged, "faults": faults, "not_assessed": not_assessed, "focus": {"rule_id": focus},
        "set_summary": {m: summarize(values(m)) for m in result["version"]["settings"]["enabled_measurements"]},
        "comparison": compare(before, judged[focus], judged[focus]["rule"]) if focus else None,
    }


def process_set(video: Path, action: str, arm: str, model: str = "full", progress=None) -> tuple[dict, Path]:
    started = time.perf_counter()
    folder = DATA_DIR / (sanitize_filename_component(video.stem, max_len=60) or "set")
    folder.mkdir(parents=True, exist_ok=True)
    track, cached = load_or_run_pose(video, folder, model, progress)
    t1 = time.perf_counter()
    result = analyze(track, action, arm)
    t2 = time.perf_counter()
    pad = round(CLIP_PAD_MS / 1000 * track.fps)
    jobs = []
    for rep in result["reps"]:
        rep["clip"] = f"rep{rep['rep']}.mp4"
        jobs.append((folder / rep["clip"], max(0, rep["start_frame"] - 1 - pad),
                     min(len(track.t_ms) - 1, rep["end_frame"] - 1 + pad), f"Rep {rep['rep']}"))
    for old in folder.glob("rep*.mp4"):   # clips from an earlier run of this set
        old.unlink()
    write_clips(video, track, jobs)
    result["input"]["video"] = video.name
    result["version"]["pose_model"] = f"pose_landmarker_{model}"
    result["timing_s"] = {**track.timing, "pose_reused": cached, "reps_and_measurements_s": round(t2 - t1, 2),
                          "clips_s": round(time.perf_counter() - t2, 2),
                          "this_run_s": round(time.perf_counter() - started, 2)}
    result["set_result"] = judge_set(result)
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    return result, folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--action", choices=list(ACTIONS), default="full_approach")
    ap.add_argument("--arm", choices=["left", "right"], default="right")
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    args = ap.parse_args()
    result, folder = process_set(args.video, args.action, args.arm, args.model)
    for rep in result["reps"]:
        parts = [f"{k} {v['value'] if v['status'] == 'measured' else 'not measured: ' + v['reason']}"
                 for k, v in rep["metrics"].items()]
        print(f"rep {rep['rep']}  {rep['events']['approach_start']['t_ms'] / 1000:.1f}-"
              f"{rep['events']['landing']['t_ms'] / 1000:.1f} s  " + ", ".join(parts))
    for item in result["set_result"]["judged"].values():
        print(f"{item['rule']['cue']}: {item['judgement']['status']}: {item['judgement']['reason']}  {item['summary']}")
    print("Comparison:", result["set_result"]["comparison"])
    print("Timing:", result["timing_s"])
    print("Written to", folder)


if __name__ == "__main__":
    main()
