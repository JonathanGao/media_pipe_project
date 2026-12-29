"""Compare automatic foot plants with marked ones: python3 -m evaluation.events.check_events [--arm right]"""
import argparse
import csv
from collections import defaultdict

import numpy as np

from spike.pose_video import DATA_DIR, PoseTrack
from spike.reps import find_candidates
from spike.signals import body_height, clean
from spike.steps import find_plants, last_three
from utils import PROJECT_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="IMG_3772")
ap.add_argument("--arm", default="right")
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()
marks = defaultdict(dict)
for row in csv.DictReader(open(PROJECT_ROOT / f"evaluation/events/{args.set}_events.csv")):
    marks[int(row["rep"])][row["event"]] = int(row["frame"]) - 1
track = PoseTrack.load(DATA_DIR / args.set / "pose_full.npz")
xy, t = clean(track), track.t_ms
reps = [c for c in find_candidates(track, args.arm, xy) if c.is_rep]
print(f"{len(reps)} reps found, {len(marks)} marked")
errors, unknown = [], 0
for n, rep in enumerate(reps, 1):
    height = body_height(xy, t, rep.takeoff)
    if args.verbose:
        print("   ", [(p.side[0], p.frame, round(p.length, 2))
                      for p in find_plants(xy, t, rep.takeoff, height, rep.direction)])
    three, why = last_three(xy, t, rep.takeoff, height, rep.direction, args.arm)
    want = [marks[n][e] for e in ("third_last_plant", "second_last_plant", "last_plant")]
    ratio = lambda f: (t[f[2]] - t[f[1]]) / (t[f[1]] - t[f[0]])
    if three is None:
        unknown += 3
        print(f"rep {n}: not found: {why}")
        continue
    got = [p.frame for p in three]
    diff = t[got] - t[want]
    errors += list(diff)
    print(f"rep {n}: ms off {np.round(diff).astype(int).tolist()}  rhythm {ratio(got):.2f} (marked {ratio(want):.2f})")
if errors:
    e = np.abs(errors)
    print(f"mean {e.mean():.0f} ms, worst {e.max():.0f} ms, within 100 ms {np.sum(e <= 100)}/{len(e)}, unknown {unknown}")
