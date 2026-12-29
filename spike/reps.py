"""Find the reps in a set: approach -> takeoff -> landing.

Every moment that could be a rep is listed as a candidate: the hips rise, or the hitting hand goes above
the head. A candidate is a rep only if both feet leave the floor AND the player travelled into the jump.
The others are kept with the reason they were not counted, so a standing arm swing shows up as rejected
rather than vanishing. Distances are in standing heights (H), times in ms.

    python3 -m spike.reps demo_data/IMG_3772/pose_full.npz --arm right
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spike.pose_video import PoseTrack
from spike.signals import ANKLE, HIP, NOSE, WRIST, body_height, clean, midpoint, velocity

HIP_RISE_H = 0.10            # hips this far above their level around that moment = worth a look
MIN_JUMP_RISE_H = 0.20       # and this far = a jump. Between the ball flick (0.11) and the lowest rep (0.34) in
                             # IMG_3772, the only set so far: check again on new sets
FEET_UP_H = 0.06             # both ankles this far above the floor = off the floor
MIN_AIR_MS, MAX_AIR_MS = 200, 1100
APPROACH_WINDOW_MS = 1500    # travel is measured over this long before takeoff
MIN_TRAVEL_H = 0.35
STILL_SPEED_H = 0.15         # H per second: slower than this = not approaching yet
MAX_APPROACH_MS = 4000
MERGE_MS = 1000              # signs this close together are one movement


@dataclass
class Candidate:
    at: int                          # frame index of the highest point
    is_rep: bool
    reason: str                      # why it was not counted ("" for a rep)
    hip_rise: float = float("nan")
    air_ms: float = 0.0
    travel: float = float("nan")
    start: int | None = None         # frame indices, for reps
    takeoff: int | None = None
    landing: int | None = None
    direction: int = 0               # +1 = moving right in the picture


def _peaks(mask: np.ndarray, score: np.ndarray) -> list[int]:
    """Index of the best score in each run of True."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    return [int(run[np.argmax(score[run])]) for run in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)]


def _window(t, centre_ms, before, after):
    return np.where((t >= centre_ms - before) & (t <= centre_ms + after))[0]


def find_candidates(track: PoseTrack, arm: str, xy: np.ndarray | None = None) -> list[Candidate]:
    xy = clean(track) if xy is None else xy
    t = track.t_ms
    n = len(t)
    hip = midpoint(xy, HIP)
    height = np.array([body_height(xy, t, i) for i in range(n)])
    hip_level, floor = np.full(n, np.nan), {s: np.full(n, np.nan) for s in ANKLE}
    for i in range(n):
        w = _window(t, t[i], 1500, 1500)
        if np.isfinite(hip[w, 1]).sum() >= 10:
            hip_level[i] = np.nanmedian(hip[w, 1])
            for side, j in ANKLE.items():
                floor[side][i] = np.nanpercentile(xy[w, j, 1], 90)
    rise = (hip_level - hip[:, 1]) / height
    feet_up = np.min([(floor[s] - xy[:, j, 1]) / height for s, j in ANKLE.items()], axis=0)
    hand_up = (xy[:, NOSE, 1] - xy[:, WRIST[arm], 1]) / height
    with np.errstate(invalid="ignore"):
        signs = _peaks(rise > HIP_RISE_H, rise) + _peaks(hand_up > 0, hand_up)
        airborne = feet_up > FEET_UP_H
    signs.sort()
    groups: list[list[int]] = []
    for s in signs:
        if groups and t[s] - t[groups[-1][-1]] <= MERGE_MS:
            groups[-1].append(s)
        else:
            groups.append([s])
    speed = velocity(hip[:, 0], t) / height
    return [_judge(g, t, hip, height, rise, airborne, speed) for g in groups]


def _judge(group, t, hip, height, rise, airborne, speed) -> Candidate:
    near = np.arange(max(0, group[0] - 1), min(len(t), group[-1] + 2))
    near = near[np.isfinite(rise[near])]
    peak = int(near[np.argmax(rise[near])]) if len(near) else group[0]
    c = Candidate(at=peak, is_rep=False, reason="", hip_rise=float(rise[peak]))

    look = _window(t, t[peak], 400, 400)
    up = look[airborne[look]]
    if not len(up):
        c.reason = "feet stayed on the floor (no jump)"
        return c
    seed = int(up[np.argmin(np.abs(up - peak))])
    a = b = seed
    while a > 0 and airborne[a - 1]:
        a -= 1
    while b < len(t) - 1 and airborne[b + 1]:
        b += 1
    c.air_ms = float(t[b] - t[a])
    if c.air_ms < MIN_AIR_MS:
        c.reason = f"both feet up for only {c.air_ms:.0f} ms (no real jump)"
        return c
    if c.air_ms > MAX_AIR_MS:
        c.reason = f"feet 'up' for {c.air_ms:.0f} ms: not a jump (walking to or from the camera)"
        return c
    if c.hip_rise < MIN_JUMP_RISE_H:
        c.reason = f"hips rose only {c.hip_rise:.2f} body heights (no real jump)"
        return c

    before = _window(t, t[a], APPROACH_WINDOW_MS, 0)
    if np.isnan(hip[before, 0]).any() or t[a] - t[before[0]] < APPROACH_WINDOW_MS * 0.9:
        c.reason = "approach not fully in view"
        return c
    c.travel = float(abs(hip[a, 0] - hip[before[0], 0]) / height[a])
    if c.travel < MIN_TRAVEL_H:
        c.reason = f"jump without an approach (moved {c.travel:.2f} body heights)"
        return c
    c.direction = 1 if hip[a, 0] > hip[before[0], 0] else -1
    s = a
    while s > 0 and t[a] - t[s - 1] <= MAX_APPROACH_MS and speed[s - 1] * c.direction > STILL_SPEED_H:
        s -= 1
    c.start, c.takeoff, c.landing, c.is_rep = s, a, min(b + 1, len(t) - 1), True
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose", type=Path)
    ap.add_argument("--arm", choices=["left", "right"], default="right")
    args = ap.parse_args()
    track = PoseTrack.load(args.pose)
    found = find_candidates(track, args.arm)
    s = track.t_ms / 1000
    print(f"{sum(c.is_rep for c in found)} reps, {sum(not c.is_rep for c in found)} other movements")
    k = 0
    for c in found:
        k += c.is_rep
        numbers = f"hip rise {c.hip_rise:.2f}H  air {c.air_ms:4.0f} ms  travel {c.travel:.2f}H"
        print(f"{s[c.at]:6.1f}s  " + (f"REP {k}  {numbers}  start {s[c.start]:.2f} takeoff {s[c.takeoff]:.2f} "
              f"landing {s[c.landing]:.2f}" if c.is_rep else f"  --   {numbers}  {c.reason}"))


if __name__ == "__main__":
    main()
