"""Foot plants before takeoff: the frame where a moving foot stops on the floor.

Last two plants: a foot is stepping while it moves faster than MOVING_H; the plant is the first frame after
that. For a right-handed hitter they must be right then left (mirrored for a left-hander); any other order
means a plant was missed, so nothing is reported.

The plant before those (the one the big step pushes off from) is often a small settling step or a turn of the
foot during the toss, sometimes backwards. So it is "the front foot last came to rest": neither heel nor toe
moving faster than SETTLED_H, whichever way it moved. It is less certain than the other two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spike.signals import HEEL, TOE, velocity

MOVING_H = 0.45          # standing heights per second
MIN_STEP_H = 0.04        # shorter foot movements are shuffles or jitter
SETTLED_H = 0.25
LOOK_BACK_MS = 3000
MIN_GAP_MS = 80          # a foot must rest longer than this between two steps (last plant to takeoff is brief)


@dataclass
class Plant:
    side: str
    frame: int           # index of the first still frame
    onset: int           # index where the foot started moving
    length: float        # distance along the approach, standing heights


def find_plants(xy: np.ndarray, t: np.ndarray, takeoff: int, height: float, direction: int) -> list[Plant]:
    first = int(np.searchsorted(t, t[takeoff] - LOOK_BACK_MS))
    rows = np.arange(first, takeoff + 1)
    plants = []
    for side in HEEL:
        foot = (xy[rows, HEEL[side]] + xy[rows, TOE[side]]) / 2 / height
        speed = np.linalg.norm(velocity(foot, t[rows]), axis=1)
        moving = np.where(speed > MOVING_H)[0]   # NaN (no pose) compares False
        if not len(moving):
            continue
        gap = np.where(np.diff(t[rows][moving]) > MIN_GAP_MS)[0] + 1
        for run in np.split(moving, gap):
            end = run[-1] + 1
            if end >= len(rows) - 1:
                continue                         # still moving at takeoff: leaving the floor, not landing
            length = float((foot[end, 0] - foot[run[0], 0]) * direction)
            if length >= MIN_STEP_H:
                plants.append(Plant(side, int(rows[end]), int(rows[run[0]]), length))
    return sorted(plants, key=lambda p: p.frame)


def front_foot_settled(xy, t, side: str, height: float, before: int) -> Plant | None:
    """The last time this foot came to rest before index `before` (when the other foot starts the big step;
    later, the feet cross and pose can swap them for a few frames)."""
    rows = np.arange(int(np.searchsorted(t, t[before] - LOOK_BACK_MS)), before + 1)
    speed = np.max([np.linalg.norm(velocity(xy[rows, j[side]] / height, t[rows]), axis=1) for j in (HEEL, TOE)], axis=0)
    moving = speed > SETTLED_H
    end = len(rows) - 1
    while end > 0 and moving[end]:           # already leaving again: go back to where it was at rest
        end -= 1
    while end > 0 and not moving[end - 1]:
        end -= 1
    if end == 0 or np.isnan(speed[end:]).any():
        return None
    onset = end - 1
    while onset > 0 and moving[onset - 1]:
        onset -= 1
    joint = TOE[side]
    return Plant(side, int(rows[end]), int(rows[onset]),
                 float(np.linalg.norm(xy[rows[end], joint] - xy[rows[onset], joint]) / height))


def last_three(xy, t, takeoff: int, height: float, direction: int, arm: str) -> tuple[list[Plant] | None, str]:
    """(third-last, second-last, last plant), or None and the reason."""
    off = "left" if arm == "right" else "right"
    plants = find_plants(xy, t, takeoff, height, direction)
    if len(plants) < 2:
        return None, "last two foot plants not found"
    last = plants[-2:]
    if [p.side for p in last] != [arm, off]:
        return None, "last two foot plants not in the expected order: " + ", ".join(p.side for p in last)
    first = front_foot_settled(xy, t, off, height, last[0].onset)
    if first is None:
        return None, "could not tell when the front foot was set before the big step"
    return [first, *last], ""
