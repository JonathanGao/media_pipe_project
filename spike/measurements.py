"""Measurement registry (PRD, "Measurement framework").

A measurement is one function plus one @register entry saying what it needs. measure() does the rest for
every measurement: it checks the evidence window (pose present, one person, joints visible, events known)
and returns a value or not_measured with a reason. To add one: write the function, register it, test it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from spike.signals import HEEL, HIP, TOE, VISIBLE, midpoint

MAX_BAD_FRAMES = 0.2     # share of the window in which a needed joint may be below VISIBLE
JUMP_H = 0.35            # hips moving this far between two frames = pose jumped to something else


@dataclass
class RepContext:
    xy: np.ndarray
    vis: np.ndarray
    t: np.ndarray
    height: float
    arm: str
    events: dict[str, int | None]          # event name -> frame index
    event_reason: str = ""                 # why step events are unknown
    two_people_ms: np.ndarray = field(default_factory=lambda: np.array([]))

    def ms(self, event: str) -> float:
        return float(self.t[self.events[event]])


@dataclass(frozen=True)
class Measurement:
    id: str
    label: str
    unit: str
    joints: tuple[int, ...]
    actions: tuple[str, ...]
    events: tuple[str, ...]                # needed; the evidence window runs from the first to the last
    pad_ms: tuple[float, float]            # extra time before and after
    compute: Callable[[RepContext], float]


REGISTRY: dict[str, Measurement] = {}


def register(**entry):
    def add(function):
        if entry["id"] in REGISTRY:
            raise ValueError(f"Measurement {entry['id']} is already registered")
        REGISTRY[entry["id"]] = Measurement(compute=function, **entry)
        return function
    return add


def measure(m: Measurement, rep: RepContext) -> dict:
    out = {"value": None, "unit": m.unit, "status": "not_measured", "reason": "", "window_ms": None}
    missing = [e for e in m.events if rep.events.get(e) is None]
    if missing:
        out["reason"] = rep.event_reason or "event unknown: " + ", ".join(missing)
        return out
    times = [rep.ms(e) for e in m.events]
    start, end = min(times) - m.pad_ms[0], max(times) + m.pad_ms[1]
    out["window_ms"] = [round(start), round(end)]
    w = np.where((rep.t >= start) & (rep.t <= end))[0]
    hips = midpoint(rep.xy, HIP)[w]
    if np.isnan(hips).any():
        out["reason"] = "player lost: no pose on some frames"
    elif np.any((rep.two_people_ms >= start - 500) & (rep.two_people_ms <= end + 500)):
        out["reason"] = "someone else is in the picture"
    elif np.any(np.linalg.norm(np.diff(hips, axis=0), axis=1) > JUMP_H * rep.height):
        out["reason"] = "the skeleton jumped: possibly another person"
    elif np.any((rep.vis[np.ix_(w, m.joints)] < VISIBLE).mean(axis=0) > MAX_BAD_FRAMES):
        out["reason"] = "a needed joint is hidden or out of view"
    else:
        value = m.compute(rep)
        if value is None or not np.isfinite(value):
            out["reason"] = "could not be calculated"
        else:
            out.update(value=round(float(value), 3), status="measured")
    return out


FEET = (HEEL["left"], HEEL["right"], TOE["left"], TOE["right"])
APPROACHES = ("approach_footwork", "full_approach")


@register(id="last_two_steps_rhythm", label="Last step time ÷ second-to-last step time", unit="ratio",
          joints=FEET, actions=APPROACHES, events=("third_last_plant", "second_last_plant", "last_plant"),
          pad_ms=(0, 0))
def last_two_steps_rhythm(rep: RepContext) -> float:
    """Below 1 = the last step is quicker than the one before it."""
    last = rep.ms("last_plant") - rep.ms("second_last_plant")
    before = rep.ms("second_last_plant") - rep.ms("third_last_plant")
    return last / before if before > 0 else float("nan")


@register(id="last_step_ms", label="Last step time", unit="ms", joints=FEET, actions=APPROACHES,
          events=("second_last_plant", "last_plant"), pad_ms=(0, 0))
def last_step_ms(rep: RepContext) -> float:
    return rep.ms("last_plant") - rep.ms("second_last_plant")
