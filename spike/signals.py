"""Shared helpers: cleaned landmark signals and body scale. Distances are in standing heights (H)."""
from __future__ import annotations

import numpy as np

from smooth_run import MIN_SEGMENT_FRAMES, hampel, lowpass, segments
from spike.pose_video import PoseTrack

NOSE = 0
SHOULDER, ELBOW, WRIST = {"left": 11, "right": 12}, {"left": 13, "right": 14}, {"left": 15, "right": 16}
HIP, KNEE, ANKLE = {"left": 23, "right": 24}, {"left": 25, "right": 26}, {"left": 27, "right": 28}
HEEL, TOE = {"left": 29, "right": 30}, {"left": 31, "right": 32}
LEG_JOINTS = tuple(range(23, 33))
VISIBLE = 0.5
LEG_CUTOFF_HZ = 6.0
HEIGHT_WINDOW_MS = 3000


def clean(track: PoseTrack) -> np.ndarray:
    """Outlier removal on every joint, low-pass on hips and legs only (PRD R7). Gaps stay NaN."""
    xy = track.xy.copy()
    posed = np.where(np.isfinite(xy[:, 0, 0]))[0]
    if len(posed) == 0:
        return xy
    for seg in segments(posed):
        rows = posed[seg]
        if len(rows) < MIN_SEGMENT_FRAMES:
            continue
        for joint in range(xy.shape[1]):
            part, _ = hampel(xy[rows, joint], 1, 1)   # already in pixels
            if joint in LEG_JOINTS:
                part = lowpass(part, LEG_CUTOFF_HZ, track.fps)
            xy[rows, joint] = part
    return xy


def midpoint(xy: np.ndarray, pair: dict) -> np.ndarray:
    return (xy[:, pair["left"]] + xy[:, pair["right"]]) / 2


def nan_median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float("nan")


def body_height(xy: np.ndarray, t_ms: np.ndarray, at: int) -> float:
    """Median nose-to-ankle distance in pixels over the HEIGHT_WINDOW_MS before frame `at`.

    Local, because the player gets bigger in the picture when walking towards the camera."""
    window = (t_ms <= t_ms[at]) & (t_ms >= t_ms[at] - HEIGHT_WINDOW_MS)
    return nan_median((midpoint(xy, ANKLE)[:, 1] - xy[:, NOSE, 1])[window])


def velocity(values: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """Per second, central difference. NaN next to a gap."""
    return np.gradient(values, t_ms / 1000.0, axis=0)
