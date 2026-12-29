"""Short browser-playable (H.264) clips of each rep with the skeleton drawn on."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from pose_on_crops import VISIBLE
from utils import get_model_settings

settings = get_model_settings()
CLIP_WIDTH = 960
WORKERS = 3
GREEN, WHITE = (0, 220, 0), (255, 255, 255)


def draw_skeleton(frame: np.ndarray, xy: np.ndarray, vis: np.ndarray) -> None:
    """Same style as pose_on_crops.py: solid dot = visible, hollow = guessed. xy in this frame's pixels."""
    if np.isnan(xy).any():
        return
    px = {int(j): tuple(int(round(v)) for v in xy[int(j)]) for j in settings.saved_joints}
    for c in settings.skeleton_connections:
        cv2.line(frame, px[c.start], px[c.end], GREEN, 2, cv2.LINE_AA)
    for j, point in px.items():
        solid = vis[j] >= VISIBLE
        cv2.circle(frame, point, 4, GREEN if solid else WHITE, -1 if solid else 1, cv2.LINE_AA)


def write_clip(video: Path, out: Path, track, first: int, last: int, label: str) -> None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    scale = min(1.0, CLIP_WIDTH / track.width)
    size = tuple(int(round(v * scale / 2)) * 2 for v in (track.width, track.height))  # H.264 needs even sizes
    with av.open(str(out), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(track.fps).limit_denominator(1000),
                                      options={"crf": "23", "preset": "veryfast", "movflags": "+faststart"})
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        for i in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            draw_skeleton(frame, track.xy[i] * scale, track.vis[i])
            cv2.putText(frame, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
        container.mux(stream.encode())
    cap.release()


def write_clips(video: Path, track, jobs: list[tuple[Path, int, int, str]]) -> None:
    with ThreadPoolExecutor(WORKERS) as pool:
        for done in [pool.submit(write_clip, video, out, track, a, b, label) for out, a, b, label in jobs]:
            done.result()
