"""Frame timestamps from real files (written here, no pose run)."""
import queue
import threading

import cv2
import numpy as np
import pytest

from spike.pose_video import _read_frames


@pytest.mark.parametrize("fps", [30, 60])
def test_timestamps_increase_by_one_frame(tmp_path, fps):
    path = str(tmp_path / "v.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(40):
        writer.write(np.full((48, 64, 3), i * 5, np.uint8))
    writer.release()
    frames = queue.Queue()
    _read_frames(cv2.VideoCapture(path), fps, frames, threading.Event(), {"read_resize_s": 0.0})
    items = list(frames.queue)
    assert items[-1] is None and len(items) == 41
    times = [i[0] for i in items[:-1]]
    assert np.diff(times) == pytest.approx(1000 / fps, abs=0.1)
    assert np.all(np.diff(np.round(times)) >= 1)
