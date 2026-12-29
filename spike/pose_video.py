"""Full-frame pose for a solo set, on CPU, with no detector or tracker.

Landmarks are stored in pixels of the upright source video, with the real timestamp of every frame and
MediaPipe's own visibility. A frame with no pose is NaN: nothing is filled in. The main pass uses
num_poses=1, so it cannot say that somebody else is in view; a second, sparse pass looks for two people.

    python3 -m spike.pose_video vbPracticeFilm/IMG_3772.MOV      # writes demo_data/<name>/pose_<model>.npz
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from pose_on_crops import make_options
from utils import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "demo_data"
SHORT_SIDE = 720            # frames are shrunk to this before pose
SECOND_PERSON_EVERY_MS = 500
SECOND_PERSON_MIN_GAP = 0.5  # hips at least this many torso lengths apart, else it is the same body twice
N_JOINTS = 33


@dataclass
class PoseTrack:
    t_ms: np.ndarray        # (frames,)
    xy: np.ndarray          # (frames, 33, 2) source pixels, NaN when no pose
    vis: np.ndarray         # (frames, 33), 0 when no pose
    width: int
    height: int
    fps: float
    two_people_ms: np.ndarray  # times at which the sparse check saw two people
    timing: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t_ms=self.t_ms, xy=self.xy, vis=self.vis, two_people_ms=self.two_people_ms,
                            meta=json.dumps({"width": self.width, "height": self.height, "fps": self.fps,
                                             "timing": self.timing}))

    @classmethod
    def load(cls, path: Path) -> "PoseTrack":
        with np.load(path) as d:
            return cls(t_ms=d["t_ms"], xy=d["xy"], vis=d["vis"], two_people_ms=d["two_people_ms"],
                       **json.loads(str(d["meta"])))


def _two_different_people(poses) -> bool:
    if len(poses) < 2:
        return False
    def centre(p, a, b):
        return np.array([(p[a].x + p[b].x) / 2, (p[a].y + p[b].y) / 2])
    hips = [centre(p, 23, 24) for p in poses[:2]]
    torso = max(np.linalg.norm(centre(p, 11, 12) - h) for p, h in zip(poses, hips))
    return bool(np.linalg.norm(hips[0] - hips[1]) > SECOND_PERSON_MIN_GAP * torso)


def _read_frames(cap, fps: float, out: queue.Queue, stop: threading.Event, spent: dict) -> None:
    """Decode and shrink frames in a thread, so pose does not wait for the decoder. Ends with None or an error."""
    def put(item) -> None:
        while not stop.is_set():
            try:
                return out.put(item, timeout=0.2)
            except queue.Full:
                continue
    last = None
    try:
        while not stop.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)   # after read(): the time of this frame
            height, width = frame.shape[:2]
            if last is not None and t_ms < last + 1:   # MediaPipe needs increasing whole milliseconds
                t_ms = last + 1000.0 / fps
            last = t_ms
            scale = min(1.0, SHORT_SIDE / min(width, height))
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            spent["read_resize_s"] += time.perf_counter() - t0
            put((t_ms, rgb, width, height))
        put(None)
    except Exception as error:  # handed to run_pose, which raises it
        put(error)


def run_pose(video: Path, model: str = "full", progress=None) -> PoseTrack:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pair_options = make_options(model)
    pair_options.num_poses = 2
    pair_options.running_mode = mp.tasks.vision.RunningMode.IMAGE
    landmarker_class = mp.tasks.vision.PoseLandmarker
    spent = {"read_resize_s": 0.0, "pose_s": 0.0, "second_person_check_s": 0.0}
    times, xys, viss, two = [], [], [], []
    next_check, width, height = 0.0, 0, 0
    frames, stop = queue.Queue(maxsize=16), threading.Event()
    reader = threading.Thread(target=_read_frames, args=(cap, fps, frames, stop, spent), daemon=True)
    started = time.perf_counter()
    reader.start()
    try:
        with landmarker_class.create_from_options(make_options(model)) as single, \
                landmarker_class.create_from_options(pair_options) as pair:
            while (item := frames.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                t_ms, rgb, width, height = item
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                t1 = time.perf_counter()
                result = single.detect_for_video(image, int(round(t_ms)))
                t2 = time.perf_counter()
                if t_ms >= next_check:
                    next_check = t_ms + SECOND_PERSON_EVERY_MS
                    if _two_different_people(pair.detect(image).pose_landmarks):
                        two.append(t_ms)
                spent["pose_s"] += t2 - t1
                spent["second_person_check_s"] += time.perf_counter() - t2
                xy, vis = np.full((N_JOINTS, 2), np.nan), np.zeros(N_JOINTS)
                if result.pose_landmarks:
                    xy = np.array([(l.x * width, l.y * height) for l in result.pose_landmarks[0]])
                    vis = np.array([l.visibility for l in result.pose_landmarks[0]])
                times.append(t_ms); xys.append(xy); viss.append(vis)
                if progress and len(times) % 30 == 0:
                    progress(min(1.0, len(times) / max(expected, 1)))
    finally:
        stop.set()
        reader.join()
        cap.release()
    spent["total_s"] = time.perf_counter() - started   # reading overlaps pose, so stages add up to more
    if not times:
        raise ValueError(f"No frames could be read from {video}")
    return PoseTrack(np.array(times), np.array(xys), np.array(viss), width, height, fps, np.array(two),
                     {k: round(v, 2) for k, v in spent.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    args = ap.parse_args()
    track = run_pose(args.video, args.model)
    out = DATA_DIR / args.video.stem / f"pose_{args.model}.npz"
    track.save(out)
    posed = np.isfinite(track.xy[:, 0, 0]).mean()
    print(f"{out}: {len(track.t_ms)} frames, {track.width}x{track.height}, {track.fps:.2f} fps, "
          f"pose on {posed:.1%}, two people seen at {len(track.two_people_ms)} checks, timing {track.timing}")


if __name__ == "__main__":
    main()
