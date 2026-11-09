import json
import sqlite3
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from pathlib import Path

cwd = Path.cwd()
databasePath = cwd / "databases"

sampleLandmarksDatabase = databasePath / "sampleLandmarks.db"


def _connect():
    databasePath.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(sampleLandmarksDatabase)


def ensure_tables(conn=None):
    """Create runIds, landmarks, ground_truth, and pose_speed_benchmarks if needed."""
    owns_connection = conn is None
    if owns_connection:
        conn = _connect()
    cursor = conn.cursor()

    # Create table to track run ids if it doesn't exist.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS runIds (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        video_id TEXT NOT NULL,
        model_version TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        settings_json TEXT
    )
    """)

    # Databases created before settings_json existed need the column added.
    runIdColumns = {row[1] for row in cursor.execute("PRAGMA table_info(runIds)")}
    if "settings_json" not in runIdColumns:
        cursor.execute("ALTER TABLE runIds ADD COLUMN settings_json TEXT")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS landmarks (
        run_id INTEGER NOT NULL,
        video_id TEXT NOT NULL,
        person_id INTEGER NOT NULL,
        frame_number INTEGER NOT NULL,
        timestamp REAL NOT NULL,
        idx INTEGER NOT NULL,
        x REAL NOT NULL,
        y REAL NOT NULL,
        z REAL NOT NULL,
        visibility REAL NOT NULL,
        presence REAL NOT NULL,
        PRIMARY KEY (run_id, person_id, frame_number, idx)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ground_truth (
        video_id TEXT NOT NULL,
        frame_number INTEGER NOT NULL,
        timestamp_ms REAL NOT NULL,
        idx INTEGER NOT NULL,
        x REAL NOT NULL,
        y REAL NOT NULL,
        PRIMARY KEY (video_id, frame_number, idx)
    )
    """)

    # Speed tests only (benchmark_pose_speed.py). Separate from pose runIds/landmarks.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS pose_speed_benchmarks (
        benchmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id INTEGER NOT NULL,
        video_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        device TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        frames_timed INTEGER NOT NULL,
        warmup_frames INTEGER NOT NULL,
        total_inference_ms REAL NOT NULL,
        mean_ms_per_frame REAL NOT NULL,
        estimated_fps REAL NOT NULL,
        frames_with_detection INTEGER NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    if owns_connection:
        conn.close()


def next_pose_speed_batch_id(cursor: sqlite3.Cursor) -> int:
    """Return the next batch_id for a speed-benchmark script run."""
    row = cursor.execute(
        "SELECT COALESCE(MAX(batch_id), 0) + 1 FROM pose_speed_benchmarks"
    ).fetchone()
    return int(row[0])


def record_pose_speed_benchmark(
    cursor: sqlite3.Cursor,
    *,
    batch_id: int,
    video_id: str,
    model_name: str,
    device: str,
    width: int,
    height: int,
    frames_timed: int,
    warmup_frames: int,
    total_inference_ms: float,
    mean_ms_per_frame: float,
    estimated_fps: float,
    frames_with_detection: int,
) -> int:
    """Insert one speed-benchmark row. Caller owns the connection and commits."""
    cursor.execute(
        """
        INSERT INTO pose_speed_benchmarks (
            batch_id, video_id, model_name, device, width, height,
            frames_timed, warmup_frames, total_inference_ms, mean_ms_per_frame,
            estimated_fps, frames_with_detection
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING benchmark_id
        """,
        (
            batch_id,
            video_id,
            model_name,
            device,
            width,
            height,
            frames_timed,
            warmup_frames,
            total_inference_ms,
            mean_ms_per_frame,
            estimated_fps,
            frames_with_detection,
        ),
    )
    benchmark_id = cursor.fetchone()[0]
    print(
        f"Benchmark ID: {benchmark_id} (batch {batch_id}) "
        f"inserted for video: {video_id} and model: {model_name}"
    )
    return benchmark_id


def recordAndReturnRunId(cursor: sqlite3.Cursor, videoId: str, modelVersion: str, settings: dict | None = None):
    # The caller owns the connection, so the caller commits.
    # Get the current run id to insert into the landmarks table.
    # modelVersion is the run settings tag from _build_run_tag (model, weights file, and confidence settings).
    # settings holds every option the landmarker was created with and is stored as JSON.
    settingsJson = json.dumps(settings, sort_keys=True) if settings is not None else None
    cursor.execute("""
    INSERT INTO runIds (video_id, model_version, settings_json) VALUES (?, ?, ?)
    RETURNING run_id
    """, (videoId, modelVersion, settingsJson))
    runId = cursor.fetchone()[0]

    print(f"Run ID: {runId} inserted for video: {videoId} and model: {modelVersion}")

    return runId


def recordSampleFrameLandmarks(cursor: sqlite3.Cursor, idx: int, runId: int, landmark: NormalizedLandmark, videoId: str, personId: int, frameNumber: int, timestamp: float):
    # The caller owns the connection and commits in batches.
    cursor.execute("""
    INSERT INTO landmarks (run_id, video_id, person_id, frame_number, timestamp, idx, x, y, z, visibility, presence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (runId, videoId, personId, frameNumber, timestamp, idx, landmark.x, landmark.y, landmark.z, landmark.visibility, landmark.presence))


def upsertGroundTruthJoint(videoId: str, frameNumber: int, timestampMs: float, idx: int, x: float, y: float):
    """Insert or replace one ground-truth joint (normalized x/y in [0, 1])."""
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO ground_truth (video_id, frame_number, timestamp_ms, idx, x, y)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(video_id, frame_number, idx) DO UPDATE SET
        timestamp_ms = excluded.timestamp_ms,
        x = excluded.x,
        y = excluded.y
    """, (videoId, frameNumber, timestampMs, idx, x, y))
    conn.commit()
    conn.close()


def deleteGroundTruthFrame(videoId: str, frameNumber: int):
    """Remove all ground-truth joints for one frame (used when re-labeling)."""
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM ground_truth WHERE video_id = ? AND frame_number = ?",
        (videoId, frameNumber),
    )
    conn.commit()
    conn.close()


def loadGroundTruth(videoId: str):
    """Return list of (frame_number, timestamp_ms, idx, x, y) for a video."""
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT frame_number, timestamp_ms, idx, x, y
    FROM ground_truth
    WHERE video_id = ?
    ORDER BY frame_number, idx
    """, (videoId,))
    rows = cursor.fetchall()
    conn.close()
    return rows


def loadRunsForVideo(videoId: str):
    """Return list of (run_id, model_version, settings_json) for a video. settings_json is None for older runs."""
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT run_id, model_version, settings_json
    FROM runIds
    WHERE video_id = ?
    ORDER BY run_id
    """, (videoId,))
    rows = cursor.fetchall()
    conn.close()
    return rows


def loadLandmarksForRun(runId: int, videoId: str):
    """Return list of (frame_number, person_id, idx, x, y) for a run."""
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT frame_number, person_id, idx, x, y
    FROM landmarks
    WHERE run_id = ? AND video_id = ?
    ORDER BY frame_number, person_id, idx
    """, (runId, videoId))
    rows = cursor.fetchall()
    conn.close()
    return rows
