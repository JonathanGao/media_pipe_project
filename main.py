import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles

from pathlib import Path
import cv2

from sqlManager import recordSampleFrameLandmarks, recordAndReturnRunId, _connect, ensure_tables
from utils import (
    MODEL_PATHS,
    get_model_settings,
    _normalize_analyze_timestamps,
    _timestamp_should_be_analyzed,
    _build_run_tag,
    _collect_run_settings,
    _with_run_settings_in_path,
)

model_settings = get_model_settings()

# Define paths that will remain constant
cwd = Path.cwd()
sampleVideoPath = cwd / "sampleVids"
filmVideoPath = cwd / "vbPracticeFilm"
outputVideoPath = cwd / "outputVids"

# create shortcuts for base options and vision running mode
baseOptions = mp.tasks.BaseOptions
visionRunningMode = mp.tasks.vision.RunningMode

# Define the different models
holisticLandmarker = mp.tasks.vision.HolisticLandmarker
holisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions

poseLandmarker = mp.tasks.vision.PoseLandmarker
poseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

# Define options for the holistic landmarker.
options1 = holisticLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["holisticLandmarkerModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    min_face_detection_confidence=0.7,
    min_pose_detection_confidence=0.7,
    min_hand_landmarks_confidence=0.7,
    min_pose_landmarks_confidence=0.7,
)

# Define options for the pose landmarker.
options2 = poseLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["PoseLandmarkerModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    num_poses=4,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.8,
    min_tracking_confidence=0.6,
)

options3 = poseLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["PoseLandmarkerLiteModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    num_poses=4,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.8,
    min_tracking_confidence=0.6,
)

options4 = poseLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["PoseLandmarkerLiteModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.8,
    min_tracking_confidence=0.6,
)

options5 = poseLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["PoseLandmarkerModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.8,
    min_tracking_confidence=0.6,
)

options7 = poseLandmarkerOptions(
    base_options=baseOptions(model_asset_path=str(MODEL_PATHS["PoseLandmarkerHeavyModelPath"])),
    running_mode=visionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.8,
    min_tracking_confidence=0.6,
)

# Same settings for a direct Lite vs Full vs Heavy accuracy comparison.
POSE_COMPARISON_OPTIONS = (options4, options5, options7)

# Define the different sample videos.
sample1VideoName = "TheSpikeTORQVB.mp4"
sample2VideoName = "ElevateYourself.mp4"
sample3VideoName = "EiroMotiko.mp4"
sample4VideoName = "Azamgarh.mp4"
sample5VideoName = "USAvsCuba.mp4"
sample6VideoName = "HittingLines.mp4"

output1VideoPath = outputVideoPath / sample1VideoName.replace(".mp4", "_output.mp4")
output2VideoPath = outputVideoPath / sample2VideoName.replace(".mp4", "_output.mp4")
output3VideoPath = outputVideoPath / sample3VideoName.replace(".mp4", "_output.mp4")
output4VideoPath = outputVideoPath / sample4VideoName.replace(".mp4", "_output.mp4")
output5VideoPath = outputVideoPath / sample5VideoName.replace(".mp4", "_output.mp4")
output6VideoPath = outputVideoPath / sample6VideoName.replace(".mp4", "_output.mp4")

film3670VideoName = "IMG_3670.MOV";
film3671VideoName = "IMG_3671.MOV";
film3672VideoName = "IMG_3672.MOV";

output3670Path = outputVideoPath / film3670VideoName.replace(".MOV", "_output.mp4")
output3671Path = outputVideoPath / film3671VideoName.replace(".MOV", "_output.mp4")
output3672Path = outputVideoPath / film3672VideoName.replace(".MOV", "_output.mp4")

film3672TrackingVideoName = "3672Tracking.mp4"
film3672TrackingOutputPath = outputVideoPath / film3672TrackingVideoName.replace(".mp4", "_output.mp4")

film3672TrackingCroppedVideoName = "3672TrackingCropped.mp4"
film3672TrackingCroppedOutputPath = outputVideoPath / film3672TrackingCroppedVideoName.replace(".mp4", "_output.mp4")

film3677CroppedVideoName = "IMG_3677Cropped.mp4"
film3677CroppedOutputPath = outputVideoPath / film3677CroppedVideoName.replace(".mp4", "_output.mp4")

# Crops from track_and_crop.py live under vbPracticeFilm/tracked/.
# Replace the player slug with the name you typed when selecting (sanitized).
trackedVideoPath = filmVideoPath / "tracked"
filmTrackedExampleVideoName = "3672Tracking_Alex.mp4"
filmTrackedExampleOutputPath = outputVideoPath / filmTrackedExampleVideoName.replace(
    ".mp4", "_output.mp4"
)

filmTracked3677VideoName = "IMG_3677_0s-1m30s_enroll_until_lost_hold_amaaru.mp4"
filmTracked3677OutputPath = outputVideoPath / filmTracked3677VideoName.replace(".mp4", "_output.mp4")

filmTrackedIndonesiaVideoName = "indonesia_volleyball_enroll_until_lost_hold_outside.mp4"
filmTrackedIndonesiaOutputPath = outputVideoPath / filmTrackedIndonesiaVideoName.replace(".mp4", "_output.mp4")

# Example (after track_and_crop.py):
# processVideo(
#     filmTrackedExampleVideoName,
#     filmTrackedExampleOutputPath,
#     poseLandmarker,
#     options5,
#     trackedVideoPath,
# )

# Landmarks are committed to the database once every this many frames.
COMMIT_EVERY_N_FRAMES = 300

# Processes the video and records the landmarks
def processVideo(
    videoPath,
    outputPath,
    landmarkerModelChosen,
    landmarkerOptions,
    sampleVideoDirectory,
    analyze_timestamps=None,
):
    # Open video file for reading
    inputPath = sampleVideoDirectory / videoPath
    cap = cv2.VideoCapture(str(inputPath))
    # OpenCV doesn't raise on a missing/unreadable file, so stop before a run is recorded.
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {inputPath}")

    # Get properties of video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    analyze_ranges = _normalize_analyze_timestamps(analyze_timestamps, fps)

    # Include model + settings in the saved filename for this run.
    # Name of the module-level variable holding these options (e.g. "options3"), if there is one.
    optionsName = next(
        (name for name, value in globals().items() if value is landmarkerOptions), None
    )
    outputPath = _with_run_settings_in_path(
        outputPath, landmarkerModelChosen, landmarkerOptions, analyze_timestamps,
        optionsName=optionsName, videoName=videoPath,
    )

    # Define codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(outputPath), fourcc, fps, (width, height))

    frameNumber = 0

    # One connection for the whole run; landmarks are committed in batches.
    conn = _connect()
    ensure_tables(conn)
    cursor = conn.cursor()

    try:
        with landmarkerModelChosen.create_from_options(landmarkerOptions) as landmarker:
            runTag = _build_run_tag(landmarkerModelChosen, landmarkerOptions, analyze_timestamps)
            runSettings = _collect_run_settings(landmarkerModelChosen, landmarkerOptions, analyze_timestamps)
            runId = recordAndReturnRunId(cursor, videoPath, runTag, runSettings)
            # Commit the run row now so it is saved even if processing fails later.
            conn.commit()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frameNumber += 1

                # Get frame timestamp in milliseconds (required for VIDEO mode)
                frame_timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

                if _timestamp_should_be_analyzed(frame_timestamp_ms, analyze_ranges):
                    # Convert OpenCV BGR image to MediaPipe Image object
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                    # Perform detection for video frame
                    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

                    # Draw pose landmarks + skeleton connections (like MediaPipe demos).
                    # draw_landmarks hides points with visibility/presence < 0.5, so clear
                    # those scores first to force drawing every joint (including "out of view").
                    if result.pose_landmarks:

                        for personId, person in enumerate(result.pose_landmarks):
                            for idx, landmark in enumerate(person):
                                if idx in model_settings.saved_joints:
                                    landmark.visibility = 1.0
                                    landmark.presence = 1.0
                                    recordSampleFrameLandmarks(cursor, idx, runId, landmark, videoPath, personId, frameNumber, frame_timestamp_ms)
                                else:
                                    landmark.visibility = 0.0
                                    landmark.presence = 0.0

                            drawing_utils.draw_landmarks(
                                frame,
                                person,
                                model_settings.skeleton_connections,
                                landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
                            )

                    out.write(frame)

                if frameNumber % COMMIT_EVERY_N_FRAMES == 0:
                    conn.commit()
    finally:
        # Runs on normal finish, crash, or Ctrl+C so processed frames are kept.
        conn.commit()
        conn.close()

        # Release the video capture and writer objects.
        cap.release()
        out.release()

    # Print video properties
    print("---------------Input Video Properties---------------")
    print("Width:", width)
    print("Height:", height)
    print("FPS:", fps)
    print("Writer opened:", out.isOpened())
    print("----------------------------------------------------")
    print("\n")

    # Print output video properties
    print("---------------Output Video Properties---------------")
    print("Output exists:", outputPath.exists())
    print("Output size:", outputPath.stat().st_size, "bytes")
    print(f"Output video saved to {outputPath}")
    print("----------------------------------------------------")

if __name__ == "__main__":
    for comparison_options in POSE_COMPARISON_OPTIONS:
        processVideo(
            filmTrackedIndonesiaVideoName,
            filmTrackedIndonesiaOutputPath,
            poseLandmarker,
            comparison_options,
            trackedVideoPath,
        )