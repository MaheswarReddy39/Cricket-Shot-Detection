import os
import cv2
import numpy as np
import tensorflow as tf
import subprocess
import shutil
from collections import Counter

from pose_detection import detect_pose
from normalize_pose import normalize_pose


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "cricket_shot_model.keras"
)

CLASSES_PATH = os.path.join(
    BASE_DIR,
    "models",
    "classes.npy"
)


# ============================================================
# FFMPEG PATH
# ============================================================

PROJECT_FFMPEG = os.path.join(
    BASE_DIR,
    "venv",
    "ffmpeg-9.0",
    "bin",
    "ffmpeg.exe"
)

if os.path.exists(PROJECT_FFMPEG):
    FFMPEG_PATH = PROJECT_FFMPEG
else:
    FFMPEG_PATH = shutil.which("ffmpeg")


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading cricket shot model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

classes = np.load(
    CLASSES_PATH,
    allow_pickle=True
)

classes = [
    str(x)
    for x in classes
]

print("Classes:", classes)


# ============================================================
# SKELETON CONNECTIONS
# ============================================================

SKELETON_CONNECTIONS = [

    (0, 1),
    (0, 2),

    (1, 3),
    (2, 4),

    (0, 5),
    (0, 6),

    (5, 6),

    (5, 7),
    (7, 9),

    (6, 8),
    (8, 10),

    (5, 11),
    (6, 12),

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16)
]


# ============================================================
# DRAW POSE
# ============================================================

def draw_pose(
    frame,
    keypoints,
    threshold=0.20
):

    if keypoints is None:
        return frame

    height, width = frame.shape[:2]

    points = []

    # MoveNet format:
    #
    # [y, x, confidence]

    for point in keypoints:

        y = float(point[0])
        x = float(point[1])
        confidence = float(point[2])

        if confidence >= threshold:

            px = int(
                x * width
            )

            py = int(
                y * height
            )

            points.append(
                (px, py)
            )

        else:

            points.append(
                None
            )


    # --------------------------------------------------------
    # Draw skeleton
    # --------------------------------------------------------

    for start, end in SKELETON_CONNECTIONS:

        if (
            start < len(points)
            and end < len(points)
        ):

            if (
                points[start] is not None
                and points[end] is not None
            ):

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    3
                )


    # --------------------------------------------------------
    # Draw GREEN keypoints
    # --------------------------------------------------------

    for point in points:

        if point is not None:

            cv2.circle(
                frame,
                point,
                7,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                frame,
                point,
                10,
                (255, 255, 255),
                2
            )


    return frame


# ============================================================
# PREDICT SHOT
# ============================================================

def predict_shot(keypoints):

    pose = normalize_pose(
        keypoints
    )

    pose = np.asarray(
        pose,
        dtype=np.float32
    )

    pose = pose.reshape(
        1,
        34
    )

    prediction = model.predict(
        pose,
        verbose=0
    )[0]

    index = int(
        np.argmax(prediction)
    )

    shot = classes[index]

    confidence = float(
        prediction[index]
    )

    return (
        shot,
        confidence,
        prediction
    )


# ============================================================
# CONVERT VIDEO TO H264
# ============================================================

def convert_to_h264(
    input_video,
    output_video
):

    if FFMPEG_PATH is None:

        raise RuntimeError(
            "FFmpeg not found."
        )

    command = [

        FFMPEG_PATH,

        "-y",

        "-i",
        input_video,

        "-c:v",
        "libx264",

        "-preset",
        "veryfast",

        "-crf",
        "23",

        "-pix_fmt",
        "yuv420p",

        "-movflags",
        "+faststart",

        "-an",

        output_video
    ]

    print(
        "\nConverting video to H.264..."
    )

    subprocess.run(
        command,
        check=True
    )

    print(
        "H.264 conversion completed!"
    )


# ============================================================
# PROCESS VIDEO
# ============================================================

def process_video(
    input_path,
    output_path
):

    print()
    print("=" * 60)
    print("CRICKET VIDEO ANALYSIS")
    print("=" * 60)

    cap = cv2.VideoCapture(
        input_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open input video."
        )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30


    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )


    print(
        "FPS:",
        fps
    )

    print(
        "Resolution:",
        width,
        "x",
        height
    )

    print(
        "Total Frames:",
        total_frames
    )


    # ========================================================
    # TEMP VIDEO
    # ========================================================

    temp_video = os.path.join(
        BASE_DIR,
        "temp_processed_video.mp4"
    )


    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        temp_video,
        fourcc,
        fps,
        (
            width,
            height
        )
    )


    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Could not create temporary video."
        )


    # ========================================================
    # VARIABLES
    # ========================================================

    predictions = []

    confidences = []

    frame_number = 0

    last_keypoints = None

    last_shot = "Detecting..."

    last_confidence = 0.0


    # ========================================================
    # PROCESS EVERY 10TH FRAME
    # ========================================================

    FRAME_SKIP = 10


    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1


        # ----------------------------------------------------
        # AI prediction
        # ----------------------------------------------------

        if frame_number % FRAME_SKIP == 0:

            try:

                keypoints = detect_pose(
                    frame
                )

                if keypoints is not None:

                    keypoints = np.asarray(
                        keypoints
                    )


                    if keypoints.shape == (17, 3):

                        good_points = int(
                            np.sum(
                                keypoints[:, 2]
                                >= 0.20
                            )
                        )


                        if good_points >= 8:

                            shot, confidence, _ = (
                                predict_shot(
                                    keypoints
                                )
                            )


                            last_keypoints = (
                                keypoints
                            )

                            last_shot = shot

                            last_confidence = (
                                confidence
                            )


                            predictions.append(
                                shot
                            )

                            confidences.append(
                                confidence
                            )


            except Exception as e:

                print(
                    f"Frame {frame_number} error: {e}"
                )


        # ----------------------------------------------------
        # Draw previous/latest pose
        # ----------------------------------------------------

        if last_keypoints is not None:

            frame = draw_pose(
                frame,
                last_keypoints
            )


        # ====================================================
        # RESULT BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (20, 20),
            (520, 125),
            (0, 0, 0),
            -1
        )


        cv2.putText(
            frame,
            f"SHOT: {last_shot}",
            (35, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )


        cv2.putText(
            frame,
            f"Confidence: {last_confidence * 100:.1f}%",
            (35, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


        cv2.putText(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            (35, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )


        # ----------------------------------------------------
        # Write frame
        # ----------------------------------------------------

        writer.write(
            frame
        )


    # ========================================================
    # RELEASE
    # ========================================================

    cap.release()

    writer.release()


    # ========================================================
    # CONVERT TO H264
    # ========================================================

    final_output = os.path.abspath(
        output_path
    )

    convert_to_h264(
        temp_video,
        final_output
    )


    # Remove temporary video

    if os.path.exists(
        temp_video
    ):

        os.remove(
            temp_video
        )


    # ========================================================
    # FINAL RESULT
    # ========================================================

    if len(predictions) > 0:

        counter = Counter(
            predictions
        )

        final_shot = (
            counter.most_common(1)[0][0]
        )

        stability = (
            counter[final_shot]
            /
            len(predictions)
        ) * 100

        average_confidence = (
            np.mean(confidences)
            * 100
        )

    else:

        final_shot = "Unknown"

        stability = 0

        average_confidence = 0


    print()
    print("=" * 60)
    print("VIDEO ANALYSIS COMPLETE")
    print("=" * 60)

    print(
        "Detected Shot :",
        final_shot
    )

    print(
        "Stability     :",
        f"{stability:.2f}%"
    )

    print(
        "Avg Confidence:",
        f"{average_confidence:.2f}%"
    )

    print(
        "Frames        :",
        total_frames
    )

    print(
        "Predictions   :",
        len(predictions)
    )

    print(
        "Output Video  :",
        final_output
    )

    print("=" * 60)


    return {
        "shot": final_shot,
        "stability": stability,
        "confidence": average_confidence,
        "frames": total_frames,
        "predictions": len(predictions),
        "output": final_output
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    input_video = os.path.join(
        BASE_DIR,
        "test_videos",
        "cricket_shot.mp4"
    )

    output_video = os.path.join(
        BASE_DIR,
        "test_videos",
        "processed_cricket_shot.mp4"
    )


    result = process_video(
        input_video,
        output_video
    )


    print(
        "\nFINAL RESULT:"
    )

    print(
        result
    )