import cv2
import os
import numpy as np
from collections import Counter

import tensorflow as tf

from pose_detection import detect_pose
from normalize_pose import normalize_pose


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
# LOAD MODEL
# ============================================================

print("Loading cricket shot model...")

model = tf.keras.models.load_model(MODEL_PATH)

classes = np.load(
    CLASSES_PATH,
    allow_pickle=True
)

classes = list(classes)

print("Classes:", classes)


# ============================================================
# MOVE NET KEYPOINT CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),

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

def draw_pose(frame, keypoints, confidence_threshold=0.20):

    if keypoints is None:
        return frame

    height, width = frame.shape[:2]

    points = []

    # --------------------------------------------------------
    # KEYPOINT FORMAT
    # [x, y, confidence]
    # --------------------------------------------------------

    for point in keypoints:

        x = float(point[0])
        y = float(point[1])
        confidence = float(point[2])

        # MoveNet coordinates are normally normalized
        if 0 <= x <= 1 and 0 <= y <= 1:

            px = int(x * width)
            py = int(y * height)

        else:

            px = int(x)
            py = int(y)

        if confidence >= confidence_threshold:

            points.append((px, py))

            # Green point
            cv2.circle(
                frame,
                (px, py),
                5,
                (0, 255, 0),
                -1
            )

        else:

            points.append(None)

    # --------------------------------------------------------
    # DRAW CONNECTIONS
    # --------------------------------------------------------

    for start, end in POSE_CONNECTIONS:

        if start < len(points) and end < len(points):

            if points[start] is not None and points[end] is not None:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

    return frame


# ============================================================
# PREDICT SHOT
# ============================================================

def predict_shot(keypoints):

    pose = normalize_pose(keypoints)

    pose = np.asarray(
        pose,
        dtype=np.float32
    )

    pose = np.expand_dims(
        pose,
        axis=0
    )

    predictions = model.predict(
        pose,
        verbose=0
    )[0]

    class_index = int(
        np.argmax(predictions)
    )

    confidence = float(
        predictions[class_index]
    )

    shot = classes[class_index]

    return shot, confidence, predictions


# ============================================================
# PROCESS VIDEO
# ============================================================

def process_video(
    input_path,
    output_path,
    frame_skip=5
):

    print()
    print("=" * 60)
    print("CRICKET VIDEO ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():

        raise ValueError(
            f"Could not open video: {input_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 25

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

    print("FPS:", fps)
    print("Resolution:", width, "x", height)
    print("Total Frames:", total_frames)

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    output_dir = os.path.dirname(
        output_path
    )

    if output_dir:
        os.makedirs(
            output_dir,
            exist_ok=True
        )

    # --------------------------------------------------------
    # VIDEO WRITER
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        raise ValueError(
            "Could not create output video."
        )

    # --------------------------------------------------------
    # VARIABLES
    # --------------------------------------------------------

    predictions_history = []

    confidence_history = []

    frame_number = 0

    last_shot = "Detecting..."

    last_confidence = 0.0

    last_keypoints = None

    processed_predictions = 0

    # --------------------------------------------------------
    # PROCESS FRAMES
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        # ----------------------------------------------------
        # Run AI only every N frames
        # ----------------------------------------------------

        if frame_number % frame_skip == 0:

            try:

                keypoints = detect_pose(frame)

                last_keypoints = keypoints

                if keypoints is not None:

                    keypoints = np.asarray(
                        keypoints
                    )

                    # Need 17 keypoints
                    if keypoints.shape[0] >= 17:

                        confidence = np.mean(
                            keypoints[:, 2]
                        )

                        if confidence >= 0.20:

                            shot, shot_confidence, _ = predict_shot(
                                keypoints
                            )

                            last_shot = shot

                            last_confidence = shot_confidence

                            predictions_history.append(
                                shot
                            )

                            confidence_history.append(
                                shot_confidence
                            )

                            processed_predictions += 1

            except Exception as e:

                print(
                    f"Frame {frame_number} error: {e}"
                )

        # ----------------------------------------------------
        # DRAW POSE
        # ----------------------------------------------------

        if last_keypoints is not None:

            try:

                frame = draw_pose(
                    frame,
                    last_keypoints
                )

            except Exception:
                pass

        # ----------------------------------------------------
        # DRAW RESULT
        # ----------------------------------------------------

        # Background rectangle
        cv2.rectangle(
            frame,
            (20, 20),
            (520, 115),
            (0, 0, 0),
            -1
        )

        # Shot
        cv2.putText(
            frame,
            f"Shot: {last_shot}",
            (35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        # Confidence
        cv2.putText(
            frame,
            f"Confidence: {last_confidence * 100:.1f}%",
            (35, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # Frame counter
        cv2.putText(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            (width - 300, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # ----------------------------------------------------
        # WRITE FRAME
        # ----------------------------------------------------

        writer.write(frame)

    # --------------------------------------------------------
    # RELEASE
    # --------------------------------------------------------

    cap.release()
    writer.release()

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    if len(predictions_history) > 0:

        counts = Counter(
            predictions_history
        )

        final_shot = counts.most_common(1)[0][0]

        stability = (
            counts[final_shot]
            /
            len(predictions_history)
        ) * 100

        avg_confidence = (
            np.mean(confidence_history)
            * 100
        )

    else:

        final_shot = "Unknown"

        stability = 0

        avg_confidence = 0

    print()
    print("=" * 60)
    print("VIDEO ANALYSIS COMPLETE")
    print("=" * 60)

    print(
        "Detected Shot :", final_shot
    )

    print(
        "Stability     :", f"{stability:.2f}%"
    )

    print(
        "Avg Confidence:",
        f"{avg_confidence:.2f}%"
    )

    print(
        "Frames        :", total_frames
    )

    print(
        "Predictions   :", processed_predictions
    )

    print(
        "Output Video  :", output_path
    )

    print("=" * 60)

    return {
        "shot": final_shot,
        "stability": stability,
        "confidence": avg_confidence,
        "frames": total_frames,
        "predictions": processed_predictions,
        "output_path": output_path
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    test_video = os.path.join(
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
        test_video,
        output_video,
        frame_skip=10
    )

    print()
    print("Final Result:")
    print(result)