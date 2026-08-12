import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import gradio as gr
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import imageio_ffmpeg


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "models/cricket_shot_model.keras"
CLASSES_PATH = "models/classes.npy"


# ============================================================
# SETTINGS
# ============================================================

POSE_THRESHOLD = 0.20
PREDICTION_THRESHOLD = 0.60


# ============================================================
# LOAD TRAINED CLASSIFIER
# ============================================================

print("=" * 60)
print("Loading Cricket Shot Classifier...")
print("=" * 60)

classifier = tf.keras.models.load_model(
    MODEL_PATH
)

classes = np.load(
    CLASSES_PATH,
    allow_pickle=True
)

classes = [str(x) for x in classes]

print("Classifier loaded!")
print("Classes:", classes)


# ============================================================
# LOAD MOVENET
# ============================================================

print("\nLoading MoveNet...")

movenet_model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/thunder/4"
)

movenet = movenet_model.signatures[
    "serving_default"
]

print("MoveNet loaded!")


# ============================================================
# SKELETON CONNECTIONS
# ============================================================

# MoveNet 17 keypoints:
#
# 0  Nose
# 1  Left Eye
# 2  Right Eye
# 3  Left Ear
# 4  Right Ear
# 5  Left Shoulder
# 6  Right Shoulder
# 7  Left Elbow
# 8  Right Elbow
# 9  Left Wrist
# 10 Right Wrist
# 11 Left Hip
# 12 Right Hip
# 13 Left Knee
# 14 Right Knee
# 15 Left Ankle
# 16 Right Ankle

SKELETON_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),

    (0, 5),
    (0, 6),

    (5, 7),
    (7, 9),

    (6, 8),
    (8, 10),

    (5, 11),
    (6, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 12)
]


# ============================================================
# EXTRACT POSE
# ============================================================

def extract_pose(image):

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    input_image = cv2.resize(
        image_rgb,
        (256, 256)
    )

    input_image = tf.cast(
        input_image,
        dtype=tf.int32
    )

    input_image = tf.expand_dims(
        input_image,
        axis=0
    )

    outputs = movenet(
        input_image
    )

    keypoints = outputs[
        "output_0"
    ].numpy()

    keypoints = keypoints[
        0, 0, :, :
    ]

    return keypoints


# ============================================================
# DRAW POSE
# ============================================================

def draw_pose(
    image,
    keypoints
):

    output = image.copy()

    height, width = output.shape[:2]


    # --------------------------------------------------------
    # Draw skeleton lines
    # --------------------------------------------------------

    for point1, point2 in SKELETON_CONNECTIONS:

        y1, x1, confidence1 = keypoints[point1]
        y2, x2, confidence2 = keypoints[point2]

        if (
            confidence1 >= POSE_THRESHOLD
            and confidence2 >= POSE_THRESHOLD
        ):

            p1 = (
                int(x1 * width),
                int(y1 * height)
            )

            p2 = (
                int(x2 * width),
                int(y2 * height)
            )

            cv2.line(
                output,
                p1,
                p2,
                (255, 0, 0),
                3
            )


    # --------------------------------------------------------
    # Draw green keypoints
    # --------------------------------------------------------

    for y, x, confidence in keypoints:

        if confidence >= POSE_THRESHOLD:

            point = (
                int(x * width),
                int(y * height)
            )

            cv2.circle(
                output,
                point,
                7,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                output,
                point,
                9,
                (255, 255, 255),
                2
            )


    return output


# ============================================================
# NORMALIZE POSE
# ============================================================

def normalize_pose(keypoints):

    points = keypoints[:, :2]

    center = np.mean(
        points,
        axis=0
    )

    normalized = points - center

    scale = np.max(
        np.linalg.norm(
            normalized,
            axis=1
        )
    )

    if scale != 0:

        normalized = normalized / scale

    return normalized


# ============================================================
# CLASSIFY POSE
# ============================================================

def classify_pose(keypoints):

    normalized = normalize_pose(
        keypoints
    )

    features = normalized.flatten()

    features = features.reshape(
        1,
        34
    )

    prediction = classifier.predict(
        features,
        verbose=0
    )

    probabilities = prediction[0]

    predicted_index = np.argmax(
        probabilities
    )

    predicted_class = classes[
        predicted_index
    ]

    confidence = float(
        probabilities[predicted_index]
    )

    return (
        predicted_class,
        confidence,
        probabilities
    )


# ============================================================
# DRAW RESULT
# ============================================================

def draw_result(
    image,
    predicted_class,
    confidence,
    good_points
):

    output = image.copy()

    height, width = output.shape[:2]


    # --------------------------------------------------------
    # Result background
    # --------------------------------------------------------

    box_height = 145

    cv2.rectangle(
        output,
        (15, 15),
        (500, box_height),
        (0, 0, 0),
        -1
    )


    # --------------------------------------------------------
    # Shot
    # --------------------------------------------------------

    cv2.putText(
        output,
        f"SHOT: {predicted_class}",
        (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 0),
        3
    )


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    cv2.putText(
        output,
        f"Confidence: {confidence * 100:.1f}%",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # Keypoints
    # --------------------------------------------------------

    cv2.putText(
        output,
        f"Pose Points: {good_points}/17",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    return output


# ============================================================
# IMAGE PREDICTION
# ============================================================

def predict_image(image):

    if image is None:

        return (
            None,
            "Please upload an image."
        )


    # Gradio gives RGB
    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )


    # --------------------------------------------------------
    # MoveNet
    # --------------------------------------------------------

    keypoints = extract_pose(
        image_bgr
    )


    # --------------------------------------------------------
    # Check pose
    # --------------------------------------------------------

    good_points = int(
        np.sum(
            keypoints[:, 2] >= POSE_THRESHOLD
        )
    )


    if good_points < 8:

        output_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        return (
            output_rgb,
            "❌ No clear batsman pose detected."
        )


    # --------------------------------------------------------
    # Draw pose
    # --------------------------------------------------------

    pose_image = draw_pose(
        image_bgr,
        keypoints
    )


    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    predicted_class, confidence, probabilities = (
        classify_pose(keypoints)
    )


    # --------------------------------------------------------
    # Draw result
    # --------------------------------------------------------

    final_image = draw_result(
        pose_image,
        predicted_class,
        confidence,
        good_points
    )


    # --------------------------------------------------------
    # Convert back to RGB
    # --------------------------------------------------------

    final_image = cv2.cvtColor(
        final_image,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # Build result text
    # --------------------------------------------------------

    result = (
        "🏏 CRICKET SHOT PREDICTION\n"
        "────────────────────────────\n\n"
        f"Predicted Shot : {predicted_class}\n"
        f"Confidence     : {confidence * 100:.2f}%\n"
        f"Pose Keypoints : {good_points}/17\n\n"
        "Class Probabilities:\n"
    )


    for class_name, probability in zip(
        classes,
        probabilities
    ):

        result += (
            f"• {class_name}: "
            f"{probability * 100:.2f}%\n"
        )


    return (
        final_image,
        result
    )



# ============================================================
# FFMPEG
# ============================================================

def find_ffmpeg():
    """
    Find a REAL FFmpeg executable.
    """
    try:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        pass

    project_root = Path(__file__).resolve().parent

    candidates = [
        project_root / "venv" / "ffmpeg-9.0" / "bin" / "ffmpeg.exe",
        project_root / "venv" / "ffmpeg-9.0" / "ffmpeg.exe",
        project_root / "ffmpeg-9.0" / "bin" / "ffmpeg.exe",
        project_root / "ffmpeg-9.0" / "ffmpeg.exe",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return shutil.which("ffmpeg")


def convert_to_browser_mp4(input_path, output_path):
    """
    Convert OpenCV's temporary video to browser-friendly H.264 MP4.
    """

    ffmpeg = find_ffmpeg()

    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg was not found.\n\n"
            "Run:\n"
            "pip install imageio-ffmpeg\n\n"
            "Then restart the app."
        )

    command = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-r", "30",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags", "+faststart",
        "-an",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg conversion failed:\n\n" +
            result.stderr[-4000:]
        )

    if not Path(output_path).exists() or Path(output_path).stat().st_size == 0:
        raise RuntimeError("FFmpeg did not create a valid output video.")

    return str(output_path)


def predict_video(video_path):

    if video_path is None:
        return None, "Please upload a video."

    if isinstance(video_path, dict):
        video_path = video_path.get("path") or video_path.get("name")

    video_path = str(video_path)

    if not os.path.exists(video_path):
        return None, "❌ Uploaded video file was not found."

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None, "❌ Could not open the uploaded video."

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if frame_width <= 0 or frame_height <= 0:
        cap.release()
        return None, "❌ Could not read video dimensions."

    temp_dir = Path(tempfile.mkdtemp(prefix="cricket_shot_"))
    temp_video = temp_dir / "processed_temp.mp4"

    project_root = Path(__file__).resolve().parent
    final_video = project_root / "processed_cricket_video.mp4"

    try:
        if final_video.exists():
            final_video.unlink()
    except Exception:
        pass

    writer = cv2.VideoWriter(
        str(temp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (frame_width, frame_height),
    )

    if not writer.isOpened():
        cap.release()
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, "❌ Could not create temporary output video."

    predictions = []
    frame_number = 0

    # Latest valid pose is reused between analyzed frames.
    last_keypoints = None
    last_prediction = None
    last_confidence = 0.0
    last_good_points = 0

    FRAME_SKIP = 3

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # Analyze first frame and every 3rd frame afterwards.
            process_this_frame = (
                frame_number == 1 or frame_number % FRAME_SKIP == 0
            )

            if process_this_frame:

                try:
                    keypoints = extract_pose(frame)

                    good_points = int(
                        np.sum(
                            keypoints[:, 2] >= POSE_THRESHOLD
                        )
                    )

                    if good_points >= 8:

                        last_keypoints = keypoints
                        last_good_points = good_points

                        (
                            predicted_class,
                            confidence,
                            probabilities,
                        ) = classify_pose(keypoints)

                        last_prediction = predicted_class
                        last_confidence = confidence

                        if confidence >= PREDICTION_THRESHOLD:
                            predictions.append(predicted_class)

                except Exception as e:
                    print(
                        f"[VIDEO FRAME ERROR] "
                        f"Frame {frame_number}: {e}"
                    )

            # Draw green points and skeleton on every output frame.
            if last_keypoints is not None:

                frame = draw_pose(
                    frame,
                    last_keypoints
                )

                if last_prediction is not None:
                    frame = draw_result(
                        frame,
                        last_prediction,
                        last_confidence,
                        last_good_points
                    )

            writer.write(frame)

    finally:
        cap.release()
        writer.release()

    if frame_number == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, "❌ No frames were read from the uploaded video."

    try:
        convert_to_browser_mp4(
            temp_video,
            final_video
        )
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, f"❌ Video conversion failed:\n{e}"

    shutil.rmtree(temp_dir, ignore_errors=True)

    # Verify that the final MP4 is readable.
    check_cap = cv2.VideoCapture(str(final_video))
    check_fps = check_cap.get(cv2.CAP_PROP_FPS)
    check_frames = int(check_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    check_width = int(check_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    check_height = int(check_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    check_cap.release()

    print("\nVIDEO OUTPUT CHECK")
    print("File      :", final_video)
    print("FPS       :", check_fps)
    print("Frames    :", check_frames)
    print("Size      :", check_width, "x", check_height)
    print("File size :", final_video.stat().st_size, "bytes")

    if (
        not final_video.exists()
        or final_video.stat().st_size == 0
        or check_frames <= 0
    ):
        return None, "❌ Final MP4 could not be verified."

    if len(predictions) == 0:

        result = (
            "⚠️ VIDEO RESULT\n"
            "────────────────────────────\n\n"
            "No high-confidence shot detected.\n\n"
            f"Frames        : {frame_number}\n"
            f"Predictions   : {len(predictions)}"
        )

    else:

        counter = Counter(predictions)

        final_shot, count = counter.most_common(1)[0]

        stability = count / len(predictions)

        result = (
            "🏏 VIDEO RESULT\n"
            "────────────────────────────\n\n"
            f"Detected Shot : {final_shot}\n"
            f"Stability     : {stability * 100:.2f}%\n"
            f"Frames        : {frame_number}\n"
            f"Predictions   : {len(predictions)}"
        )

    return str(final_video), result


# ============================================================
# CAMERA IMAGE PREDICTION
# ============================================================


def predict_camera(image):

    return predict_image(
        image
    )


# ============================================================
# CUSTOM CSS
# ============================================================

CUSTOM_CSS = """
body {
    background: #0f172a;
}

.gradio-container {
    max-width: 1200px !important;
}

#title {
    text-align: center;
    margin-bottom: 10px;
}

#subtitle {
    text-align: center;
    opacity: 0.8;
}

.result-box {
    border-radius: 15px;
}
"""


# ============================================================
# GRADIO APPLICATION
# ============================================================

with gr.Blocks(
    title="Cricket Shot Detector",
    css=CUSTOM_CSS
) as app:


    # ========================================================
    # HEADER
    # ========================================================

    gr.Markdown(
        """
        <div id="title">

        # 🏏 Cricket Shot Detector

        </div>

        <div id="subtitle">

        ### AI-powered cricket shot analysis using MoveNet + Deep Learning

        </div>
        """
    )


    gr.Markdown(
        """
        **Supported Shots**

        🏏 Drive &nbsp;&nbsp;&nbsp;
        🏏 Pull &nbsp;&nbsp;&nbsp;
        🏏 Sweep &nbsp;&nbsp;&nbsp;
        🏏 Leg Glance
        """
    )


    # ========================================================
    # IMAGE TAB
    # ========================================================

    with gr.Tab(
        "📸 Image Analysis"
    ):


        with gr.Row():


            with gr.Column():

                image_input = gr.Image(
                    type="numpy",
                    label="Upload Batsman Image"
                )


                image_button = gr.Button(
                    "🔍 Analyze Shot",
                    variant="primary"
                )


            with gr.Column():

                image_output = gr.Image(
                    label="Pose Analysis",
                    type="numpy"
                )


                image_result = gr.Textbox(
                    label="Prediction Result",
                    lines=10
                )


        image_button.click(
            predict_image,
            inputs=image_input,
            outputs=[
                image_output,
                image_result
            ]
        )


    # ========================================================
    # VIDEO TAB
    # ========================================================

    with gr.Tab(
        "🎥 Video Analysis"
    ):


        with gr.Row():


            with gr.Column():

                video_input = gr.Video(
                    label="Upload Cricket Video",
                    sources=["upload"]
                )   


                video_button = gr.Button(
                    "🎯 Analyze Video",
                    variant="primary"
                )


            with gr.Column():

                video_output = gr.Video(
                    label="Processed Video"
                )


                video_result = gr.Textbox(
                    label="Video Result",
                    lines=8
                )


        video_button.click(
            predict_video,
            inputs=video_input,
            outputs=[
                video_output,
                video_result
            ]
        )


    # ========================================================
    # CAMERA TAB
    # ========================================================

    with gr.Tab(
        "📷 Camera"
    ):


        with gr.Row():


            with gr.Column():

                camera_input = gr.Image(
                    sources=["webcam"],
                    type="numpy",
                    label="Capture Batsman Pose"
                )


                camera_button = gr.Button(
                    "📸 Analyze Camera Image",
                    variant="primary"
                )


            with gr.Column():

                camera_output = gr.Image(
                    label="Pose Analysis",
                    type="numpy"
                )


                camera_result = gr.Textbox(
                    label="Camera Prediction",
                    lines=8
                )


        camera_button.click(
            predict_camera,
            inputs=camera_input,
            outputs=[
                camera_output,
                camera_result
            ]
        )


    # ========================================================
    # AI PIPELINE
    # ========================================================

    gr.Markdown(
        """
        ---

        ## 🤖 AI Pipeline

        **Image / Video / Camera**

        ↓

        **MoveNet ThunderLite**

        ↓

        **17 Body Keypoints**

        ↓

        **Pose Normalization**

        ↓

        **34 Pose Features**

        ↓

        **Deep Learning Classifier**

        ↓

        **Drive / Pull / Sweep / Leg Glance**
        """
    )


    # ========================================================
    # PROJECT FEATURES
    # ========================================================

    with gr.Accordion(
        "📋 Project Information",
        open=False
    ):

        gr.Markdown(
            """
            ### Features

            - 🟢 17 body keypoint detection
            - 🔵 Human pose skeleton visualization
            - 🏏 Cricket shot classification
            - 📸 Image analysis
            - 🎥 Video analysis
            - 📷 Camera analysis
            - 📊 Confidence score
            - 🎯 Prediction stability
            - 🤖 MoveNet pose estimation
            - 🧠 Deep learning classification

            ### Supported Shots

            1. Drive
            2. Pull
            3. Sweep
            4. Leg Glance
            """
        )


# ============================================================
# START APP
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("CRICKET SHOT DETECTOR WEB APP")
    print("=" * 60)

    ffmpeg_path = find_ffmpeg()

    if ffmpeg_path:
        print("FFmpeg:", ffmpeg_path)
    else:
        print("WARNING: FFmpeg not found.")
        print("Run: pip install imageio-ffmpeg")

    app.launch()
