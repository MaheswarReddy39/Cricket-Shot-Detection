import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from collections import deque, Counter


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "../models/cricket_shot_model.keras"
CLASSES_PATH = "../models/classes.npy"

CONFIDENCE_THRESHOLD = 0.60
POSE_THRESHOLD = 0.20
BUFFER_SIZE = 10


# ============================================================
# LOAD CLASSIFIER
# ============================================================

print("Loading classifier...")

classifier = tf.keras.models.load_model(
    MODEL_PATH
)

classes = np.load(
    CLASSES_PATH,
    allow_pickle=True
)

print("Classifier loaded successfully!")


# ============================================================
# LOAD MOVENET
# ============================================================

print("Loading MoveNet...")

movenet_model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/thunder/4"
)

movenet = movenet_model.signatures[
    "serving_default"
]

print("MoveNet loaded successfully!")


# ============================================================
# SKELETON CONNECTIONS
# ============================================================

connections = [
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
# OPEN CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Camera could not be opened.")
    exit()


prediction_buffer = deque(
    maxlen=BUFFER_SIZE
)


print()
print("=" * 60)
print("CRICKET SHOT DETECTION")
print("=" * 60)
print("Press Q to quit")
print("=" * 60)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break


    height, width, _ = frame.shape


    # --------------------------------------------------------
    # PREPARE IMAGE
    # --------------------------------------------------------

    image_rgb = cv2.cvtColor(
        frame,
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


    # --------------------------------------------------------
    # MOVENET
    # --------------------------------------------------------

    outputs = movenet(input_image)

    keypoints = outputs[
        "output_0"
    ].numpy()

    keypoints = keypoints[
        0, 0, :, :
    ]


    # --------------------------------------------------------
    # DRAW SKELETON
    # --------------------------------------------------------

    for point1, point2 in connections:

        y1, x1, c1 = keypoints[point1]
        y2, x2, c2 = keypoints[point2]


        if (
            c1 > POSE_THRESHOLD
            and c2 > POSE_THRESHOLD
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
                frame,
                p1,
                p2,
                (255, 0, 0),
                3
            )


    # --------------------------------------------------------
    # DRAW KEYPOINTS
    # --------------------------------------------------------

    for y, x, confidence in keypoints:

        if confidence > POSE_THRESHOLD:

            point = (
                int(x * width),
                int(y * height)
            )

            cv2.circle(
                frame,
                point,
                6,
                (0, 255, 0),
                -1
            )


    # --------------------------------------------------------
    # CHECK POSE
    # --------------------------------------------------------

    good_points = np.sum(
        keypoints[:, 2] >= POSE_THRESHOLD
    )


    if good_points >= 8:


        # ----------------------------------------------------
        # NORMALIZATION
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # 34 FEATURES
        # ----------------------------------------------------

        features = normalized.flatten()

        features = features.reshape(
            1, 34
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        prediction = classifier.predict(
            features,
            verbose=0
        )

        probabilities = prediction[0]

        predicted_index = np.argmax(
            probabilities
        )

        predicted_class = str(
            classes[predicted_index]
        )

        confidence = float(
            probabilities[predicted_index]
        )


        # ----------------------------------------------------
        # STABLE PREDICTION
        # ----------------------------------------------------

        if confidence >= CONFIDENCE_THRESHOLD:

            prediction_buffer.append(
                predicted_class
            )


        if len(prediction_buffer) > 0:

            counter = Counter(
                prediction_buffer
            )

            stable_class, count = (
                counter.most_common(1)[0]
            )

            stability = (
                count /
                len(prediction_buffer)
            )


            # ------------------------------------------------
            # RESULT BOX
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (15, 15),
                (500, 145),
                (0, 0, 0),
                -1
            )


            cv2.putText(
                frame,
                f"SHOT: {stable_class}",
                (30, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                3
            )


            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            cv2.putText(
                frame,
                f"Stability: {stability * 100:.0f}%",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


    else:

        cv2.putText(
            frame,
            "No clear pose detected",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    cv2.imshow(
        "Cricket Shot Detection - AI",
        frame
    )


    # --------------------------------------------------------
    # QUIT
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print("Program stopped.")