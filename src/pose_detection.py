import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub


# -----------------------------
# 1. Load MoveNet
# -----------------------------
print("Loading MoveNet...")

model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/thunder/4"
)

movenet = model.signatures["serving_default"]

print("MoveNet loaded successfully!")


# -----------------------------
# 2. Read image
# -----------------------------
image_path = "../test_images/batsman.png"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found!")
    exit()

print("Image loaded successfully!")


# -----------------------------
# 3. Prepare image
# -----------------------------
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

input_image = cv2.resize(image_rgb, (256, 256))

input_image = tf.cast(input_image, dtype=tf.int32)

input_image = tf.expand_dims(input_image, axis=0)


# -----------------------------
# 4. Run MoveNet
# -----------------------------
outputs = movenet(input_image)

keypoints = outputs["output_0"].numpy()

keypoints = keypoints[0, 0, :, :]

print("\n17 Keypoints detected:\n")


# -----------------------------
# 5. Print keypoints
# -----------------------------
'''for i, keypoint in enumerate(keypoints):

    y, x, confidence = keypoint

    print(
        f"Keypoint {i + 1}: "
        f"x={x:.3f}, "
        f"y={y:.3f}, "
        f"confidence={confidence:.3f}"
    )'''

# -----------------------------
# 6. Draw keypoints
# -----------------------------
height, width, _ = image.shape

for keypoint in keypoints:

    y, x, confidence = keypoint

    if confidence > 0.3:

        x_pixel = int(x * width)
        y_pixel = int(y * height)

        cv2.circle(
            image,
            (x_pixel, y_pixel),
            6,
            (0, 255, 0),
            -1
        )


# -----------------------------
# 7. Draw skeleton
# -----------------------------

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


for p1, p2 in connections:

    y1, x1, c1 = keypoints[p1]
    y2, x2, c2 = keypoints[p2]

    if c1 > 0.3 and c2 > 0.3:

        point1 = (
            int(x1 * width),
            int(y1 * height)
        )

        point2 = (
            int(x2 * width),
            int(y2 * height)
        )

        cv2.line(
            image,
            point1,
            point2,
            (255, 0, 0),
            3
        )


# -----------------------------
# 8. Display result
# -----------------------------

cv2.imshow(
    "MoveNet Pose Detection",
    image
)

cv2.waitKey(0)

cv2.destroyAllWindows() 