import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
# PATHS
IMAGE_PATH = "../test_images/batsman.png"
MODEL_PATH = "../models/cricket_shot_model.keras"
CLASSES_PATH = "../models/classes.npy"
# LOAD TRAINED CLASSIFIER
print("Loading trained model...")
classifier = tf.keras.models.load_model(
    MODEL_PATH
)
classes = np.load(
    CLASSES_PATH,
    allow_pickle=True
)
print("Classifier loaded successfully!")
# LOAD MOVENET
print("Loading MoveNet...")
movenet_model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/thunder/4"
)
movenet = movenet_model.signatures[
    "serving_default"
]
print("MoveNet loaded successfully!")
# LOAD IMAGE
image = cv2.imread(
    IMAGE_PATH
)
if image is None:
    print("ERROR: Image not found!")
    exit()
print("Image loaded successfully!")
# PREPARE IMAGE FOR MOVENET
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
# EXTRACT 17 KEYPOINTS
outputs = movenet(
    input_image
)
keypoints = outputs[
    "output_0"
].numpy()
keypoints = keypoints[
    0, 0, :, :
]
# NORMALIZE KEYPOINTS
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
# CONVERT TO 34 FEATURES
features = normalized.flatten()
features = features.reshape(
    1, 34
)
# PREDICT SHOT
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
confidence = probabilities[
    predicted_index
]
# DISPLAY RESULT
print()
print("=" * 50)
print("CRICKET SHOT PREDICTION")
print("=" * 50)
print(
    f"Predicted Shot : {predicted_class}"
)
print(
    f"Confidence     : {confidence * 100:.2f}%"
)
print("=" * 50)
# SHOW ALL CLASS PROBABILITIES
print("\nAll Predictions:")
for class_name, probability in zip(
    classes,
    probabilities
):
    print(
        f"{class_name:12} : "
        f"{probability * 100:.2f}%"
    )
# DISPLAY IMAGE
text = (
    f"{predicted_class} "
    f"({confidence * 100:.1f}%)"
)
cv2.putText(
    image,
    text,
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (0, 255, 0),
    3
)
cv2.imshow(
    "Cricket Shot Prediction",
    image
)
cv2.waitKey(0)
cv2.destroyAllWindows()