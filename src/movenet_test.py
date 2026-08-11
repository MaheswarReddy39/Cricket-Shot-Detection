import tensorflow as tf
import tensorflow_hub as hub

print("TensorFlow version:", tf.__version__)

model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/thunder/4"
)

print("MoveNet ThunderLite loaded successfully!")