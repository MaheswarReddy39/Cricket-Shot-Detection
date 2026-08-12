import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
# Load Dataset
DATASET_FILE = "../models/pose_dataset.csv"
data = pd.read_csv(DATASET_FILE)
print("Dataset loaded!")
print("Shape:", data.shape)
# Separate Features and Labels
X = data.drop("label", axis=1)
y = data["label"]
# Convert labels to numbers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print("\nClasses:")
print(label_encoder.classes_)
# Convert labels to one-hot
y_categorical = tf.keras.utils.to_categorical(
    y_encoded,
    num_classes=4
)
# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
# Create Deep Learning Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(34,)
    ),
    tf.keras.layers.Dense(
        128
    ),
    tf.keras.layers.ReLU(
        max_value=6
    ),
    tf.keras.layers.Dropout(
        0.3
    ),
    tf.keras.layers.Dense(
        64
    ),
    tf.keras.layers.ReLU(
        max_value=6
    ),
    tf.keras.layers.Dropout(
        0.2
    ),
    tf.keras.layers.Dense(
        4,
        activation="softmax"
    )
])
# Compile Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
# Display Model
model.summary()
# Train Model
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    verbose=1
)
# Evaluate Model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)
print("\nTest Accuracy:", test_accuracy)
# Save Model
model.save(
    "../models/cricket_shot_model.keras"
)
# Save Class Names
np.save(
    "../models/classes.npy",
    label_encoder.classes_
)
print("\nModel saved successfully!")