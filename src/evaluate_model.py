import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

CSV_PATH = "../models/pose_dataset.csv"
MODEL_PATH = "../models/cricket_shot_model.keras"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("CRICKET SHOT MODEL EVALUATION")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(CSV_PATH)

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# FIND LABEL COLUMN
# ============================================================

possible_labels = [
    "label",
    "class",
    "shot",
    "target"
]

label_column = None

for column in possible_labels:

    if column in df.columns:

        label_column = column
        break


# If label column is not found,
# use the last non-numeric column.

if label_column is None:

    for column in df.columns:

        if df[column].dtype == "object":

            label_column = column
            break


if label_column is None:

    print("\nERROR: Could not find label column.")

    print("Available columns:")
    print(df.columns.tolist())

    exit()


print("\nLabel column:", label_column)


# ============================================================
# PREPARE FEATURES
# ============================================================

y = df[label_column].astype(str)

X = df.drop(
    columns=[label_column]
)


# Keep only numeric columns

X = X.select_dtypes(
    include=[np.number]
)


# Remove accidental index columns

bad_columns = []

for column in X.columns:

    column_name = str(column).lower()

    if (
        column_name.startswith("unnamed")
        or column_name == "index"
    ):

        bad_columns.append(column)


if bad_columns:

    X = X.drop(
        columns=bad_columns
    )


print("\nFeature shape:", X.shape)


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if X.shape[1] != 34:

    print(
        "\nWARNING:"
        f" Expected 34 features, "
        f"but found {X.shape[1]}."
    )

    print(
        "Please send me the output if this happens."
    )

    exit()


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# ============================================================
# ENCODE LABELS
# ============================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y
)

class_names = encoder.classes_

print("\nClasses found:")

for index, name in enumerate(class_names):

    print(
        f"{index}: {name}"
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning predictions...")

probabilities = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)

print(
    f"Evaluation Accuracy: {accuracy * 100:.2f}%"
)

print("=" * 60)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\nConfusion Matrix:")

print(cm)


# ============================================================
# DRAW CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Cricket Shot Detection - Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(class_names)
)

plt.xticks(
    tick_marks,
    class_names,
    rotation=45
)

plt.yticks(
    tick_marks,
    class_names
)


# Add numbers inside cells

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)

plt.tight_layout()


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

output_path = (
    "../models/confusion_matrix.png"
)

plt.savefig(
    output_path,
    dpi=300
)

print(
    f"\nConfusion matrix saved to:"
    f" {output_path}"
)

plt.show()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    "Classes  :",
    ", ".join(class_names)
)

print(
    "Model    : cricket_shot_model.keras"
)

print("=" * 60)