import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from normalize_pose import normalize_pose


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "../dataset"
OUTPUT_FILE = "../models/pose_dataset.csv"

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".jfif",
    ".bmp"
)

# Minimum average keypoint confidence
MIN_CONFIDENCE = 0.10


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "Drive",
    "Leg_Glance",
    "Pull",
    "Sweep"
]


# ============================================================
# LOAD MOVENET
# ============================================================

print("=" * 70)
print("CRICKET SHOT DETECTION - DATASET GENERATION")
print("=" * 70)

print("\nLoading MoveNet...")

print("\nLoading MoveNet...")

try:

    import tensorflow_hub as hub

    movenet_model = hub.load(
        "https://tfhub.dev/google/movenet/singlepose/lightning/4"
    )

    # IMPORTANT:
    # Convert the loaded model into a callable signature
    movenet = movenet_model.signatures["serving_default"]

    print("MoveNet loaded successfully!")
    print("MoveNet signature loaded successfully!")

except Exception as e:

    print("\nERROR loading MoveNet:")
    print(e)

    print("\nTry:")
    print("pip install tensorflow-hub")

    raise


# ============================================================
# MOVE NET POSE DETECTION
# ============================================================

def detect_pose(image):

    # OpenCV BGR -> RGB
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # MoveNet input size
    input_image = cv2.resize(
        image_rgb,
        (192, 192)
    )

    # Convert to tensor
    input_image = tf.convert_to_tensor(
        input_image,
        dtype=tf.int32
    )

    # Add batch dimension
    input_image = tf.expand_dims(
        input_image,
        axis=0
    )

    # Run MoveNet
    outputs = movenet(input_image)

    # Get keypoints
    keypoints = outputs["output_0"].numpy()

    # Shape:
    # (1, 1, 17, 3)

    keypoints = keypoints[0, 0]

    return keypoints


# ============================================================
# GET IMAGE FILES
# ============================================================

def get_image_files(folder):

    if not os.path.exists(folder):
        return []

    files = []

    for filename in os.listdir(folder):

        if filename.lower().endswith(
            IMAGE_EXTENSIONS
        ):
            files.append(filename)

    files.sort()

    return files


# ============================================================
# MAIN DATASET GENERATION
# ============================================================

all_data = []

class_statistics = {}


for class_name in CLASS_NAMES:

    folder = os.path.join(
        DATASET_DIR,
        class_name
    )

    print("\n" + "=" * 70)
    print(f"PROCESSING CLASS: {class_name}")
    print("=" * 70)

    if not os.path.exists(folder):

        print(
            f"WARNING: Folder does not exist -> {folder}"
        )

        class_statistics[class_name] = {
            "images": 0,
            "processed": 0,
            "skipped": 0
        }

        continue

    files = get_image_files(folder)

    print(
        f"Images found: {len(files)}"
    )

    processed = 0
    skipped = 0

    for index, filename in enumerate(files):

        filepath = os.path.join(
            folder,
            filename
        )

        try:

            # ------------------------------------------------
            # Read image
            # ------------------------------------------------

            image = cv2.imread(filepath)

            if image is None:

                print(
                    f"[SKIP] Cannot read: {filename}"
                )

                skipped += 1
                continue

            # ------------------------------------------------
            # Detect pose
            # ------------------------------------------------

            keypoints = detect_pose(image)

            # ------------------------------------------------
            # Validate shape
            # ------------------------------------------------

            if keypoints.shape != (17, 3):

                print(
                    f"[SKIP] Invalid pose shape: "
                    f"{filename} -> {keypoints.shape}"
                )

                skipped += 1
                continue

            # ------------------------------------------------
            # Calculate confidence
            # ------------------------------------------------

            confidence = np.mean(
                keypoints[:, 2]
            )

            # ------------------------------------------------
            # Skip only extremely poor detections
            # ------------------------------------------------

            if confidence < MIN_CONFIDENCE:

                skipped += 1

                continue

            # ------------------------------------------------
            # Normalize pose
            # ------------------------------------------------

            pose = normalize_pose(
                keypoints
            )

            # ------------------------------------------------
            # Validate feature count
            # ------------------------------------------------

            if len(pose) != 34:

                print(
                    f"[SKIP] Invalid feature count: "
                    f"{filename} -> {len(pose)}"
                )

                skipped += 1
                continue

            # ------------------------------------------------
            # Create row
            # ------------------------------------------------

            row = [
                class_name
            ] + pose

            all_data.append(row)

            processed += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if processed % 50 == 0:

                print(
                    f"{class_name}: "
                    f"{processed}/{len(files)} processed"
                )

        except Exception as e:

            print(
                f"[ERROR] {filename}: {e}"
            )

            skipped += 1

    class_statistics[class_name] = {
        "images": len(files),
        "processed": processed,
        "skipped": skipped
    }

    print(
        f"\n{class_name} completed!"
    )

    print(
        f"Found    : {len(files)}"
    )

    print(
        f"Processed: {processed}"
    )

    print(
        f"Skipped  : {skipped}"
    )


# ============================================================
# CREATE DATAFRAME
# ============================================================

print("\n" + "=" * 70)
print("CREATING DATASET")
print("=" * 70)


if len(all_data) == 0:

    print(
        "\nERROR: No pose samples generated!"
    )

    print(
        "Check MoveNet / dataset / image paths."
    )

    raise SystemExit(1)


# Create column names

columns = ["label"]

for i in range(1, 18):

    columns.append(f"x{i}")
    columns.append(f"y{i}")


df = pd.DataFrame(
    all_data,
    columns=columns
)


# ============================================================
# SAVE DATASET
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("DATASET GENERATION COMPLETE")
print("=" * 70)

print(
    f"\nTotal samples: {len(df)}"
)

print("\nClass distribution:")

print(
    df["label"].value_counts()
)


print("\nProcessing statistics:")

for class_name, stats in class_statistics.items():

    print(
        f"{class_name:15} "
        f"Found={stats['images']:5} | "
        f"Processed={stats['processed']:5} | "
        f"Skipped={stats['skipped']:5}"
    )


print(
    f"\nSaved to: {OUTPUT_FILE}"
)

print("=" * 70)