import numpy as np


def normalize_pose(keypoints):
    """
    Normalize MoveNet 17 keypoints.

    Input:
        keypoints -> shape (17, 3)
                     x, y, confidence

    Output:
        34 values:
        x1, y1, x2, y2, ... x17, y17
    """

    keypoints = np.asarray(keypoints, dtype=np.float32)

    if keypoints.shape != (17, 3):
        raise ValueError(
            f"Expected keypoints shape (17, 3), got {keypoints.shape}"
        )

    # Copy so original data is not modified
    points = keypoints.copy()

    # -------------------------------------------------
    # 1. Get hip center
    # -------------------------------------------------

    left_hip = points[11, :2]
    right_hip = points[12, :2]

    hip_center = (left_hip + right_hip) / 2.0

    # -------------------------------------------------
    # 2. Move body so hip center becomes origin
    # -------------------------------------------------

    points[:, :2] = points[:, :2] - hip_center

    # -------------------------------------------------
    # 3. Calculate body scale
    # -------------------------------------------------

    left_shoulder = points[5, :2]
    right_shoulder = points[6, :2]

    shoulder_distance = np.linalg.norm(
        left_shoulder - right_shoulder
    )

    # Fallback if shoulder distance is too small
    if shoulder_distance < 1e-6:

        left_hip = points[11, :2]
        right_hip = points[12, :2]

        hip_distance = np.linalg.norm(
            left_hip - right_hip
        )

        if hip_distance > 1e-6:
            shoulder_distance = hip_distance
        else:
            shoulder_distance = 1.0

    # -------------------------------------------------
    # 4. Scale body
    # -------------------------------------------------

    points[:, :2] = points[:, :2] / shoulder_distance

    # -------------------------------------------------
    # 5. Flatten x/y only
    # -------------------------------------------------

    normalized = points[:, :2].flatten()

    return normalized.tolist()