"""Torso crop from COCO-17 pose keypoints (shoulders 5/6, hips 11/12)."""

import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
TORSO = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]


def torso_box(keypoints_xy, frame_shape, keypoint_conf=None, min_conf=0.5, shrink=0.20, min_size=20):
    """
    Box (x1, y1, x2, y2) around the centre of the torso, or None if it can't be seen.

    The shoulder/hip box is shrunk by `shrink` on every side so the crop contains shirt,
    not background or arms. Keypoints are rejected if YOLO marks them as missing (0, 0)
    or, when confidences are given, if any is below `min_conf`.
    """
    kp = np.asarray(keypoints_xy, dtype=np.float32)
    if kp.shape[0] <= R_HIP:
        return None
    pts = kp[TORSO]
    if np.any(pts <= 0):
        return None
    if keypoint_conf is not None and np.any(np.asarray(keypoint_conf)[TORSO] < min_conf):
        return None

    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min = min(pts[0, 1], pts[1, 1])   # shoulders
    y_max = max(pts[2, 1], pts[3, 1])   # hips
    w, h = x_max - x_min, y_max - y_min
    if w < min_size or h < min_size:
        return None

    img_h, img_w = frame_shape[:2]
    x1 = int(max(0, x_min + w * shrink))
    x2 = int(min(img_w, x_max - w * shrink))
    y1 = int(max(0, y_min + h * shrink))
    y2 = int(min(img_h, y_max - h * shrink))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop(frame, box):
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]
