"""Quality measurements on native-resolution crops and five-point alignment."""

from dataclasses import dataclass
from math import atan2, degrees

import cv2
import numpy as np

from .face_detector import crop_bounds


@dataclass(frozen=True)
class QualityRules:
    min_size: float = 48
    min_eye_distance: float = 16
    min_confidence: float = 0.55
    min_blur: float = 35
    min_brightness: float = 55
    max_brightness: float = 210
    min_contrast: float = 18
    max_dark_fraction: float = 0.35
    max_bright_fraction: float = 0.25
    max_illumination_gap: float = 65
    max_roll: float = 25
    max_asymmetry: float = 0.38


def valid_landmarks(face):
    if len(face.landmarks) != 5 or any(point is None for point in face.landmarks):
        return False
    points = np.array(face.landmarks, dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return False
    x1, y1, x2, y2 = face.bbox
    left, right, nose, mouth_l, mouth_r = points
    axis = right - left
    distance = np.linalg.norm(axis)
    if distance < 1 or axis[0] <= 0:
        return False
    vertical = np.array([-axis[1], axis[0]]) / distance
    eye_mid = (left + right) / 2
    mouth_mid = (mouth_l + mouth_r) / 2
    return bool(
        ((points >= (x1, y1)) & (points <= (x2, y2))).all()
        and (mouth_r-mouth_l) @ axis > 0
        and 0 < (nose-eye_mid) @ vertical < (mouth_mid-eye_mid) @ vertical
    )


def measure_face(image, face):
    x1, y1, x2, y2 = crop_bounds(face.bbox, image.shape[1], image.shape[0])
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mid = gray.shape[1] // 2
    first, second = gray[:, :mid], gray[:, mid:]
    roll = distance = asymmetry = None
    valid = valid_landmarks(face)
    if valid:
        l, r, nose, *_ = np.array(face.landmarks)
        axis = r - l
        distance = float(np.linalg.norm(axis))
        roll = degrees(atan2(axis[1], axis[0]))
        asymmetry = float(abs((nose - (l + r)/2) @ axis) / distance**2)
    width, height = face.bbox[2]-face.bbox[0], face.bbox[3]-face.bbox[1]
    metrics = {
        "face_width": width, "face_height": height, "face_area": width*height,
        "inter_eye_distance": distance, "roll_degrees": roll, "pose_proxy_score": asymmetry,
        "landmarks_valid": valid, "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness_score": float(gray.mean()), "contrast_score": float(gray.std()),
        "dark_fraction": float((gray <= 30).mean()), "bright_fraction": float((gray >= 225).mean()),
        "illumination_gap": float(abs(first.mean()-second.mean())) if first.size else None,
    }
    return metrics, crop


def classify(metrics, confidence, rules, ambiguous=False):
    m, r = metrics, rules
    reasons = []
    if (min(m["face_width"], m["face_height"]) < r.min_size
            or (m["inter_eye_distance"] is not None and m["inter_eye_distance"] < r.min_eye_distance)):
        reasons.append("FACE_TOO_SMALL")
    if confidence < r.min_confidence:
        reasons.append("LOW_CONFIDENCE")
    if m["blur_score"] < r.min_blur:
        reasons.append("BLURRY_FACE")
    if m["brightness_score"] < r.min_brightness or m["dark_fraction"] > r.max_dark_fraction:
        reasons.append("TOO_DARK")
    if m["brightness_score"] > r.max_brightness or m["bright_fraction"] > r.max_bright_fraction:
        reasons.append("OVEREXPOSED")
    if m["contrast_score"] < r.min_contrast:
        reasons.append("LOW_CONTRAST")
    if m["illumination_gap"] is not None and m["illumination_gap"] > r.max_illumination_gap:
        reasons.append("UNEVEN_LIGHT")
    if not m["landmarks_valid"]:
        reasons.append("INVALID_LANDMARKS")
    elif abs(m["roll_degrees"]) > r.max_roll or m["pose_proxy_score"] > r.max_asymmetry:
        reasons.append("EXTREME_POSE")
    if ambiguous:
        return "AMBIGUOUS", ["AMBIGUOUS_ASSOCIATION", *reasons]
    return ("REJECTED" if reasons else "QUALIFIED"), reasons


# Five points in a frontal 112x112 coordinate system (image-left to image-right).
REFERENCE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def align_face(image, face, size=112):
    if size < 1 or not valid_landmarks(face):
        return None
    src = np.asarray(face.landmarks)
    target = REFERENCE * (size / 112)
    centered = src - src.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered.T @ (target - target.mean(axis=0)))
    flip = np.diag([1.0, np.linalg.det(u @ vt)])
    linear = (u @ flip @ vt) * ((singular * np.diag(flip)).sum() / (centered**2).sum())
    offset = target.mean(axis=0) - src.mean(axis=0) @ linear
    matrix = np.column_stack((linear.T, offset))
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR)
