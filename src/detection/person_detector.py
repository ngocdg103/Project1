"""YOLO person inference and validated boxes in original image coordinates."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np


@dataclass(frozen=True)
class DetectionResult:
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float

    @property
    def xyxy(self):
        return self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2


def clip_bbox(coords, width, height):
    x1, y1, x2, y2 = coords
    if not all(isfinite(value) for value in coords):
        return None
    x1, x2 = (max(0.0, min(float(width), x)) for x in (x1, x2))
    y1, y2 = (max(0.0, min(float(height), y)) for y in (y1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_person(image, detection):
    coords = clip_bbox(detection.xyxy, image.shape[1], image.shape[0])
    if coords is None:
        return None
    x1, y1, x2, y2 = coords
    return image[floor(y1):ceil(y2), floor(x1):ceil(x2)]


class PersonDetector:
    def __init__(self, weights="yolo11n.pt", conf=0.25, **options):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.options = {"conf": conf, **options}
        if self.model.names.get(0) != "person":
            raise ValueError("The weights must use class 0 for person")

    def predict(self, image: np.ndarray):
        # Ultralytics letterboxes BGR uint8 input and scales boxes to the source.
        return self._predict(image)[0]

    def _predict(self, source):
        return self.model.predict(source=source, classes=[0], verbose=False, **self.options)

    def detect(self, image: np.ndarray) -> list[DetectionResult]:
        return self._detections(self.predict(image), image.shape[:2])

    def detect_batch(self, images: list[np.ndarray]) -> list[list[DetectionResult]]:
        return [
            self._detections(result, image.shape[:2])
            for image, result in zip(images, self._predict(images), strict=True)
        ]

    @staticmethod
    def _detections(result, shape):
        height, width = shape
        detections = []
        for box in result.boxes if result.boxes is not None else ():
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            if class_id != 0 or not isfinite(confidence) or not 0 <= confidence <= 1:
                continue
            coords = clip_bbox(box.xyxy[0].cpu().tolist(), width, height)
            if coords is not None:
                detections.append(DetectionResult(len(detections) + 1, 0, "person", confidence, *coords))
        return detections
