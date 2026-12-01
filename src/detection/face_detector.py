"""SCRFD-500M with five landmarks, returned in input-image coordinates."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor, isfinite

import cv2
import numpy as np

from .person_detector import clip_bbox


LANDMARKS = ("image_left_eye", "image_right_eye", "nose", "image_left_mouth", "image_right_mouth")


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple
    confidence: float
    landmarks: tuple


@dataclass(frozen=True)
class ImageTransform:
    scale_x: float = 1
    scale_y: float = 1
    pad_x: float = 0
    pad_y: float = 0
    offset_x: float = 0
    offset_y: float = 0

    def points(self, values):
        points = (np.asarray(values) - (self.pad_x, self.pad_y)) / (self.scale_x, self.scale_y)
        return points + (self.offset_x, self.offset_y)

    def detection(self, box, score, landmarks, width, height):
        bounds = self.points(np.reshape(box, (2, 2))).ravel()
        clipped = clip_bbox(bounds, width, height)
        if clipped is None or not isfinite(score) or not 0 <= score <= 1:
            return None
        points = self.points(landmarks)
        # Preserve absent or invalid landmarks explicitly for quality and evaluation.
        points = tuple((float(x), float(y)) if 0 <= x < width and 0 <= y < height else None
                       for x, y in points)
        return FaceDetection(clipped, float(score), points)


def crop_bounds(box, width, height, padding=0):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
    clipped = clip_bbox((x1 - dx, y1 - dy, x2 + dx, y2 + dy), width, height)
    if clipped is None:
        return None
    a, b, c, d = clipped
    return floor(a), floor(b), ceil(c), ceil(d)


def letterbox(image, size):
    height, width = image.shape[:2]
    scale = size / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    pw, ph = (-w) % 32, (-h) % 32
    left, top = pw // 2, ph // 2
    resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT)
    return padded, ImageTransform(w / width, h / height, left, top)


@lru_cache(maxsize=96)
def anchor_centers(width, height, stride):
    grid = np.mgrid[:height // stride, :width // stride][::-1].reshape(2, -1).T
    return np.repeat(grid.astype(np.float32) * stride, 2, axis=0)


class FaceDetector:
    def __init__(self, weights, confidence=0.40, nms=0.40, threads=1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3  # Static output hints in the released dynamic graph.
        self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        if len(self.session.get_outputs()) != 9:
            raise ValueError("Expected SCRFD-500M with bbox and five-landmark heads")
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.confidence = confidence
        self.nms = nms

    def detect(self, image, size):
        if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            return []
        processed, transform = letterbox(image, size)
        h, w = processed.shape[:2]
        blob = cv2.dnn.blobFromImage(processed, 1 / 128, (w, h), (127.5,) * 3, swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        faces = []
        for i, stride in enumerate((8, 16, 32)):
            scores = out[i].reshape(-1)
            hits = np.flatnonzero(scores >= self.confidence)
            centers = anchor_centers(w, h, stride)[hits]
            bounds = out[i + 3][hits] * stride
            boxes = np.column_stack((centers - bounds[:, :2], centers + bounds[:, 2:]))
            landmarks = centers[:, None, :] + out[i + 6][hits].reshape(-1, 5, 2) * stride
            for box, score, points in zip(boxes, scores[hits], landmarks, strict=True):
                face = transform.detection(box, score, points, image.shape[1], image.shape[0])
                if face:
                    faces.append(face)
        boxes = [[x, y, x2-x, y2-y] for x, y, x2, y2 in (face.bbox for face in faces)]
        keep = cv2.dnn.NMSBoxes(boxes, [face.confidence for face in faces], self.confidence, self.nms)
        return [faces[i] for i in np.asarray(keep, dtype=int).ravel()]
