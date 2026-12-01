"""Validate the existing Task 02 full-run export before reusing person boxes."""

from collections import defaultdict
from dataclasses import asdict
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path

import cv2

from src.detection.person_detector import DetectionResult, clip_bbox


TASK02_WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


class PersonCache:
    def __init__(self, directory, key, images, weights, confidence, imgsz):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        selection = summary["selection"]
        metadata = asdict(key)
        self.check_metadata(summary, metadata)
        if (selection["start"], selection["stride"], selection["limit"]) != (0, 1, None):
            raise ValueError("Person cache must cover the full sequence")
        with Path(weights).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if (digest != TASK02_WEIGHTS_SHA256
                or Path(selection["weights"]).name != Path(weights).name
                or selection["confidence_threshold"] != confidence
                or selection.get("imgsz", 640) != imgsz
                or selection.get("iou", .70) != .70):
            raise ValueError("Person cache model or inference configuration does not match Task 02")
        cap = cv2.VideoCapture(str(directory / "annotated.mp4"))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(images):
                raise ValueError("Person cache video frame count does not match source")
            self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        finally:
            cap.release()
        if min(self.size) <= 0:
            raise ValueError("Person cache video dimensions are invalid")
        expected = {}
        with (directory / "frames.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                self.check_metadata(row, metadata)
                fid = row["frame_id"]
                if (fid not in images or fid in expected or row["status"] != "ok"
                        or Path(row["image_path"]).resolve() != images[fid].resolve()):
                    raise ValueError(f"Invalid person-cache frame: {key.sequence_id}/{fid}")
                expected[fid] = int(row["detections"])
        if list(expected) != list(images):
            raise ValueError("Person cache frame IDs/order mismatch")
        self.detections = defaultdict(list)
        ids = defaultdict(set)
        with (directory / "predictions.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                self.check_metadata(row, metadata)
                fid, did = row["frame_id"], int(row["detection_id"])
                coords = tuple(float(row[f"bbox_{axis}"]) for axis in ("x1", "y1", "x2", "y2"))
                score = float(row["confidence"])
                if (fid not in images or did < 1 or did in ids[fid] or row["class_id"] != "0"
                        or row["class_name"] != "person" or not isfinite(score) or not 0 <= score <= 1
                        or clip_bbox(coords, *self.size) != coords):
                    raise ValueError(f"Invalid person-cache prediction: {key.sequence_id}/{fid}/{did}")
                ids[fid].add(did)
                self.detections[fid].append(DetectionResult(did, 0, "person", score, *coords))
        if (any(len(self.detections[fid]) != count for fid, count in expected.items())
                or summary["frames_processed"] != len(images)
                or summary["detections"] != sum(expected.values())):
            raise ValueError("Person cache counts mismatch")

    @staticmethod
    def check_metadata(row, metadata):
        if any(row.get(field) != value for field, value in metadata.items()):
            raise ValueError("Person cache stream metadata mismatch")

    def for_frame(self, frame):
        if frame.image.shape[1::-1] != self.size:
            raise ValueError(f"Person cache image dimensions mismatch for {frame.frame_id}")
        return self.detections[frame.frame_id]
