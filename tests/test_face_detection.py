from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from src.detection.face_detector import FaceDetection, ImageTransform, crop_bounds, letterbox
from src.detection.face_quality import QualityRules, REFERENCE, align_face, classify, measure_face, valid_landmarks
from src.detection.person_detector import DetectionResult
from src.pipeline.face_detection import faces_in_people, run_sequence
from src.pipeline.face_evaluation import evaluate, eye_nme, match_eyes
from src.preprocessing.frame_sources import FrameData, StreamKey
from src.preprocessing.person_cache import PersonCache


FACE = FaceDetection((10, 10, 90, 100), .8,
                     ((25, 35), (65, 35), (45, 55), (30, 75), (60, 75)))
SETTINGS = dict(crop_padding=.10, crop_size=320, frame_size=480, ambiguous_iou=.50, aligned_size=112)
KEY = StreamKey("ChokePoint", "P1E_S1", "P1E_S1_C1", "C1")


class FaceDetectionTests(unittest.TestCase):
    def test_bbox_and_landmark_validation(self):
        transform = ImageTransform()
        self.assertIsNone(transform.detection([6, 8, 2, 3], .9, FACE.landmarks, 200, 100))
        self.assertIsNone(transform.detection([1, 1, 10, 10], float("nan"), FACE.landmarks, 200, 100))
        row = transform.detection([-4, -1, 250, 140], .8, [(0, -4)]*5, 200, 100)
        self.assertEqual(row.bbox, (0, 0, 200, 100))
        self.assertEqual(row.landmarks, (None,)*5)
        self.assertFalse(valid_landmarks(row))
        self.assertTrue(valid_landmarks(FACE))
        self.assertFalse(valid_landmarks(FaceDetection(FACE.bbox, .8, FACE.landmarks[::-1])))

    def test_inverse_offset_resize_letterbox(self):
        frame = np.zeros((43, 89, 3), dtype=np.uint8)
        resized, transform = letterbox(frame, 128)
        self.assertEqual(resized.shape[:2], (64, 128))
        self.assertGreater(transform.pad_y, 0)
        mapping = ImageTransform(transform.scale_x, transform.scale_y, transform.pad_x, transform.pad_y, 25, 31)
        source = np.array([(2, 3), (40, 17)])
        network = source * (mapping.scale_x, mapping.scale_y) + (mapping.pad_x, mapping.pad_y)
        np.testing.assert_allclose(mapping.points(network), source + (25, 31))
        box = mapping.detection(network.ravel(), .8, [network[0]]*5, 110, 90)
        np.testing.assert_allclose(box.bbox, (27, 34, 65, 48))
        self.assertEqual(crop_bounds((0, 1, 15, 19), 20, 20, .5), (0, 0, 20, 20))
        self.assertIsNone(crop_bounds((2, 2, 1, 1), 20, 20))

    def test_quality_and_alignment(self):
        sharp = np.full((125, 125, 3), 50, dtype=np.uint8)
        sharp[::2] = 170
        metrics, crop = measure_face(sharp, FACE)
        self.assertEqual((metrics["face_width"], metrics["face_height"], metrics["inter_eye_distance"]), (80, 90, 40))
        self.assertEqual(crop.shape[:2], (90, 80))
        self.assertEqual(classify(metrics, .8, QualityRules())[0], "QUALIFIED")
        self.assertEqual(classify(metrics, .8, QualityRules(), True)[0], "AMBIGUOUS")
        dark = np.zeros_like(sharp)
        m, _ = measure_face(dark, FACE)
        self.assertEqual(m["blur_score"], 0)
        state, why = classify(m, .4, QualityRules(min_size=100))
        self.assertEqual(state, "REJECTED")
        self.assertTrue({"BLURRY_FACE", "TOO_DARK", "LOW_CONFIDENCE", "FACE_TOO_SMALL"}.issubset(why))
        bright, _ = measure_face(np.full_like(sharp, 255), FACE)
        self.assertIn("OVEREXPOSED", classify(bright, .8, QualityRules())[1])
        aligned = align_face(sharp, FACE, 96)
        self.assertEqual(aligned.shape, (96, 96, 3))
        self.assertIsNone(align_face(sharp, FaceDetection(FACE.bbox, .8, (None,)*5)))
        reference = FaceDetection((0, 0, 111, 111), .8, tuple(map(tuple, REFERENCE)))
        identity = align_face(sharp[:112, :112], reference)
        np.testing.assert_array_equal(identity, sharp[:112, :112])

    def test_many_candidates_are_preserved_as_ambiguous(self):
        detector = Mock()
        detector.detect.return_value = [FACE, FaceDetection((95, 5, 115, 40), .5, (None,)*5)]
        image = np.zeros((140, 150, 3), dtype=np.uint8)
        person = DetectionResult(9, 0, "person", .88, 10, 10, 130, 138)
        faces, no_face = faces_in_people(image, [person], detector, {**SETTINGS, "crop_padding": 0})
        self.assertEqual(no_face, [])
        self.assertEqual(len(faces), 2)
        self.assertEqual(faces[0][0].bbox, (20, 20, 100, 110))
        self.assertEqual(faces[0][0].landmarks[0], (35, 45))
        self.assertTrue(all(face[2] for face in faces))

    def test_one_to_one_eye_assignment(self):
        gt = [(25, 35), (65, 35)]
        self.assertAlmostEqual(eye_nme([(27, 35), (67, 35)], gt), .05)
        self.assertEqual(eye_nme(gt[::-1], gt), 0)
        self.assertIsNone(eye_nme(gt, [gt[0], gt[0]]))
        predicted = dict(face_bbox_x1=10, face_bbox_y1=10, face_bbox_x2=90, face_bbox_y2=100,
                         landmarks=dict(image_left_eye=gt[0], image_right_eye=gt[1]))
        self.assertEqual(len(match_eyes([predicted, predicted], [gt], .25)), 1)
        self.assertFalse(match_eyes([predicted], [[(99, 30), (119, 30)]], .25))

    def test_evaluator_excludes_deleted_and_counts_unlabelled_predictions(self):
        with TemporaryDirectory() as temp:
            seq = Path(temp)/KEY.sequence_id
            seq.mkdir()
            streams = asdict(KEY)
            label = {
                "frame_id": "01", "image_status": "matched",
                "left_eye_x": 25, "left_eye_y": 35, "right_eye_x": 65, "right_eye_y": 35,
            }
            annotation = {"sequences": [{**streams, "annotations": [label],
                "frames": {"01": {"attributes": {}}, "02": {"attributes": {}},
                           "03": {"attributes": {"deleted": "true"}}}}]}
            for filename, records in (
                ("frames", [{**streams, "frame_id": fid, "status": "ok",
                            "methods": {"person_crop": {"face_count": 0}, "full_frame": {"face_count": 1}}}
                           for fid in ("01", "02", "03")]),
                ("predictions", [{**streams, "frame_id": fid, "detection_source": "full_frame",
                                   "face_detection_id": 1, "face_width": 80, "face_height": 90,
                                   "face_bbox_x1": 10, "face_bbox_y1": 10, "face_bbox_x2": 90,
                                   "face_bbox_y2": 100, "landmarks": {
                                       "image_left_eye": [25, 35], "image_right_eye": [65, 35]}}
                                 for fid in ("01", "02", "03")]),
            ):
                (seq/(filename+".jsonl")).write_text(
                    "\n".join(json.dumps(record) for record in records), encoding="utf-8")
            result = evaluate([seq], annotation, .25, Path(temp))
            self.assertEqual(result["methods"]["person_crop"]["missed"], 1)
            self.assertEqual(result["methods"]["full_frame"]["coverage"], 1)
            self.assertEqual(result["methods"]["full_frame"]["predictions_on_unlabelled"], 1)
            self.assertEqual(result["differences"]["deleted_frames"], 1)
            self.assertEqual(result["differences"]["full_only_matched_annotations"], 1)

    def test_face_pipeline_no_ground_truth_and_bad_frames(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)/"run"
            image = np.full((128, 128, 3), 50, dtype=np.uint8)
            image[::2] = 170
            model = Mock(provider="synthetic")
            model.detect.side_effect = [[FACE], [FACE], []]
            person = DetectionResult(1, 0, "person", .9, 0, 0, 125, 125)
            frames = [FrameData(KEY, "01", image), FrameData(KEY, "02", image), FrameData(KEY, "03", None)]
            summary = run_sequence(frames, KEY, model, lambda f: [person] if f.frame_id == "01" else [],
                                   out, SETTINGS, QualityRules(), 30, crops=1)
            self.assertEqual((summary["frames"], summary["errors"], summary["person_detections"]), (3,1,1))
            pred = [json.loads(line) for line in (out/"predictions.jsonl").read_text().splitlines()]
            self.assertEqual([x["person_detection_id"] for x in pred], [1, None])
            self.assertTrue(all(x["aligned"] for x in pred))
            logs = [json.loads(line) for line in (out/"frames.jsonl").read_text().splitlines()]
            self.assertEqual(logs[1]["methods"]["full_frame"]["status"], "NO_FACE")
            self.assertEqual(logs[2]["status"], "unreadable")
            cap = cv2.VideoCapture(str(out/"annotated.mp4"))
            try:
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 2)
            finally:
                cap.release()
            self.assertTrue((out/"face_samples/person_crop/QUALIFIED/01_1_aligned.jpg").exists())
            with self.assertRaises(ValueError):
                PersonCache.check_metadata({"camera_id": "C2"}, {"camera_id": "C1"})


if __name__ == "__main__":
    unittest.main()
