import csv
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.detection.person_detector import DetectionResult, clip_bbox, crop_person
from src.pipeline.person_detection import main, predict_frames, run_stream
from src.preprocessing.chokepoint_annotations import parse_xml
from src.preprocessing.chokepoint_archives import extract_archive
from src.preprocessing.frame_sources import FrameData, discover_chokepoint, image_frames
from src.preprocessing.preprocess_chokepoint import convert_sequence


PERSON = '<person id="0007"><leftEye x="12" y="9"/><rightEye x="16" y="9"/></person>'


class ChokePointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.xml = self.root / "P1E_S1_C1.xml"
        self.images = self.root / "images"
        self.camera = self.images / "P1E_S1" / "P1E_S1_C1"
        self.camera.mkdir(parents=True)
        self.image = np.full((48, 64, 3), 120, dtype=np.uint8)

    def xml_report(self, frames, images=None):
        self.xml.write_text(f'<!DOCTYPE GroundTruth><dataset name="P1E_S1_C1">{frames}</dataset>')
        return parse_xml(self.xml, images)

    def test_valid_annotation_preserves_ids_and_joins_image(self):
        image = self.camera / "00000002.jpg"
        report = self.xml_report(f'<frame number="00000002">{PERSON}</frame>', {"00000002": image})
        row, = report["annotations"]
        self.assertEqual((row["person_id"], row["frame_id"]), ("0007", "00000002"))
        self.assertEqual((row["left_eye_x"], row["right_eye_y"]), (12, 9))
        self.assertEqual(row["image_path"], str(image))
        self.assertEqual(row["image_status"], "matched")
        self.assertEqual(row["session_id"], "P1E_S1")

    def test_missing_fields_and_empty_and_deleted_frames(self):
        report = self.xml_report(
            f'<frame>{PERSON}</frame><frame number="1"><person id="3"/></frame>'
            '<frame number="2"/><frame number="3" deleted="true"/>',
            {"3": self.camera / "3.jpg"},
        )
        self.assertEqual(report["counts"]["invalid_annotations"], 2)
        self.assertEqual(report["counts"]["frames_without_face_labels"], 1)
        self.assertEqual(report["counts"]["deleted_frames"], 1)
        self.assertEqual(report["counts"]["deleted_frame_with_image"], 1)
        self.assertEqual(report["frames"]["3"]["attributes"]["deleted"], "true")
        self.assertEqual(report["frames"]["3"]["image_status"], "matched")
        self.assertEqual(report["counts"]["missing_image"], 2)
        self.assertEqual(report["annotations"], [])

    def test_malformed_xml(self):
        self.xml.write_text("<dataset>")
        self.assertEqual(parse_xml(self.xml)["counts"]["invalid_xml"], 1)

    def test_duplicate_and_missing_image(self):
        report = self.xml_report(
            f'<frame number="2">{PERSON}{PERSON}</frame><frame number="2"/>',
            {"9": self.camera / "9.jpg"},
        )
        for issue in ("duplicate_frame", "duplicate_annotation", "missing_image", "image_without_xml_frame"):
            self.assertEqual(report["counts"][issue], 1)
        self.assertEqual(report["annotations"][0]["image_status"], "missing")

    def test_loader_numeric_order_camera_isolation_and_bad_image(self):
        cv2.imwrite(str(self.camera / "002.jpg"), self.image)
        cv2.imwrite(str(self.camera / "1.jpg"), self.image)
        (self.camera / "10.jpg").write_bytes(b"undecodable")
        other = self.camera.with_name("P1E_S1_C2")
        other.mkdir()
        cv2.imwrite(str(other / "002.jpg"), self.image)
        streams = discover_chokepoint(self.images)
        by_camera = {key.camera_id: list(image_frames(key, paths)) for key, paths in streams.items()}
        self.assertEqual([f.frame_id for f in by_camera["C1"]], ["1", "002", "10"])
        self.assertEqual([f.frame_id for f in by_camera["C2"]], ["002"])
        self.assertEqual(by_camera["C1"][0].stream.session_id, "P1E_S1")
        np.testing.assert_array_equal(by_camera["C1"][0].image, self.image)
        self.assertIsNone(by_camera["C1"][2].image)

    def test_boxes_and_crops(self):
        self.assertEqual(clip_bbox((-2, -3, 5, 9), 4, 5), (0, 0, 4, 5))
        self.assertIsNone(clip_bbox((0, 0, float("nan"), 5), 4, 5))
        self.assertIsNone(clip_bbox((2, 0, 1, 5), 4, 5))
        det = DetectionResult(1, 0, "person", .8, .5, 1.1, 3.5, 5.2)
        np.testing.assert_array_equal(crop_person(self.image, det), self.image[1:6, :4])

    def test_cli_selects_camera_and_rejects_invalid_fps(self):
        cv2.imwrite(str(self.camera / "01.jpg"), self.image)
        args = ["person_detection", "--dataset", "chokepoint", "--root", str(self.images),
                "--camera", "C2", "--output", str(self.root / "out"), "--output-fps"]
        for fps in ("0", "30"):
            with patch.object(sys, "argv", args + [fps]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as ctx:
                    main()
            self.assertEqual(ctx.exception.code, 2)

    def test_pipeline_serialization_no_ground_truth(self):
        cv2.imwrite(str(self.camera / "0001.jpg"), self.image)
        cv2.imwrite(str(self.camera / "0002.jpg"), self.image)
        (self.camera / "0003.jpg").write_bytes(b"broken")
        key, paths = next(iter(discover_chokepoint(self.images).items()))
        detector = unittest.mock.Mock()
        detector.detect.side_effect = [
            [DetectionResult(1, 0, "person", .8, 30, 27, 50, 47),
             DetectionResult(2, 0, "person", .6, 1, 2, 10, 20)],
            [],
        ]
        out = self.root / "out"
        report = run_stream(image_frames(key, paths), detector, out, 30, "configured", max_crops=1)
        self.assertEqual((report["frames_input"], report["frames_error"]), (3, 1))
        self.assertEqual((report["detections"], report["frames_without_detection"], report["crops"]), (2, 1, 1))
        self.assertTrue(detector.detect.call_args.args[0].flags["C_CONTIGUOUS"])
        self.assertEqual(json.loads((out / "summary.json").read_text())["frames_processed"], 2)
        with (out / "predictions.csv").open(newline="") as handle:
            first, second = csv.DictReader(handle)
        self.assertEqual((first["frame_id"], first["detection_id"], second["detection_id"]), ("0001", "1", "2"))
        crop = cv2.imread(str(out / first["crop_path"]))
        np.testing.assert_array_equal(crop, self.image[27:47, 30:50])
        self.assertEqual(second["crop_path"], "")
        self.assertTrue((out / "sample_frames" / "none_0002.jpg").is_file())
        capture = cv2.VideoCapture(str(out / "annotated.mp4"))
        try:
            self.assertTrue(capture.read()[0])
            self.assertTrue(capture.read()[0])
            self.assertFalse(capture.read()[0])
        finally:
            capture.release()

    def test_batched_inference_preserves_frame_order_across_errors(self):
        cv2.imwrite(str(self.camera / "2.jpg"), self.image)
        key = next(iter(discover_chokepoint(self.images)))
        frames = [
            FrameData(key, "2", self.image),
            FrameData(key, "3", None),
            FrameData(key, "6", self.image[:20]),
            FrameData(key, "11", self.image),
            FrameData(key, "12", self.image),
        ]
        first = DetectionResult(1, 0, "person", .8, 30, 27, 50, 47)
        detector = unittest.mock.Mock()
        detector.detect_batch.side_effect = [[[first], []], [[first]]]
        results = list(predict_frames(frames, detector, batch_size=4))
        self.assertEqual([row[0].frame_id for row in results], ["2", "3", "6", "11", "12"])
        self.assertEqual([row[3] for row in results], ["ok", "unreadable", "size_mismatch", "ok", "ok"])
        self.assertEqual([row[1] for row in results], [[first], [], [], [], [first]])
        self.assertEqual([len(call.args[0]) for call in detector.detect_batch.call_args_list], [2, 1])

    def test_preprocessor_keeps_all_images_and_video_frame_mapping(self):
        cv2.imwrite(str(self.camera / "2.jpg"), self.image)
        cv2.imwrite(str(self.camera / "010.jpg"), self.image // 2)
        key, paths = next(iter(discover_chokepoint(self.images).items()))
        out = self.root / "video"
        path = convert_sequence(key, paths, out, 30)
        with (path.parent / "frames.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([(row["video_frame"], row["frame_id"]) for row in rows], [("1", "2"), ("2", "010")])
        capture = cv2.VideoCapture(str(path))
        try:
            self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 30)
            ok1, first = capture.read()
            ok2, second = capture.read()
            self.assertTrue(ok1 and ok2)
            self.assertGreater(first.mean(), second.mean())
            self.assertFalse(capture.read()[0])
        finally:
            capture.release()

        (self.camera / "9.jpg").write_bytes(b"broken")
        broken_paths = discover_chokepoint(self.images)[key]
        with self.assertRaisesRegex(ValueError, "Cannot read source image"):
            convert_sequence(key, broken_paths, out / "broken", 30)
        self.assertFalse((out / "broken" / key.sequence_id).exists())

    def test_archive_refuses_traversal(self):
        archive = self.root / "unsafe.tar.xz"
        with tarfile.open(archive, "w:xz") as stream:
            entry = tarfile.TarInfo("../bad")
            entry.size = 1
            stream.addfile(entry, BytesIO(b"x"))
        with self.assertRaises(ValueError):
            extract_archive(archive, self.root / "extracted")
        self.assertFalse((self.root / "extracted").exists())

    def test_extract_nested_camera_without_overwriting_destination(self):
        inner = BytesIO()
        with tarfile.open(fileobj=inner, mode="w:xz") as stream:
            frame = tarfile.TarInfo("P1E_S1_C1/00000000.jpg")
            frame.size = 4
            stream.addfile(frame, BytesIO(b"test"))
        archive = self.root / "P1E_S1.tar.xz"
        with tarfile.open(archive, "w:xz") as stream:
            entry = tarfile.TarInfo("P1E_S1_C1.tar.xz")
            entry.size = inner.tell()
            inner.seek(0)
            stream.addfile(entry, inner)
        original = archive.read_bytes()
        out = self.root / "extracted"
        extract_archive(archive, out)
        self.assertEqual((out / "P1E_S1_C1/00000000.jpg").read_bytes(), b"test")
        self.assertEqual(archive.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            extract_archive(archive, out)


if __name__ == "__main__":
    unittest.main()
