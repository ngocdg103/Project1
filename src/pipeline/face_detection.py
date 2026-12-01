"""Compare person-crop and full-frame SCRFD on exactly the same source frames."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import islice
import hashlib
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.detection.face_detector import FaceDetection, FaceDetector, LANDMARKS, crop_bounds
from src.detection.face_quality import QualityRules, align_face, classify, measure_face
from src.detection.person_detector import PersonDetector
from src.pipeline.person_detection import positive_int, save_image
from src.preprocessing.frame_sources import discover_chokepoint, image_frames
from src.preprocessing.person_cache import PersonCache


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area - intersection)


def faces_in_people(image, people, detector, config):
    candidates = []
    no_face = []
    for person in people:
        bounds = crop_bounds(person.xyxy, image.shape[1], image.shape[0], config["crop_padding"])
        if bounds is None:
            no_face.append(person.detection_id)
            continue
        x, y, x2, y2 = bounds
        faces = detector.detect(image[y:y2, x:x2], config["crop_size"])
        if not faces:
            no_face.append(person.detection_id)
        for f in faces:
            box = tuple(c + offset for c, offset in zip(f.bbox, (x, y, x, y), strict=True))
            center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
            inside = person.bbox_x1 <= center[0] <= person.bbox_x2 and person.bbox_y1 <= center[1] <= person.bbox_y2
            landmarks = tuple(None if p is None else (p[0]+x, p[1]+y) for p in f.landmarks)
            candidates.append((FaceDetection(box, f.confidence, landmarks), person.detection_id,
                               len(faces) != 1 or not inside, (x2-x, y2-y)))
    # Consolidate overlapping predictions from different crops without assigning an identity.
    groups = []
    for face, parent, ambiguous, size in sorted(candidates, key=lambda item: -item[0].confidence):
        group = next((g for g in groups if parent not in g[1] and iou(face.bbox, g[0].bbox) >= config["ambiguous_iou"]), None)
        if group is None:
            groups.append([face, {parent}, ambiguous, size])
        else:
            group[1].add(parent)
            group[2] = True
    return [(face, sorted(parents), ambiguous, size) for face, parents, ambiguous, size in groups], no_face


def draw(image, people, predictions, label):
    canvas = image.copy()
    for person in people:
        x1, y1, x2, y2 = map(round, person.xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), (255, 100, 55), 2)
        cv2.putText(canvas, f"Person {person.confidence:.2f}", (x1, max(35, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 100, 55), 1, cv2.LINE_AA)
    colors = {"QUALIFIED": (30, 220, 70), "REJECTED": (40, 100, 255), "AMBIGUOUS": (15, 225, 255)}
    for row in predictions:
        x1, y1, x2, y2 = (round(row[f"face_bbox_{axis}"]) for axis in ("x1", "y1", "x2", "y2"))
        color = colors[row["quality_status"]]
        cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), color, 2)
        for p in row["landmarks"].values():
            if p is not None:
                cv2.circle(canvas, tuple(map(round, p)), 2, color, -1)
        why = "/".join(row["rejection_reasons"])
        cv2.putText(canvas, f'{row["quality_status"]} {row["face_confidence"]:.2f}',
                    (x1, max(35, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
        if why:
            cv2.putText(canvas, why, (x1, min(canvas.shape[0]-4, y2+14)),
                        cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1]-1, 24), (28, 28, 28), -1)
    cv2.putText(canvas, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run_sequence(frames, key, detector, people_for, out, config, rules, fps, crops=0, video=True):
    out.mkdir(parents=True, exist_ok=False)
    totals = Counter()
    durations = Counter()
    sample_counts = Counter()
    writer = None
    frame_shape = None
    started = perf_counter()
    try:
        with (out/"predictions.jsonl").open("w", encoding="utf-8") as pf, (out/"frames.jsonl").open("w", encoding="utf-8") as ff:
            for frame in frames:
                frame_start = perf_counter()
                meta = {**asdict(key), "frame_id": frame.frame_id}
                totals["frames"] += 1
                image = frame.image
                if image is None or (frame_shape and image.shape != frame_shape):
                    totals["errors"] += 1
                    ff.write(json.dumps({**meta, "status": "unreadable" if image is None else "size_mismatch",
                                         "person_count": None, "methods": None,
                                         "processing_time_ms": (perf_counter()-frame_start)*1000})+"\n")
                    continue
                frame_shape = image.shape
                t = perf_counter()
                people = people_for(frame)
                p_time = perf_counter() - t
                totals["person_detections"] += len(people)
                t = perf_counter()
                a, no_face = faces_in_people(image, people, detector, config)
                a_time = perf_counter() - t
                t = perf_counter()
                b = [(face, [], False, None) for face in detector.detect(image, config["frame_size"])]
                b_time = perf_counter() - t
                times = Counter(person=p_time, face_a=a_time, face_b=b_time)
                methods = {}
                rendered = []
                for name, candidates in (("person_crop", a), ("full_frame", b)):
                    rows = []
                    for fid, (face, parents, ambiguous, size) in enumerate(candidates, 1):
                        t = perf_counter()
                        metrics, original = measure_face(image, face)
                        status, reasons = classify(metrics, face.confidence, rules, ambiguous)
                        quality_time = perf_counter()-t
                        times[f"quality_{name}"] += quality_time
                        t = perf_counter()
                        aligned = align_face(image, face, config["aligned_size"]) if status == "QUALIFIED" else None
                        align_time = perf_counter()-t
                        times[f"alignment_{name}"] += align_time
                        if aligned is None and status == "QUALIFIED":
                            status, reasons = "REJECTED", ["ALIGNMENT_FAILED"]
                        row = {
                            **meta, "person_detection_id": parents[0] if len(parents) == 1 and not ambiguous else None,
                            "candidate_person_detection_ids": parents, "person_crop_size": size,
                            "face_detection_id": fid, "detection_source": name,
                            **{f"face_bbox_{axis}": value for axis, value in zip(("x1","y1","x2","y2"), face.bbox, strict=True)},
                            "face_confidence": face.confidence, "landmarks": dict(zip(LANDMARKS, face.landmarks, strict=True)),
                            **metrics, "source_width": image.shape[1], "source_height": image.shape[0],
                            "quality_score": None, "quality_status": status, "rejection_reasons": reasons,
                            "aligned": aligned is not None, "processing_time_ms": (quality_time+align_time)*1000,
                        }
                        rows.append(row)
                        sample_key = name, status
                        if sample_counts[sample_key] < crops:
                            stem = f"{name}/{status}/{frame.frame_id}_{fid}"
                            save_image(out/"face_samples"/f"{stem}_original.jpg", original)
                            if aligned is not None:
                                save_image(out/"face_samples"/f"{stem}_aligned.jpg", aligned)
                            sample_counts[sample_key] += 1
                        pf.write(json.dumps(row, allow_nan=False)+"\n")
                    count = Counter(row["quality_status"] for row in rows)
                    methods[name] = dict(face_count=len(rows), qualified=count["QUALIFIED"], rejected=count["REJECTED"],
                                         ambiguous=count["AMBIGUOUS"], status="FACES" if rows else "NO_FACE")
                    for state in ("face_count", "qualified", "rejected", "ambiguous"):
                        totals[f"{name}_{state}"] += methods[name][state]
                    if video:
                        t = perf_counter()
                        label = f'{key.sequence_id} | {frame.frame_id} | {name} | {totals["frames"]/(perf_counter()-started):.1f} proc FPS'
                        rendered.append(draw(image, people, rows, label))
                        times["visualization"] += perf_counter()-t
                if video:
                    t = perf_counter()
                    view = np.hstack(rendered)
                    h, w = view.shape[:2]
                    if writer is None:
                        writer = cv2.VideoWriter(str(out/"annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h+h%2))
                        if not writer.isOpened():
                            raise OSError(f"Cannot open MP4 encoder in {out}")
                    writer.write(cv2.copyMakeBorder(view, 0, h%2, 0, 0, cv2.BORDER_CONSTANT) if h%2 else view)
                    times["visualization"] += perf_counter()-t
                durations.update(times)
                ff.write(json.dumps({**meta, "status": "ok", "person_count": len(people),
                                     "person_no_face_ids": no_face, "methods": methods,
                                     "processing_time_ms": (perf_counter()-frame_start)*1000,
                                     "stages_ms": {k: v*1000 for k, v in times.items()}})+"\n")
    finally:
        if writer is not None:
            writer.release()
    elapsed = perf_counter()-started
    successful = totals["frames"]-totals["errors"]
    summary = {**asdict(key), **totals, "errors": totals["errors"], "stages_seconds": durations,
               "runtime_seconds": elapsed, "end_to_end_fps": successful/elapsed,
               "inference_fps": {method: successful/durations[stage] if durations[stage] else None
                                 for method, stage in (("person_crop", "face_a"), ("full_frame", "face_b"))},
               "aligned_successes": {name: totals[f"{name}_qualified"] for name in ("person_crop", "full_frame")},
               "batch_size": 1, "provider": detector.provider, "playback_fps": fps if video else None}
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/ChokePoint/images"))
    parser.add_argument("--person-cache", type=Path, help="Task 02 full_demo root. Omit to run YOLO.")
    parser.add_argument("--person-weights", default="yolo11n.pt")
    parser.add_argument("--face-weights", type=Path, default=Path("models/scrfd_det_500m.onnx"))
    parser.add_argument("--config", type=Path, default=Path("configs/face_quality.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", action="append")
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--stride", type=positive_int, default=1)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--sample-crops", type=positive_int)
    parser.add_argument("--padding", type=float)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (args.start < 0 or not isfinite(args.fps) or args.fps <= 0
            or args.output.resolve().is_relative_to(args.root.resolve())):
        parser.error("Require start >= 0, positive FPS and output outside the source")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = cfg["detector"]
    if args.padding is not None:
        settings["crop_padding"] = args.padding
    if (not 0 <= settings["crop_padding"] <= 1 or not 0 < settings["confidence"] < 1
            or not 0 < settings["nms"] < 1 or not 0 < settings["ambiguous_iou"] <= 1
            or any(settings[k] < 1 for k in ("frame_size","crop_size","aligned_size"))):
        parser.error("Invalid face detector settings")
    rules = QualityRules(**cfg["quality"])
    streams = {key: paths for key, paths in discover_chokepoint(args.root).items()
               if (not args.session or key.session_id in args.session)
               and (not args.sequence or key.sequence_id in args.sequence)}
    if not streams:
        parser.error("No matching ChokePoint sequences")
    cv2.setNumThreads(1)
    detector = FaceDetector(args.face_weights, settings["confidence"], settings["nms"], args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    with args.face_weights.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    (args.output/"run.json").write_text(json.dumps({
        "config": cfg, "provider": detector.provider, "weights_sha256": sha,
        "person_source": "task02_cache" if args.person_cache else "yolo_inference",
        "start": args.start, "stride": args.stride, "limit": args.limit,
    }, indent=2), encoding="utf-8")
    live = {}
    if not args.person_cache:
        import torch
        torch.set_num_threads(args.threads)
    for key, paths in streams.items():
        size = 800 if key.camera_id == "C2" else 640
        if args.person_cache:
            provider = PersonCache(args.person_cache/key.sequence_id, key, paths, args.person_weights, .25, size).for_frame
        else:
            if size not in live:
                live[size] = PersonDetector(args.person_weights, conf=.25, imgsz=size)
            model = live[size]
            provider = lambda frame: model.detect(frame.image)
        selected = dict(islice(islice(paths.items(), args.start, None, args.stride), args.limit))
        if not selected:
            raise ValueError(f"No frames selected for {key.sequence_id}")
        result = run_sequence(image_frames(key, selected), key, detector, provider, args.output/key.sequence_id,
                              settings, rules, args.fps, args.sample_crops or 0, not args.no_video)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
