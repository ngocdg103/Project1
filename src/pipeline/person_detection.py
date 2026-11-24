"""Run person detection on ChokePoint image streams or on a video/camera."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import asdict, fields
from itertools import islice
import json
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter

import cv2

from src.detection.person_detector import DetectionResult, PersonDetector, crop_person
from src.preprocessing.frame_sources import (
    StreamKey, VideoSource, discover_chokepoint, image_frames,
)

METADATA_FIELDS = [field.name for field in fields(StreamKey)] + ["frame_id"]
DETECTION_FIELDS = [field.name for field in fields(DetectionResult)]


def draw_frame(frame, detections, fps):
    image = frame.image.copy()
    height, width = image.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        start = floor(x1), floor(y1)
        end = min(width - 1, ceil(x2) - 1), min(height - 1, ceil(y2) - 1)
        cv2.rectangle(image, start, end, (80, 220, 90), 2)
        cv2.putText(image, f"Person {det.confidence:.2f}", (start[0], max(15, start[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 90), 2, cv2.LINE_AA)
    stream = frame.stream
    label = f"{stream.session_id or stream.sequence_id} {stream.camera_id or ''}"
    label += f" | frame {frame.frame_id} | {fps:.1f} FPS"
    cv2.rectangle(image, (0, 0), (width - 1, 24), (25, 25, 25), -1)
    cv2.putText(image, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return image


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    data.tofile(path)


def predict_frames(frames, detector, batch_size):
    source = iter(frames)
    size = None
    while batch := list(islice(source, batch_size)):
        valid = []
        statuses = []
        for frame in batch:
            if frame.image is None:
                statuses.append("unreadable")
                continue
            size = size or frame.image.shape[:2]
            if frame.image.shape[:2] != size:
                statuses.append("size_mismatch")
                continue
            valid.append(frame.image)
            statuses.append("ok")
        results = iter(())
        duration = 0.0
        if valid:
            started = perf_counter()
            if batch_size == 1:
                results = iter([detector.detect(valid[0])])
            else:
                results = iter(detector.detect_batch(valid))
            duration = (perf_counter() - started) / len(valid)
        for frame, status in zip(batch, statuses, strict=True):
            if status == "ok":
                yield frame, next(results), duration, status
            else:
                yield frame, [], 0.0, status


def run_stream(frames, detector, output, playback_fps, fps_source,
               max_crops=0, sample_ids=(), selection=None, batch_size=1):
    if not isfinite(playback_fps) or playback_fps <= 0:
        raise ValueError("Playback FPS must be positive and finite")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    confidence_sum = 0.0
    inference_seconds = 0.0
    examples = set()
    wanted = set(sample_ids)
    stream = None
    writer = None
    size = None
    started = perf_counter()
    with ExitStack() as stack:
        predictions = csv.DictWriter(
            stack.enter_context((output / "predictions.csv").open("w", newline="", encoding="utf-8")),
            METADATA_FIELDS + DETECTION_FIELDS + ["crop_path"],
        )
        frame_log = csv.DictWriter(
            stack.enter_context((output / "frames.csv").open("w", newline="", encoding="utf-8")),
            METADATA_FIELDS + ["image_path", "timestamp", "status", "detections"],
        )
        predictions.writeheader()
        frame_log.writeheader()
        for frame, detections, inference_time, status in predict_frames(frames, detector, batch_size):
            if stream is None:
                stream = frame.stream
            if frame.stream != stream:
                raise ValueError("A video output can contain only one stream")
            metadata = {**asdict(stream), "frame_id": frame.frame_id}
            frame_row = {**metadata, "image_path": frame.image_path, "timestamp": frame.timestamp}
            counts["frames_input"] += 1
            if status != "ok":
                frame_log.writerow({**frame_row, "status": status})
                counts["frames_error"] += 1
                continue

            if writer is None:
                size = frame.image.shape[1::-1]
                # MP4 encoders can truncate odd dimensions. Pad the display
                # only, keeping coordinates and crops relative to the source.
                video_size = tuple(n + n % 2 for n in size)
                writer = cv2.VideoWriter(str(output / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), playback_fps, video_size)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise OSError(f"Could not open MP4 writer in {output}")

            inference_seconds += inference_time
            counts["frames_processed"] += 1
            counts["frames_with_detection" if detections else "frames_without_detection"] += 1
            counts["detections"] += len(detections)
            frame_log.writerow({**frame_row, "status": "ok", "detections": len(detections)})
            for detection in detections:
                confidence_sum += detection.confidence
                crop_path = None
                if counts["crops"] < max_crops:
                    crop = crop_person(frame.image, detection)
                    if crop is not None and crop.size:
                        crop_path = Path("person_crops") / f"{frame.frame_id}_{detection.detection_id}.jpg"
                        save_image(output / crop_path, crop)
                        counts["crops"] += 1
                predictions.writerow({**metadata, **asdict(detection), "crop_path": crop_path})

            fps = counts["frames_processed"] / max(perf_counter() - started, 1e-9)
            annotated = draw_frame(frame, detections, fps)
            writer.write(cv2.copyMakeBorder(
                annotated, 0, size[1] % 2, 0, size[0] % 2, cv2.BORDER_CONSTANT,
            ))
            category = ("none", "one", "multiple")[min(len(detections), 2)]
            if category not in examples or frame.frame_id in wanted:
                examples.add(category)
                wanted.discard(frame.frame_id)
                save_image(output / "sample_frames" / f"{category}_{frame.frame_id}.jpg", annotated)
                save_image(output / "sample_frames" / f"source_{frame.frame_id}.jpg", frame.image)

    elapsed = perf_counter() - started
    summary = {
        **(asdict(stream) if stream else {}),
        **{key: counts[key] for key in (
            "frames_input", "frames_processed", "frames_error", "detections",
            "frames_with_detection", "frames_without_detection", "crops",
        )},
        "mean_confidence": confidence_sum / counts["detections"] if counts["detections"] else None,
        "seconds": elapsed,
        "inference_seconds": inference_seconds,
        "inference_fps": counts["frames_processed"] / inference_seconds if inference_seconds else 0,
        "end_to_end_fps": counts["frames_processed"] / elapsed if elapsed else 0,
        "playback_fps": playback_fps, "playback_fps_source": fps_source,
        "sample_ids_unavailable": sorted(wanted), "selection": selection,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def positive_int(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("chokepoint", "mot17", "video"), required=True)
    parser.add_argument("--root", type=Path, help="ChokePoint extracted image directory")
    parser.add_argument("--session")
    parser.add_argument("--sequence")
    parser.add_argument("--camera", help="ChokePoint camera ID, e.g. C1")
    parser.add_argument("--video")
    parser.add_argument("--camera-index", type=int)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--limit", type=positive_int, help="Maximum selected frames per stream")
    parser.add_argument("--stride", type=positive_int, default=1)
    parser.add_argument("--start", type=int, default=0, help="Zero-based index in sorted images/video")
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--save-crops", action="store_true")
    parser.add_argument("--max-crops", type=positive_int, default=12)
    parser.add_argument("--output-fps", type=float)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--imgsz", type=positive_int)
    parser.add_argument("--device")
    parser.add_argument("--max-det", type=positive_int)
    parser.add_argument("--cpu-threads", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    args = parser.parse_args()
    if args.start < 0 or any(value is not None and not 0 <= value <= 1
                             for value in (args.conf, args.iou)):
        parser.error("Require start >= 0 and confidence/IoU in [0, 1]")
    if args.output_fps is not None and (not isfinite(args.output_fps) or args.output_fps <= 0):
        parser.error("Output FPS must be positive and finite")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    if args.dataset == "chokepoint":
        if not args.root or args.output_fps is None or args.video or args.camera_index is not None:
            parser.error("ChokePoint requires --root and --output-fps")
        if args.output.resolve().is_relative_to(args.root.resolve()):
            parser.error("Choose an output directory outside the ChokePoint input")
        streams = {
            key: paths for key, paths in discover_chokepoint(args.root).items()
            if all(value is None or value == actual for value, actual in (
                (args.session, key.session_id), (args.sequence, key.sequence_id), (args.camera, key.camera_id),
            ))
        }
        if not streams:
            parser.error("No ChokePoint image streams matched the input and filters")
    else:
        if args.root or args.session or args.sequence or args.camera:
            parser.error("--root, --session, --sequence and --camera apply to ChokePoint")
        if args.dataset == "mot17" and args.camera_index is not None:
            parser.error("MOT17 requires a video")
        if args.video and args.camera_index is not None:
            parser.error("Choose --video or --camera-index")
        if args.dataset == "video" and not args.video and args.camera_index is None:
            parser.error("Provide --video or --camera-index")

    if args.cpu_threads is not None:
        import torch
        torch.set_num_threads(args.cpu_threads)
    options = {key: getattr(args, key) for key in ("iou", "imgsz", "device", "max_det")
               if getattr(args, key) is not None}
    detector = PersonDetector(args.weights, conf=args.conf, **options)
    selection = {
        "start": args.start, "stride": args.stride, "limit": args.limit,
        "weights": args.weights, "confidence_threshold": args.conf,
        "batch_size": args.batch_size, **options,
    }

    def run(key, frames, fps, source):
        report = run_stream(
            frames, detector, args.output / key.sequence_id, fps, source,
            max_crops=args.max_crops if args.save_crops else 0,
            sample_ids=args.sample_id, selection=selection, batch_size=args.batch_size,
        )
        print(key.sequence_id, json.dumps(report))
        return report["frames_processed"]

    processed = 0
    if args.dataset == "chokepoint":
        for key, paths in streams.items():
            selected = dict(islice(islice(paths.items(), args.start, None, args.stride), args.limit))
            processed += run(key, image_frames(key, selected), args.output_fps, "configured")
    else:
        source = args.camera_index if args.camera_index is not None else (
            args.video or "data/evidences/MOT17/MOT17-02-FRCNN.mp4"
        )
        name = f"camera_{source}" if isinstance(source, int) else Path(source).stem
        key = StreamKey("MOT17" if args.dataset == "mot17" else "Video",
                        None, name, name if isinstance(source, int) else None)
        with VideoSource(source, key) as video:
            fps = args.output_fps or video.fps / args.stride
            if not isfinite(fps) or fps <= 0:
                parser.error("Source has no FPS metadata. Specify --output-fps")
            frames = islice(islice(video, args.start, None, args.stride), args.limit)
            processed += run(key, frames, fps, "configured" if args.output_fps else "source/stride")
    if not processed:
        parser.exit(1, "No readable frames were processed. See frames.csv for input errors.\n")


if __name__ == "__main__":
    main()
