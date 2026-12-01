"""Measure eye-landmark matching against normalized ChokePoint XML."""

import argparse
from collections import Counter, defaultdict
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.pipeline.face_detection import draw, iou
from src.pipeline.person_detection import positive_int
from src.preprocessing.frame_sources import discover_chokepoint, image_frames


METHODS = ("person_crop", "full_frame")


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def eye_nme(points, truth):
    # Normalize each pair to image-horizontal order (XML names are image-relative in this release).
    a, b = sorted(points)
    x, y = sorted(truth)
    span = dist(x, y)
    return (dist(a, x)+dist(b, y))/(2*span) if span > 0 else None


def eyes(row):
    return (row["landmarks"]["image_left_eye"], row["landmarks"]["image_right_eye"])


def box(row):
    return tuple(row[f"face_bbox_{axis}"] for axis in ("x1", "y1", "x2", "y2"))


def match_eyes(predictions, truths, threshold):
    if not predictions or not truths:
        return []
    cost = np.full((len(predictions), len(truths)), 1e6)
    for i, row in enumerate(predictions):
        p = eyes(row)
        if any(point is None for point in p) or dist(*p) <= 0:
            continue
        x1, y1, x2, y2 = box(row)
        for j, gt in enumerate(truths):
            if not all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in gt):
                continue
            error = eye_nme(p, gt)
            if error is not None and error <= threshold:
                cost[i, j] = error
    pred, truth = linear_sum_assignment(cost)
    return [(int(i), int(j), float(cost[i,j])) for i,j in zip(pred, truth) if cost[i,j] < 1e6]


def compare_predictions(a, b):
    if not a or not b:
        return len(b)
    score = np.array([[iou(box(x), box(y)) for y in b] for x in a])
    qi, qj = linear_sum_assignment(np.where(score >= .50, 1-score, 1e6))
    return len(b) - sum(bool(score[i, j] >= .50) for i, j in zip(qi, qj))


def error_stats(values):
    if not values:
        return dict(mean_nme=None, p50_nme=None, p90_nme=None, p95_nme=None)
    return dict(mean_nme=float(np.mean(values)), **{f"p{p}_nme": float(np.percentile(values, p))
                                                 for p in (50, 90, 95)})


def evaluate(directories, annotations, threshold, out, video_paths=None, limit=0):
    truth_sets = {s["sequence_id"]: s for s in annotations["sequences"]}
    totals = {method: Counter() for method in METHODS}
    seq_reports = {}
    size_errors = defaultdict(list)
    all_errors = defaultdict(list)
    differences = Counter()
    with (out/"matches.jsonl").open("w", encoding="utf-8") as matches:
        for directory in directories:
            seq = directory.name
            if seq in seq_reports:
                raise ValueError(f"Duplicate evaluation sequence: {seq}")
            source = truth_sets[seq]
            counts = {method: Counter() for method in METHODS}
            rows = read_rows(directory/"frames.jsonl")
            preds = defaultdict(list)
            truth = defaultdict(list)
            seq_errors = defaultdict(list)
            views = {}
            seen = set()
            for label in source["annotations"]:
                p = [(label[f"{side}_eye_x"], label[f"{side}_eye_y"]) for side in ("left", "right")]
                if dist(*p) > 0 and label["image_status"] == "matched":
                    truth[label["frame_id"]].append(p)
            stream_fields = ("dataset_name", "session_id", "sequence_id", "camera_id")
            frame_ids = {frame["frame_id"] for frame in rows}
            prediction_ids = set()
            for p in read_rows(directory/"predictions.jsonl"):
                pid = p["frame_id"], p["detection_source"], p["face_detection_id"]
                if (pid[0] not in frame_ids or pid[1] not in METHODS or pid in prediction_ids
                        or any(p[k] != source[k] for k in stream_fields)):
                    raise ValueError(f"Invalid evaluation prediction metadata: {seq}/{pid}")
                prediction_ids.add(pid)
                preds[p["frame_id"], p["detection_source"]].append(p)
            for frame in rows:
                fid = frame["frame_id"]
                if fid in seen or any(frame[k] != source[k] for k in stream_fields):
                    raise ValueError(f"Invalid evaluation frame metadata: {seq}/{fid}")
                seen.add(fid)
                xml_frame = source["frames"].get(fid)
                if frame["status"] != "ok" or xml_frame is None:
                    differences["unavailable_frames"] += 1
                    continue
                if xml_frame["attributes"].get("deleted") == "true":
                    differences["deleted_frames"] += 1
                    continue
                gt = truth[fid]
                crop = preds[fid, METHODS[0]]
                full = preds[fid, METHODS[1]]
                if any(len(pred) != frame["methods"][method]["face_count"]
                       for method, pred in zip(METHODS, (crop, full), strict=True)):
                    raise ValueError(f"Evaluation prediction counts mismatch: {seq}/{fid}")
                differences["full_only_iou_predictions"] += compare_predictions(crop, full)
                found = []
                overlays = []
                for method, predictions in zip(METHODS, (crop, full), strict=True):
                    pairs = match_eyes(predictions, gt, threshold)
                    hit = {j for _, j, _ in pairs}
                    found.append(hit)
                    counts[method].update(dict(eligible=len(gt), matched=len(hit), missed=len(gt)-len(hit),
                                               unmatched_predictions=len(predictions)-len(hit),
                                               predictions_on_unlabelled=len(predictions) if not gt else 0))
                    for i, j, nme in pairs:
                        pred = predictions[i]
                        seq_errors[method].append(nme)
                        all_errors[method].append(nme)
                        size = min(pred["face_width"], pred["face_height"])
                        bucket = "<32" if size < 32 else "32–47" if size < 48 else "48–63" if size < 64 else "64+"
                        size_errors[method, bucket].append(nme)
                        matches.write(json.dumps({
                            "sequence_id": seq, "camera_id": frame["camera_id"], "session_id": frame["session_id"],
                            "frame_id": fid, "method": method, "face_detection_id": pred["face_detection_id"],
                            "nme": nme, "face_size": size, "ground_truth_eyes": gt[j],
                        })+"\n")
                    overlays.append((predictions, pairs))
                differences["full_only_matched_annotations"] += len(found[1] - found[0])
                differences["crop_only_matched_annotations"] += len(found[0] - found[1])
                if video_paths and seq == video_paths[0].sequence_id and len(views) < limit and gt:
                    views[fid] = gt, overlays
            seq_reports[seq] = {}
            for method in METHODS:
                c = counts[method]
                totals[method].update(c)
                seq_reports[seq][method] = {**c, **error_stats(seq_errors[method]),
                                            "coverage": c["matched"]/c["eligible"] if c["eligible"] else None}
            if views:
                render_evaluation(out/"evaluation.mp4", video_paths, views)
    combined = {method: {**c, **error_stats(all_errors[method]),
                         "coverage": c["matched"]/c["eligible"] if c["eligible"] else None}
                for method, c in totals.items()}
    report = {"methods": combined, "sequences": seq_reports, "differences": differences,
              "nme_threshold": threshold, "size_bins": {method: {
                  k: {"matches": len(v), **error_stats(v)} for (m,k),v in size_errors.items() if m == method
              } for method in METHODS}}
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def render_evaluation(path, video_paths, views):
    key, paths = video_paths
    writer = None
    try:
        for frame in image_frames(key, {fid: paths[fid] for fid in views}):
            gt, overlays = views[frame.frame_id]
            sides = []
            for method, (predictions, pairs) in zip(METHODS, overlays, strict=True):
                canvas = draw(frame.image, [], predictions, f"EVALUATION  {key.sequence_id} {frame.frame_id}  {method}")
                for point in (p for pair in gt for p in pair):
                    cv2.drawMarker(canvas, point, (255, 255, 0), cv2.MARKER_CROSS, 9, 1)
                for i, j, nme in pairs:
                    for pred, ref in zip(sorted(eyes(predictions[i])), sorted(gt[j]), strict=True):
                        cv2.line(canvas, tuple(map(round, pred)), ref, (255, 255, 0), 1)
                    x, y = map(round, gt[j][0])
                    cv2.putText(canvas, f"NME {nme:.3f}", (x, max(30, y-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 0), 1)
                cv2.putText(canvas, f"Eye matches {len(pairs)}/{len(gt)}", (5, canvas.shape[0]-9),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 0), 1)
                sides.append(canvas)
            view = np.hstack(sides)
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, view.shape[1::-1])
                if not writer.isOpened():
                    raise OSError(f"Cannot write {path}")
            writer.write(view)
    finally:
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--frames-root", type=Path)
    parser.add_argument("--video-sequence")
    parser.add_argument("--video-limit", type=positive_int, default=45)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("Expected threshold in (0,1)")
    directories = [p.parent for p in sorted(args.predictions.rglob("predictions.jsonl"))]
    if not directories:
        parser.error("No predictions available")
    video = None
    if args.video_sequence:
        if not args.frames_root:
            parser.error("--video-sequence requires --frames-root")
        video = next(((k,v) for k,v in discover_chokepoint(args.frames_root).items()
                      if k.sequence_id == args.video_sequence), None)
        if video is None:
            parser.error("Video sequence unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    report = evaluate(directories, json.loads(args.annotations.read_text(encoding="utf-8")), args.threshold,
                      args.output, video, args.video_limit)
    print(json.dumps(report["methods"], indent=2))


if __name__ == "__main__":
    main()
