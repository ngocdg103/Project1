"""Inventory and decode the extracted ChokePoint images without running YOLO."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import cv2

from .frame_sources import discover_chokepoint, image_frames


def inventory(root):
    reports = []
    for key, paths in discover_chokepoint(root).items():
        resolutions = Counter()
        suffixes = Counter()
        unreadable = []
        for frame in image_frames(key, paths):
            suffixes[frame.image_path.suffix.lower()] += 1
            if frame.image is None:
                unreadable.append(frame.frame_id)
            else:
                height, width = frame.image.shape[:2]
                resolutions[f"{width}x{height}"] += 1
        ids = list(paths)
        reports.append({
            **asdict(key), "images": len(paths),
            "first_id": ids[0], "last_id": ids[-1],
            "unused_numbers_in_range": int(ids[-1]) - int(ids[0]) + 1 - len(ids),
            "frame_id_lengths": sorted({len(i) for i in ids}),
            "image_formats": dict(suffixes), "resolutions": dict(resolutions),
            "unreadable": unreadable, "source_directory": str(paths[ids[0]].parent),
        })
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = inventory(args.root)
    if not reports:
        parser.error(f"No image streams found in {args.root}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(reports, out, indent=2)
    for report in reports:
        print(report["sequence_id"], report["images"], report["resolutions"],
              "unreadable:", len(report["unreadable"]))


if __name__ == "__main__":
    main()
