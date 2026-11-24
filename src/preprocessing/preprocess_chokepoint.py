"""Convert ChokePoint camera image sequences to unannotated MP4s."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .frame_sources import discover_chokepoint, image_frames


def convert_sequence(key, paths, output, fps):
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Playback FPS must be positive and finite")
    if not paths:
        raise ValueError(f"No images in {key.sequence_id}")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / key.sequence_id
    if destination.exists():
        raise FileExistsError(destination)

    with TemporaryDirectory(prefix=".chokepoint-video-", dir=output) as temp:
        staged = Path(temp) / key.sequence_id
        staged.mkdir()
        video_path = staged / f"{key.sequence_id}.mp4"
        writer = None
        size = None
        try:
            with (staged / "frames.csv").open("w", encoding="utf-8", newline="") as index:
                rows = csv.writer(index)
                rows.writerow(["video_frame", "frame_id", "image_path"])
                for position, frame in enumerate(image_frames(key, paths), 1):
                    if frame.image is None:
                        raise ValueError(f"Cannot read source image: {frame.image_path}")
                    width, height = frame.image.shape[1::-1]
                    if writer is None:
                        size = width, height
                        writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (width + width % 2, height + height % 2),
                        )
                        if not writer.isOpened():
                            raise OSError(f"Cannot open MP4 writer: {video_path}")
                    if (width, height) != size:
                        raise ValueError(f"Inconsistent image size: {frame.image_path}")
                    image = frame.image
                    if width % 2 or height % 2:
                        image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
                    writer.write(image)
                    rows.writerow([position, frame.frame_id, frame.image_path])
        finally:
            if writer is not None:
                writer.release()

        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(paths):
                raise OSError(f"MP4 does not contain all {len(paths)} source frames: {video_path}")
        finally:
            capture.release()
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    return destination / video_path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/ChokePoint/images"))
    parser.add_argument("--output", type=Path, default=Path("data/evidences/ChokePoint"))
    parser.add_argument("--session")
    parser.add_argument("--camera")
    parser.add_argument("--sequence")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error("Choose an output directory outside the image source")
    if not isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite")
    streams = {
        key: paths for key, paths in discover_chokepoint(args.root).items()
        if args.session in (None, key.session_id)
        and args.camera in (None, key.camera_id)
        and args.sequence in (None, key.sequence_id)
    }
    if not streams:
        parser.error("No ChokePoint image streams matched the input and filters")
    existing = [key.sequence_id for key in streams if (args.output / key.sequence_id).exists()]
    if existing:
        parser.error(f"Output already exists for {', '.join(existing)}. Choose a new output or filters.")
    for key, paths in streams.items():
        path = convert_sequence(key, paths, args.output, args.fps)
        print(f"{path}: {len(paths)} frames at {args.fps:g} FPS", flush=True)


if __name__ == "__main__":
    main()
