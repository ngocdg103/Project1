"""Frame readers for image sequences, video files and cameras."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class StreamKey:
    dataset_name: str
    session_id: str | None
    sequence_id: str
    camera_id: str | None


@dataclass(frozen=True)
class FrameData:
    stream: StreamKey
    frame_id: str
    image: np.ndarray | None
    image_path: Path | None = None
    timestamp: float | None = None


CHOKEPOINT_NAME = re.compile(
    r"(?P<session>P[12][EL]_S[0-9]+)_(?P<camera>C[0-9]+)(?:[._][0-9]+)?"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def chokepoint_key(name: str) -> StreamKey:
    match = CHOKEPOINT_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Unrecognized ChokePoint sequence name: {name}")
    return StreamKey("ChokePoint", match["session"], name, match["camera"])


def discover_chokepoint(root: Path) -> dict[StreamKey, dict[str, Path]]:
    """Index numeric frame names under the nearest named camera sequence."""
    if not root.is_dir():
        raise ValueError(f"Image directory not found: {root}")
    root = root.resolve()
    streams: dict[StreamKey, dict[str, Path]] = {}
    directories: dict[StreamKey, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        parent = path.parent
        while parent != root.parent and not CHOKEPOINT_NAME.fullmatch(parent.name):
            parent = parent.parent
        if parent == root.parent:
            continue
        key = chokepoint_key(parent.name)
        if not re.fullmatch(r"[0-9]+", path.stem):
            raise ValueError(f"Unrecognized frame filename: {path}")
        if directories.setdefault(key, parent) != parent:
            raise ValueError(f"Multiple directories for {key.sequence_id}: {parent}")
        frames = streams.setdefault(key, {})
        if path.stem in frames:
            raise ValueError(f"Duplicate frame {path.stem}: {frames[path.stem]}, {path}")
        frames[path.stem] = path
    for key, frames in streams.items():
        ordered = sorted(frames, key=int)
        if len({int(frame_id) for frame_id in ordered}) != len(ordered):
            raise ValueError(f"Duplicate numeric frame IDs in {key.sequence_id}")
        streams[key] = {frame_id: frames[frame_id] for frame_id in ordered}
    return streams


def image_frames(key: StreamKey, paths: dict[str, Path]) -> Iterator[FrameData]:
    for frame_id, path in paths.items():
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            image = None
        yield FrameData(key, frame_id, image, path)


class VideoSource:
    """Expose native playback FPS and one-based frame IDs for video inputs."""

    def __init__(self, source: str | int, key: StreamKey):
        self.source = source
        self.key = key

    def __enter__(self):
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"Cannot open video or camera: {self.source}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.size = (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        return self

    def __exit__(self, *_):
        self.capture.release()

    def __iter__(self) -> Iterator[FrameData]:
        frame_id = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                break
            yield FrameData(
                self.key, str(frame_id + 1), image,
                timestamp=frame_id / self.fps if self.fps > 0 else None,
            )
            frame_id += 1
