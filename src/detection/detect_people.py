import os
from pathlib import Path
import cv2
import pandas as pd

if __package__:
    from .person_detector import PersonDetector
    from ..preprocessing.frame_sources import StreamKey, VideoSource
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.detection.person_detector import PersonDetector
    from src.preprocessing.frame_sources import StreamKey, VideoSource

VIDEO_PATH = "data/evidences/MOT17/MOT17-02-FRCNN.mp4"
OUT_DIR = "results"

CSV_PATH = os.path.join(OUT_DIR, "predictions.csv") #lưu các bounding box YOLO phát hiện được ở từng frame
VIDEO_OUT_PATH = os.path.join(
    OUT_DIR, "detection_visualization.mp4"
)

CONF_THRESHOLD = 0.25

os.makedirs(OUT_DIR, exist_ok=True)


def detect_people():
    detector = PersonDetector(conf=CONF_THRESHOLD)
    source = VideoSource(VIDEO_PATH, StreamKey("MOT17", None, Path(VIDEO_PATH).stem, None))
    records = []
    frame_id = 0
    with source:
        writer = cv2.VideoWriter(
            VIDEO_OUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"),
            source.fps if source.fps > 0 else 30.0, source.size,
        )
        try:
            if not writer.isOpened():
                raise OSError(f"Cannot write video: {VIDEO_OUT_PATH}")
            for frame in source:
                frame_id = int(frame.frame_id)
                result = detector.predict(frame.image)
                for box in result.boxes if result.boxes is not None else ():
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    records.append({
                        "frame_id": frame_id,
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "width": round(x2 - x1, 2),
                        "height": round(y2 - y1, 2),
                        "confidence": round(float(box.conf[0].cpu()), 4),
                    })
                writer.write(result.plot())
                if frame_id % 100 == 0:
                    print("Da xu ly", frame_id, "frames")
        finally:
            writer.release()
    # Luu CSV
    columns = [
        "frame_id", "x1", "y1", "x2", "y2",
        "width", "height", "confidence"
    ]

    df = pd.DataFrame(records, columns=columns)
    df.to_csv(CSV_PATH, index=False)

    print("\nHoan thanh!")
    print("So frame da xu ly:", frame_id)
    print("So bounding box:", len(df))
    print("CSV:", CSV_PATH)
    print("Video ket qua:", VIDEO_OUT_PATH)


if __name__ == "__main__":
    detect_people()
