"""Parse and audit the ChokePoint eye-location XML independently of inference."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .frame_sources import chokepoint_key, discover_chokepoint


def parse_xml(path: Path, images: dict[str, Path] | None = None) -> dict:
    key = chokepoint_key(path.stem)
    report = {
        **asdict(key), "xml_path": str(path), "frames": {},
        "annotations": [], "issues": [],
    }
    frames, rows, issues = (report[name] for name in ("frames", "annotations", "issues"))
    counts = Counter()
    report["counts"] = counts

    def issue(code, frame_id=None, person_id=None, detail=None):
        issues.append(dict(code=code, frame_id=frame_id, person_id=person_id, detail=detail))
        counts[code] += 1

    try:
        root = ET.parse(path).getroot()
        if root.tag != "dataset" or root.get("name") != path.stem:
            raise ValueError(f"Expected dataset name={path.stem!r}")
    except (ET.ParseError, OSError, ValueError) as exc:
        issue("invalid_xml", detail=str(exc))
        return report

    seen_people = set()
    frames_with_elements = set()
    for frame in root:
        number = frame.get("number")
        if frame.tag != "frame" or not number or not re.fullmatch(r"[0-9]+", number):
            issue("invalid_frame", number)
            counts["invalid_annotations"] += len(frame.findall("person"))
            continue
        deleted = frame.get("deleted") == "true"
        if number in frames:
            issue("duplicate_frame", number)
        else:
            image_path = images.get(number) if images is not None else None
            if image_path:
                status = "matched"
            elif deleted:
                status = "deleted"
            else:
                status = "unchecked" if images is None else "missing"
            frames[number] = {
                "image_path": str(image_path) if image_path else None,
                "image_status": status,
                "attributes": dict(frame.attrib),
            }
            if deleted:
                counts["deleted_frames"] += 1
                if image_path:
                    issue("deleted_frame_with_image", number)
            elif status == "missing":
                issue("missing_image", number)

        if len(frame):
            frames_with_elements.add(number)
        for person in frame:
            person_id = person.get("id")
            try:
                if person.tag != "person" or not person_id or not person_id.strip() or deleted:
                    raise ValueError("Invalid person element or deleted frame")
                coords = {}
                for tag, prefix in (("leftEye", "left_eye"), ("rightEye", "right_eye")):
                    eyes = person.findall(tag)
                    if len(eyes) != 1:
                        raise ValueError(f"Expected one {tag}")
                    for axis in ("x", "y"):
                        value = eyes[0].get(axis)
                        if value is None or not re.fullmatch(r"[0-9]+", value):
                            raise ValueError(f"Invalid {tag}/{axis}")
                        coords[f"{prefix}_{axis}"] = int(value)
            except ValueError as exc:
                issue("invalid_annotation", number, person_id, str(exc))
                counts["invalid_annotations"] += 1
                continue
            if (number, person_id) in seen_people:
                issue("duplicate_annotation", number, person_id)
                counts["invalid_annotations"] += 1
                continue
            seen_people.add((number, person_id))
            rows.append({
                **asdict(key), "frame_id": number, "person_id": person_id,
                "image_path": frames[number]["image_path"],
                "image_status": frames[number]["image_status"],
                **coords,
            })

    counts["frames"] = len(frames)
    counts["frames_without_face_labels"] = sum(
        number not in frames_with_elements and frame["attributes"].get("deleted") != "true"
        for number, frame in frames.items()
    )
    counts["valid_annotations"] = len(rows)
    if images is not None:
        for number in images.keys() - frames.keys():
            issue("image_without_xml_frame", number)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-root", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--session", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")
    streams = discover_chokepoint(args.images) if args.images else {}
    files = []
    seen = set()
    for path in sorted(args.xml_root.rglob("*.xml")):
        try:
            key = chokepoint_key(path.stem)
        except ValueError:
            continue
        if args.session and key.session_id not in args.session:
            continue
        if key in seen:
            parser.error(f"Duplicate XML sequence: {key.sequence_id}")
        seen.add(key)
        files.append(parse_xml(path, streams.get(key, {}) if args.images else None))
    if not files:
        parser.error(f"No matching ChokePoint XML under {args.xml_root}")
    ids = {}
    for report in files:
        ids.setdefault(report["session_id"], set()).update(
            row["person_id"] for row in report["annotations"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"sequences": files, "subjects_by_session": {
            session: sorted(subjects) for session, subjects in ids.items()
        }}, output, ensure_ascii=False)
    for report in files:
        print(report["sequence_id"], dict(report["counts"]))
    for session, subjects in ids.items():
        print(session, len(subjects), "subjects")
    print("Subjects shared by all selected sessions:", len(set.intersection(*ids.values())))


if __name__ == "__main__":
    main()
