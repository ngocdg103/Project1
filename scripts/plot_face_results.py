"""Create descriptive Task 03 plots and counts from saved inference/evaluation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline.face_evaluation import METHODS, read_rows


LABELS = ("A · Person crop", "B · Full frame")
COLORS = ("#277075", "#c2653b")
STAGES = (("face_a", "quality_person_crop", "alignment_person_crop"),
          ("face_b", "quality_full_frame", "alignment_full_frame"))


def analyze(predictions, evaluation, output):
    directories = [p.parent for p in sorted(predictions.rglob("predictions.jsonl"))]
    summaries = [json.loads((p/"summary.json").read_text()) for p in directories]
    if not summaries or len({s["sequence_id"] for s in summaries}) != len(summaries):
        raise ValueError("Need unique, completed inference sequences")
    eval_report = json.loads((evaluation/"evaluation.json").read_text())
    matches = read_rows(evaluation/"matches.jsonl")
    rows = [row for p in directories for row in read_rows(p/"predictions.jsonl")]
    method_rows = {m: [r for r in rows if r["detection_source"] == m] for m in METHODS}
    cameras = sorted({s["camera_id"] for s in summaries})
    camera_counts = {m: {c: Counter(r["quality_status"] for r in method_rows[m] if r["camera_id"] == c)
                         for c in cameras} for m in METHODS}
    reasons = {m: Counter(r for row in method_rows[m] for r in row["rejection_reasons"]) for m in METHODS}
    output.mkdir(parents=True, exist_ok=False)
    seconds = Counter()
    for summary in summaries:
        seconds.update(summary["stages_seconds"])
    frames = sum(s["frames"] - s["errors"] for s in summaries)
    per_method = {}
    for method, stage in zip(METHODS, STAGES, strict=True):
        data = method_rows[method]
        states = Counter(r["quality_status"] for r in data)
        per_method[method] = {
            "faces": len(data), "status": states,
            "qualified_fraction": states["QUALIFIED"]/len(data) if data else None,
            "aligned": sum(r["aligned"] for r in data), "reason_counts": reasons[method],
            "aligned_size_bins": Counter(
                "48–63" if min(r["face_width"],r["face_height"]) < 64 else "64+"
                for r in data if r["aligned"]
            ),
            "pipeline_seconds": sum(seconds[s] for s in stage) + (seconds["person"] if method == METHODS[0] else 0),
        }
    per_frame = {}
    crop_sizes = defaultdict(list)
    for directory in directories:
        for frame in read_rows(directory/"frames.jsonl"):
            if frame["status"] == "ok":
                per_frame[frame["sequence_id"], frame["frame_id"]] = frame
    for row in method_rows["person_crop"]:
        crop_sizes[row["camera_id"]].append(min(row["person_crop_size"]))
    missed_people = [m for m in matches if m["method"] == METHODS[1]
                     and per_frame[m["sequence_id"], m["frame_id"]]["person_count"] == 0]
    stats = {
        "frames": frames, "summaries": summaries, "methods": per_method, "cameras": camera_counts,
        "stages_seconds": seconds, "full_matches_without_person": len(missed_people),
        "full_matches_without_person_examples": missed_people[:5],
        "median_short_person_crop_side": {k: float(np.median(v)) for k,v in crop_sizes.items()},
    }
    (output/"statistics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), layout="constrained")
    a = axes.ravel()
    x = np.arange(len(cameras))
    for j, (m, label, color) in enumerate(zip(METHODS,LABELS,COLORS,strict=True)):
        a[0].bar(x + (j-.5)*.34, [sum(camera_counts[m][c].values()) for c in cameras], .34, label=label, color=color)
    a[0].set(xticks=x, xticklabels=cameras, title="Face detections by camera", ylabel="Detections")
    a[0].legend(fontsize=8)
    ticks = [f"{camera}\n{prefix}" for camera in cameras for prefix in ("A","B")]
    bottom = np.zeros(len(ticks))
    for status, color in (("QUALIFIED","#447855"),("REJECTED","#b55d41"),("AMBIGUOUS","#bf9037")):
        values = [camera_counts[m][c][status]/max(sum(camera_counts[m][c].values()),1)*100
                  for c in cameras for m in METHODS]
        a[1].bar(ticks, values, bottom=bottom, color=color, label=status)
        bottom += values
    a[1].set(title="Quality decisions by camera", ylabel="% of detections", ylim=(0,100))
    a[1].legend(fontsize=8)
    for idx, title, xlabel, get in (
        (2, "Face size", "Short side (source pixels)", lambda r: min(r["face_width"],r["face_height"])),
        (3, "Sharpness", "log10(1 + variance of Laplacian)", lambda r: np.log10(1+r["blur_score"])),
        (4, "Detector confidence", "SCRFD confidence", lambda r: r["face_confidence"]),
    ):
        values = [[get(r) for r in method_rows[m]] for m in METHODS]
        if any(values):
            bins = np.histogram_bin_edges([v for data in values for v in data], bins=28)
            for data, label, color in zip(values,LABELS,COLORS,strict=True):
                a[idx].hist(data,bins=bins,histtype="step",linewidth=1.8,label=label,color=color)
        a[idx].set(title=title,xlabel=xlabel,ylabel="Detections")
        a[idx].legend(fontsize=8)
    for m, label, color in zip(METHODS,LABELS,COLORS,strict=True):
        a[5].hist([row["nme"] for row in matches if row["method"]==m], bins=np.linspace(0,eval_report["nme_threshold"],26),
                  histtype="step",linewidth=1.8,label=label,color=color)
    a[5].set(title="Eye landmark errors on matched pairs",xlabel="Normalized mean error",ylabel="Pairs")
    a[5].legend(fontsize=8)
    for j,(m,label,color) in enumerate(zip(METHODS,LABELS,COLORS,strict=True)):
        counts = eval_report["methods"][m]
        a[6].bar(np.array([0,1])+(j-.5)*.34,[counts["matched"],counts["missed"]],.34,label=label,color=color)
    a[6].set(xticks=[0,1],xticklabels=["Matched","Missed"],title="Eye annotation coverage",ylabel="Annotations")
    a[6].legend(fontsize=8)
    order = [k for k,_ in (reasons[METHODS[0]]+reasons[METHODS[1]]).most_common()]
    for j,(m,label,color) in enumerate(zip(METHODS,LABELS,COLORS,strict=True)):
        a[7].barh(np.arange(len(order))+(j-.5)*.34,[reasons[m][k] for k in order],.34,label=label,color=color)
    a[7].set(yticks=np.arange(len(order)),yticklabels=[k.replace("_"," ").title() for k in order],title="Rejection reasons",xlabel="Occurrences")
    a[7].tick_params(axis="y",labelsize=8)
    a[7].invert_yaxis()
    a[7].legend(fontsize=8)
    elapsed = sum(s["runtime_seconds"] for s in summaries)
    a[8].barh(["A · Inference","B · Inference","A+B · End-to-end"],
             [frames/seconds["face_a"],frames/seconds["face_b"],frames/elapsed],
             color=[*COLORS,"#696582"])
    a[8].set(title="Processing throughput",xlabel="Frames per second")
    fig.suptitle(f"ChokePoint Task 03 · {frames:,} frames · SCRFD-500M",fontsize=18)
    fig.savefig(output/"face_results.png",dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.predictions, args.evaluation, args.output)


if __name__ == "__main__":
    main()
