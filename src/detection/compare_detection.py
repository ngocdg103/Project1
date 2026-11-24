
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

GT_PATH = "data/ground_truth/MOT17/MOT17-02-FRCNN_gt.csv"
PRED_PATH = "results/predictions.csv"
OUTPUT_PATH = "results/evaluation.csv"

IOU_THRESHOLD = 0.5


def load_data():
    gt = pd.read_csv(GT_PATH)
    pred = pd.read_csv(PRED_PATH)

    gt.columns = gt.columns.str.strip() # strip() de xoa khoang trang
    pred.columns = pred.columns.str.strip()

    # chuan hoa 2 file voi nhau
    # Chi lay pedestrian hop le trong GT
    gt = gt[
        (gt["class"] == 1) &
        (gt["conf"] > 0)
    ].copy()

    # GT: x, y, width, height -> x1, y1, x2, y2
    gt["x1"] = gt["bb_left"]
    gt["y1"] = gt["bb_top"]
    gt["x2"] = gt["bb_left"] + gt["bb_width"]
    gt["y2"] = gt["bb_top"] + gt["bb_height"]

    # Prediction CSV can co cac cot:
    # frame_id, x1, y1, x2, y2, ...
    return gt, pred


def calculate_iou(gt_boxes, pred_boxes):
    # truong hop khong co box
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))

    # tinh phan giao nhau cua cac box
    x1 = np.maximum(gt_boxes[:, None, 0], pred_boxes[None, :, 0])
    y1 = np.maximum(gt_boxes[:, None, 1], pred_boxes[None, :, 1])
    x2 = np.minimum(gt_boxes[:, None, 2], pred_boxes[None, :, 2])
    y2 = np.minimum(gt_boxes[:, None, 3], pred_boxes[None, :, 3])

    inter = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    ) # area = w x h --> tinh dien tich phan giao

    area_gt = (
        (gt_boxes[:, 2] - gt_boxes[:, 0]) *
        (gt_boxes[:, 3] - gt_boxes[:, 1])
    )
    area_pred = (
        (pred_boxes[:, 2] - pred_boxes[:, 0]) *
        (pred_boxes[:, 3] - pred_boxes[:, 1])
    )

    union = area_gt[:, None] + area_pred[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def count_matches(gt_boxes, pred_boxes): # dem so box yolo khop voi gt
    iou = calculate_iou(gt_boxes, pred_boxes)

    if iou.size == 0:
        return 0

    # Ghép box mot-mot, chi chap nhan IoU dat nguong
    cost = np.where(iou >= IOU_THRESHOLD, 1 - iou, 1e6)
    # iou dat nguong 0.5 --> chi phi bang 1-iou --> iou cang cao chi phi cang thap
    gt_idx, pred_idx = linear_sum_assignment(cost)

    return sum(
        iou[g, p] >= IOU_THRESHOLD
        for g, p in zip(gt_idx, pred_idx)
    ) #tp chinh la so cap hop le trong tat ca nhung cap da ghep


def main():
    gt, pred = load_data()

    gt["frame"] = gt["frame"].astype(int)
    pred["frame_id"] = pred["frame_id"].astype(int)

    tp_total = 0
    fp_total = 0
    fn_total = 0

    # Danh sach frame can danh gia, ke ca frame khong co prediction
    all_frames = sorted(
        set(gt["frame"].unique()) |
        set(pred["frame_id"].unique())
    )

    for frame in all_frames:
        gt_frame = gt[gt["frame"] == frame]
        pred_frame = pred[pred["frame_id"] == frame]

        gt_boxes = gt_frame[
            ["x1", "y1", "x2", "y2"]
        ].to_numpy(dtype=float)

        pred_boxes = pred_frame[
            ["x1", "y1", "x2", "y2"]
        ].to_numpy(dtype=float)

        tp = count_matches(gt_boxes, pred_boxes)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp

        tp_total += tp
        fp_total += fp
        fn_total += fn

    precision = (
        tp_total / (tp_total + fp_total)
        if tp_total + fp_total else 0
    )
    recall = (
        tp_total / (tp_total + fn_total)
        if tp_total + fn_total else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    result = pd.DataFrame([{
        "TP": tp_total,
        "FP": fp_total,
        "FN": fn_total,
        "Precision": precision,
        "Recall": recall,
        "F1_score": f1,
        "IoU_threshold": IOU_THRESHOLD
    }])

    result.to_csv(OUTPUT_PATH, index=False)

    print("\nKET QUA DANH GIA")
    print(result.to_string(index=False))
    print("\nDa luu ket qua:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
