from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationMetrics:
    """Các chỉ số định lượng đánh giá mặt nạ phân đoạn so với nhãn tham chiếu."""

    iou: float
    dice: float
    accuracy: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int
    tn: int


def evaluate_against_ground_truth(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> SegmentationMetrics:
    """Tính IoU, Dice (F1), Accuracy, Precision, Recall trên mặt nạ nhị phân."""
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Kích thước không khớp: pred={pred_mask.shape}, gt={gt_mask.shape}"
        )

    pred = pred_mask > 0
    gt = gt_mask > 0

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))
    tn = int(np.sum((~pred) & (~gt)))

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    dice_denom = 2 * tp + fp + fn
    dice = float((2 * tp) / dice_denom) if dice_denom > 0 else 1.0
    total = tp + fp + fn + tn
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return SegmentationMetrics(
        iou=iou,
        dice=dice,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def count_connected_components(binary_mask: np.ndarray) -> int:
    """Đếm số thành phần liên thông tiền cảnh (không tính nền 0)."""
    mask_u8 = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(mask_u8, connectivity=8)
    return max(0, int(num_labels) - 1)


def compute_foreground_ratio(binary_mask: np.ndarray) -> float:
    """Tính tỷ lệ phần trăm điểm ảnh thuộc lớp đối tượng."""
    if binary_mask.size == 0:
        return 0.0
    return float(np.mean(binary_mask > 0) * 100.0)


def compute_psnr(reference: np.ndarray, target: np.ndarray) -> float:
    """Tính tỷ số tín hiệu trên nhiễu cực đại PSNR (dB)."""
    if reference.shape != target.shape:
        raise ValueError("Hai ảnh cần có cùng kích thước để tính PSNR.")
    mse = float(np.mean((reference.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / mse))
