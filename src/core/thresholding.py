from __future__ import annotations

import numpy as np

from src.core.otsu import apply_threshold


def manual_threshold(
    gray_image: np.ndarray, threshold: int = 127, invert: bool = False
) -> tuple[np.ndarray, int]:
    """Phân đoạn bằng ngưỡng thủ công cố định."""
    t = int(np.clip(threshold, 0, 255))
    return apply_threshold(gray_image, t, invert=invert), t


def mean_intensity_threshold(
    gray_image: np.ndarray, offset: float = 0.0, invert: bool = False
) -> tuple[np.ndarray, int]:
    """Ngưỡng thay đổi theo cấu hình ảnh dựa trên mức xám trung bình toàn ảnh."""
    t = int(np.clip(np.rint(float(np.mean(gray_image)) + offset), 0, 255))
    return apply_threshold(gray_image, t, invert=invert), t


def percentile_threshold(
    gray_image: np.ndarray, percentile: float = 65.0, invert: bool = False
) -> tuple[np.ndarray, int]:
    """Ngưỡng thay đổi theo cấu hình ảnh dựa trên phân vị cường độ sáng."""
    q = float(np.clip(percentile, 0.0, 100.0))
    t = int(np.clip(np.rint(float(np.percentile(gray_image, q))), 0, 255))
    return apply_threshold(gray_image, t, invert=invert), t


def iterative_isodata_threshold(
    gray_image: np.ndarray, max_iter: int = 100, tol: float = 0.5, invert: bool = False
) -> tuple[np.ndarray, int]:
    """Ngưỡng lặp Ridler-Calvard (IsoData) tự cập nhật theo trung bình hai lớp."""
    t = float(np.mean(gray_image))
    for _ in range(max_iter):
        low = gray_image[gray_image <= t]
        high = gray_image[gray_image > t]
        if low.size == 0 or high.size == 0:
            break
        t_new = 0.5 * (float(np.mean(low)) + float(np.mean(high)))
        if abs(t_new - t) < tol:
            t = t_new
            break
        t = t_new

    threshold = int(np.clip(np.rint(t), 0, 255))
    return apply_threshold(gray_image, threshold, invert=invert), threshold
