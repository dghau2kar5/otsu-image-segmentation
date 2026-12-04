from __future__ import annotations

import numpy as np


def compute_histogram(gray_image: np.ndarray) -> np.ndarray:
    """Tính biểu đồ tần suất h(i) trên 256 mức xám [0..255]."""
    if gray_image.ndim != 2:
        raise ValueError("Yêu cầu đầu vào là ảnh xám 2 chiều.")
    if gray_image.dtype != np.uint8:
        gray_image = np.clip(np.rint(gray_image), 0, 255).astype(np.uint8)
    return np.bincount(gray_image.ravel(), minlength=256).astype(np.int64)


def compute_probability_distribution(histogram: np.ndarray) -> np.ndarray:
    """Chuẩn hóa histogram thành phân bố xác suất p(i) = h(i) / (M * N)."""
    total_pixels = int(np.sum(histogram))
    if total_pixels <= 0:
        raise ValueError("Tổng số điểm ảnh phải lớn hơn 0.")
    return histogram.astype(np.float64) / float(total_pixels)
