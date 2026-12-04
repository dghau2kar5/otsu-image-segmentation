from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_kernel_size(kernel_size: int) -> int:
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Kích thước mặt nạ lọc phải là số nguyên lẻ >= 3.")
    return kernel_size


def _extract_windows(gray_image: np.ndarray, kernel_size: int) -> np.ndarray:
    if gray_image.ndim != 2:
        raise ValueError("Bộ lọc không gian yêu cầu đầu vào là ảnh xám 2 chiều.")
    pad = kernel_size // 2
    # Đệm phản xạ biên để tránh tạo viền tối giả khi trượt mặt nạ
    padded = np.pad(gray_image, ((pad, pad), (pad, pad)), mode="reflect")
    return sliding_window_view(padded, (kernel_size, kernel_size))


def mean_filter(gray_image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Lọc trung bình không gian (Mean filter)."""
    k = _validate_kernel_size(kernel_size)
    windows = _extract_windows(gray_image, k)
    return np.clip(np.rint(np.mean(windows, axis=(-2, -1))), 0, 255).astype(np.uint8)


def median_filter(gray_image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Lọc trung vị phi tuyến (Median filter) khử nhiễu muối tiêu và giữ biên."""
    k = _validate_kernel_size(kernel_size)
    windows = _extract_windows(gray_image, k)
    return np.clip(np.rint(np.median(windows, axis=(-2, -1))), 0, 255).astype(np.uint8)


def create_gaussian_kernel(kernel_size: int = 3, sigma: float = 1.0) -> np.ndarray:
    """Tạo mặt nạ lọc Gaussian 2D chuẩn hóa có tổng trọng số bằng 1."""
    k = _validate_kernel_size(kernel_size)
    if sigma <= 0:
        raise ValueError("Độ lệch chuẩn sigma phải lớn hơn 0.")
    radius = k // 2
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def gaussian_filter(
    gray_image: np.ndarray, kernel_size: int = 3, sigma: float = 1.0
) -> np.ndarray:
    """Lọc làm trơn Gaussian 2D trong miền không gian."""
    k = _validate_kernel_size(kernel_size)
    kernel = create_gaussian_kernel(k, sigma)
    windows = _extract_windows(gray_image, k).astype(np.float64)
    filtered = np.tensordot(windows, kernel, axes=((-2, -1), (0, 1)))
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
