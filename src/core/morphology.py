from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def create_structuring_element(size: int = 3, shape: str = "rect") -> np.ndarray:
    """Khởi tạo phần tử cấu trúc (Structuring Element) dạng hình vuông hoặc chữ thập."""
    if not isinstance(size, int) or size < 3 or size % 2 == 0:
        raise ValueError("Kích thước phần tử cấu trúc phải là số nguyên lẻ >= 3.")

    shape_lower = shape.lower()
    if shape_lower == "rect":
        return np.ones((size, size), dtype=np.uint8)
    if shape_lower == "cross":
        se = np.zeros((size, size), dtype=np.uint8)
        center = size // 2
        se[center, :] = 1
        se[:, center] = 1
        return se
    raise ValueError("shape chỉ chấp nhận 'rect' hoặc 'cross'.")


def _extract_binary_windows(
    binary_image: np.ndarray, kernel: np.ndarray, pad_value: bool
) -> tuple[np.ndarray, np.ndarray]:
    if binary_image.ndim != 2:
        raise ValueError("Phép toán hình thái nhị phân yêu cầu ảnh 2 chiều.")
    binary_bool = binary_image > 0
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(
        binary_bool,
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="constant",
        constant_values=pad_value,
    )
    return sliding_window_view(padded, (kh, kw)), kernel.astype(bool)


def erode(binary_image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Phép Co (Erosion): pixel đầu ra bằng 255 khi toàn bộ phần tử cấu trúc nằm trong đối tượng."""
    windows, mask = _extract_binary_windows(binary_image, kernel, pad_value=True)
    eroded = np.all(windows[..., mask], axis=-1)
    return np.where(eroded, 255, 0).astype(np.uint8)


def dilate(binary_image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Phép Giãn (Dilation): pixel đầu ra bằng 255 khi phần tử cấu trúc giao với đối tượng."""
    windows, mask = _extract_binary_windows(binary_image, kernel, pad_value=False)
    dilated = np.any(windows[..., mask], axis=-1)
    return np.where(dilated, 255, 0).astype(np.uint8)


def opening(binary_image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Phép Mở (Erosion -> Dilation): loại bỏ đốm nhiễu trắng nhỏ ngoài nền."""
    return dilate(erode(binary_image, kernel), kernel)


def closing(binary_image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Phép Đóng (Dilation -> Erosion): lấp lỗ đen nhỏ bên trong đối tượng."""
    return erode(dilate(binary_image, kernel), kernel)
