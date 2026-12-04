from __future__ import annotations

import numpy as np


def to_grayscale(image: np.ndarray, color_order: str = "BGR") -> np.ndarray:
    """Chuyển ảnh đầu vào sang ảnh xám 8-bit theo chuẩn ITU-R BT.601."""
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")
    if image.ndim == 2:
        return np.clip(np.rint(image), 0, 255).astype(np.uint8)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={image.shape}")

    order = color_order.upper()
    if order == "BGR":
        b, g, r = (image[:, :, i].astype(np.float64) for i in (0, 1, 2))
    elif order == "RGB":
        r, g, b = (image[:, :, i].astype(np.float64) for i in (0, 1, 2))
    else:
        raise ValueError("color_order chỉ chấp nhận 'BGR' hoặc 'RGB'.")

    # Trọng số độ chói chuẩn: Y = 0.299R + 0.587G + 0.114B
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)
