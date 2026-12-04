from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.histogram import compute_histogram, compute_probability_distribution


@dataclass(frozen=True)
class OtsuResult:
    """Kết quả tính ngưỡng tự động Otsu và các đại lượng thống kê đi kèm."""

    threshold: int
    max_between_variance: float
    total_variance: float
    separability: float
    between_variances: np.ndarray
    histogram: np.ndarray
    probabilities: np.ndarray


def compute_otsu_threshold(
    gray_image: np.ndarray, tie_breaking: str = "midpoint"
) -> OtsuResult:
    """Tìm ngưỡng tối ưu t* bằng cách cực đại hóa phương sai giữa hai lớp sigma_B^2(t)."""
    hist = compute_histogram(gray_image)
    prob = compute_probability_distribution(hist)
    intensities = np.arange(256, dtype=np.float64)

    # Trọng số tích lũy lớp nền C0=[0..t] và lớp đối tượng C1=[t+1..255]
    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0

    # Kỳ vọng tích lũy và mức xám trung bình toàn ảnh
    mu_cumulative = np.cumsum(intensities * prob)
    mu_total = float(mu_cumulative[-1])
    total_variance = float(np.sum(((intensities - mu_total) ** 2) * prob))

    between_variances = np.zeros(256, dtype=np.float64)
    valid = (omega_0 > 0.0) & (omega_1 > 0.0)

    mu_0 = np.zeros(256, dtype=np.float64)
    mu_1 = np.zeros(256, dtype=np.float64)
    mu_0[valid] = mu_cumulative[valid] / omega_0[valid]
    mu_1[valid] = (mu_total - mu_cumulative[valid]) / omega_1[valid]

    # Công thức cốt lõi Otsu: sigma_B^2(t) = omega_0 * omega_1 * (mu_0 - mu_1)^2
    between_variances[valid] = (
        omega_0[valid] * omega_1[valid] * ((mu_0[valid] - mu_1[valid]) ** 2)
    )

    max_var = float(np.max(between_variances))
    if max_var <= 0.0 or total_variance <= 0.0:
        # Trường hợp biên: ảnh đồng nhất chỉ chứa một mức xám duy nhất
        return OtsuResult(
            threshold=0,
            max_between_variance=0.0,
            total_variance=total_variance,
            separability=0.0,
            between_variances=between_variances,
            histogram=hist,
            probabilities=prob,
        )

    best_indices = np.flatnonzero(
        np.isclose(between_variances, max_var, rtol=0.0, atol=1e-12)
    )
    if tie_breaking == "first":
        optimal_threshold = int(best_indices[0])
    elif tie_breaking == "midpoint":
        # Chọn điểm giữa dải cực đại để tối ưu lề an toàn giữa hai lớp
        optimal_threshold = int(np.floor((best_indices[0] + best_indices[-1]) / 2.0))
    else:
        raise ValueError("tie_breaking chỉ chấp nhận 'midpoint' hoặc 'first'.")

    separability = float(max_var / total_variance)

    return OtsuResult(
        threshold=optimal_threshold,
        max_between_variance=max_var,
        total_variance=total_variance,
        separability=separability,
        between_variances=between_variances,
        histogram=hist,
        probabilities=prob,
    )


def apply_threshold(
    gray_image: np.ndarray, threshold: int, invert: bool = False
) -> np.ndarray:
    """Phân ngưỡng nhị phân ảnh xám về hai giá trị 0 (nền) và 255 (đối tượng)."""
    if gray_image.ndim != 2:
        raise ValueError("Yêu cầu đầu vào là ảnh xám 2 chiều.")
    if invert:
        return np.where(gray_image <= threshold, 255, 0).astype(np.uint8)
    return np.where(gray_image > threshold, 255, 0).astype(np.uint8)


def otsu_segment(
    gray_image: np.ndarray, invert: bool = False, tie_breaking: str = "midpoint"
) -> tuple[np.ndarray, OtsuResult]:
    """Thực hiện tìm ngưỡng Otsu và tạo mặt nạ phân đoạn nhị phân."""
    result = compute_otsu_threshold(gray_image, tie_breaking=tie_breaking)
    binary_mask = apply_threshold(gray_image, result.threshold, invert=invert)
    return binary_mask, result
