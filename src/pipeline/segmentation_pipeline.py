from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.core.filters import gaussian_filter, mean_filter, median_filter
from src.core.grayscale import to_grayscale
from src.core.morphology import (
    closing,
    create_structuring_element,
    dilate,
    erode,
    opening,
)
from src.core.otsu import OtsuResult, compute_otsu_threshold, otsu_segment
from src.core.thresholding import (
    iterative_isodata_threshold,
    manual_threshold,
    mean_intensity_threshold,
    percentile_threshold,
)
from src.pipeline.metrics import compute_foreground_ratio, count_connected_components


@dataclass(frozen=True)
class PipelineConfig:
    """Cấu hình tham số cho toàn bộ quy trình phân đoạn ảnh."""

    color_order: str = "BGR"
    filter_type: str = "none"          # none | mean | median | gaussian
    filter_kernel: int = 3
    gaussian_sigma: float = 1.0
    threshold_method: str = "otsu"     # otsu | manual | mean_intensity | percentile | iterative
    manual_threshold: int = 127
    mean_offset: float = 0.0
    percentile: float = 65.0
    invert: bool = False
    morph_op: str = "none"             # none | erode | dilate | opening | closing | opening_closing | closing_opening
    morph_kernel: int = 3
    morph_shape: str = "rect"          # rect | cross


@dataclass(frozen=True)
class PipelineOutput:
    """Kết quả trung gian và đầu ra cuối cùng của luồng phân đoạn."""

    gray: np.ndarray
    denoised: np.ndarray
    binary_raw: np.ndarray
    binary_final: np.ndarray
    threshold: int
    otsu_result: OtsuResult
    elapsed_ms: float
    components_raw: int
    components_final: int
    fg_ratio: float


def _apply_denoise(gray: np.ndarray, config: PipelineConfig) -> np.ndarray:
    ftype = config.filter_type.lower()
    if ftype == "none":
        return gray.copy()
    if ftype == "mean":
        return mean_filter(gray, kernel_size=config.filter_kernel)
    if ftype == "median":
        return median_filter(gray, kernel_size=config.filter_kernel)
    if ftype == "gaussian":
        return gaussian_filter(
            gray, kernel_size=config.filter_kernel, sigma=config.gaussian_sigma
        )
    raise ValueError(f"Bộ lọc không hỗ trợ: {config.filter_type}")


def _apply_morphology(binary: np.ndarray, config: PipelineConfig) -> np.ndarray:
    op = config.morph_op.lower()
    if op == "none":
        return binary.copy()
    se = create_structuring_element(size=config.morph_kernel, shape=config.morph_shape)
    if op == "erode":
        return erode(binary, se)
    if op == "dilate":
        return dilate(binary, se)
    if op == "opening":
        return opening(binary, se)
    if op == "closing":
        return closing(binary, se)
    if op == "opening_closing":
        return closing(opening(binary, se), se)
    if op == "closing_opening":
        return opening(closing(binary, se), se)
    raise ValueError(f"Phép toán hình thái không hỗ trợ: {config.morph_op}")


def run_pipeline(image: np.ndarray, config: Optional[PipelineConfig] = None) -> PipelineOutput:
    """Thực thi quy trình: Ảnh xám -> Lọc nhiễu -> Phân ngưỡng -> Hình thái học."""
    cfg = config or PipelineConfig()
    start = time.perf_counter()

    gray = to_grayscale(image, color_order=cfg.color_order)
    denoised = _apply_denoise(gray, cfg)

    # Tính thống kê Otsu trên ảnh sau lọc phục vụ trực quan hóa đường cong phương sai
    otsu_stats = compute_otsu_threshold(denoised)

    method = cfg.threshold_method.lower()
    if method == "otsu":
        binary_raw, otsu_stats = otsu_segment(denoised, invert=cfg.invert)
        used_threshold = otsu_stats.threshold
    elif method == "manual":
        binary_raw, used_threshold = manual_threshold(
            denoised, threshold=cfg.manual_threshold, invert=cfg.invert
        )
    elif method == "mean_intensity":
        binary_raw, used_threshold = mean_intensity_threshold(
            denoised, offset=cfg.mean_offset, invert=cfg.invert
        )
    elif method == "percentile":
        binary_raw, used_threshold = percentile_threshold(
            denoised, percentile=cfg.percentile, invert=cfg.invert
        )
    elif method == "iterative":
        binary_raw, used_threshold = iterative_isodata_threshold(
            denoised, invert=cfg.invert
        )
    else:
        raise ValueError(f"Phương pháp phân ngưỡng không hỗ trợ: {cfg.threshold_method}")

    binary_final = _apply_morphology(binary_raw, cfg)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return PipelineOutput(
        gray=gray,
        denoised=denoised,
        binary_raw=binary_raw,
        binary_final=binary_final,
        threshold=used_threshold,
        otsu_result=otsu_stats,
        elapsed_ms=elapsed_ms,
        components_raw=count_connected_components(binary_raw),
        components_final=count_connected_components(binary_final),
        fg_ratio=compute_foreground_ratio(binary_final),
    )
