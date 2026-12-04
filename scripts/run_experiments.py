from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_sample_data import generate_dataset
from src.core.otsu import otsu_segment
from src.pipeline.metrics import evaluate_against_ground_truth
from src.pipeline.segmentation_pipeline import PipelineConfig, run_pipeline

RAW_DIR = PROJECT_ROOT / "data" / "raw"
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TAB_DIR = PROJECT_ROOT / "outputs" / "tables"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


def _recommended_otsu_config(image_name: str, invert: bool) -> PipelineConfig:
    if "salt_pepper" in image_name:
        return PipelineConfig(
            filter_type="median",
            filter_kernel=3,
            threshold_method="otsu",
            invert=invert,
            morph_op="opening_closing",
            morph_kernel=3,
        )
    if "gaussian" in image_name:
        return PipelineConfig(
            filter_type="gaussian",
            filter_kernel=5,
            gaussian_sigma=1.2,
            threshold_method="otsu",
            invert=invert,
            morph_op="opening_closing",
            morph_kernel=3,
        )
    return PipelineConfig(
        filter_type="gaussian",
        filter_kernel=3,
        gaussian_sigma=0.8,
        threshold_method="otsu",
        invert=invert,
        morph_op="opening_closing",
        morph_kernel=3,
    )


def run_all_experiments() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    if not list(RAW_DIR.glob("*.png")):
        generate_dataset(seed=42)

    image_paths = sorted(RAW_DIR.glob("*.png"))
    comparison_rows = []
    opencv_rows = []
    cached_outputs = {}

    for path in image_paths:
        name = path.stem
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(GT_DIR / f"{name}_gt.png"), cv2.IMREAD_GRAYSCALE)
        invert = "document" in name

        methods = {
            "Manual_127": PipelineConfig(threshold_method="manual", manual_threshold=127, invert=invert),
            "Mean_Image": PipelineConfig(threshold_method="mean_intensity", invert=invert),
            "Percentile_65": PipelineConfig(threshold_method="percentile", percentile=65.0, invert=invert),
            "Otsu_Raw": PipelineConfig(threshold_method="otsu", invert=invert),
            "Otsu_Full": _recommended_otsu_config(name, invert),
        }

        cached_outputs[name] = {"img": img, "gt": gt, "invert": invert, "results": {}}
        for m_name, cfg in methods.items():
            out = run_pipeline(img, cfg)
            metrics = evaluate_against_ground_truth(out.binary_final, gt)
            cached_outputs[name]["results"][m_name] = out
            comparison_rows.append({
                "Image": name,
                "Method": m_name,
                "Threshold": out.threshold,
                "Separability_Eta": round(out.otsu_result.separability, 4),
                "IoU": round(metrics.iou, 4),
                "Dice": round(metrics.dice, 4),
                "Accuracy_Pct": round(metrics.accuracy * 100.0, 2),
                "Precision": round(metrics.precision, 4),
                "Recall": round(metrics.recall, 4),
                "Components": out.components_final,
                "Runtime_ms": round(out.elapsed_ms, 2),
            })

        # Đối chiếu 1-1 thuật toán Otsu tự cài đặt với OpenCV trên cùng ảnh xám
        t0 = time.perf_counter()
        custom_bin, custom_res = otsu_segment(img, invert=invert, tie_breaking="first")
        custom_ms = (time.perf_counter() - t0) * 1000.0

        flag = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        t1 = time.perf_counter()
        cv_t, cv_bin = cv2.threshold(img, 0, 255, flag)
        cv_ms = (time.perf_counter() - t1) * 1000.0

        mismatch_px = int(np.sum(custom_bin != cv_bin))
        opencv_rows.append({
            "Image": name,
            "Custom_Otsu_T": custom_res.threshold,
            "OpenCV_Otsu_T": int(cv_t),
            "Threshold_Diff": abs(custom_res.threshold - int(cv_t)),
            "Mismatch_Pixels": mismatch_px,
            "Mismatch_Pct": round((mismatch_px / img.size) * 100.0, 6),
            "Custom_ms": round(custom_ms, 2),
            "OpenCV_ms": round(cv_ms, 2),
        })

    # Khảo sát tác động của lọc nhiễu & hình thái học (Ablation Study)
    ablation_rows = []
    for noisy_name in ("02_cells_gaussian_noise", "03_parts_salt_pepper"):
        img = cached_outputs[noisy_name]["img"]
        gt = cached_outputs[noisy_name]["gt"]
        ablation_cfgs = {
            "1. Otsu gốc": PipelineConfig(threshold_method="otsu"),
            "2. Mean + Otsu": PipelineConfig(filter_type="mean", filter_kernel=3, threshold_method="otsu"),
            "3. Median + Otsu": PipelineConfig(filter_type="median", filter_kernel=3, threshold_method="otsu"),
            "4. Gaussian + Otsu": PipelineConfig(
                filter_type="gaussian", filter_kernel=5, gaussian_sigma=1.2, threshold_method="otsu"
            ),
            "5. Lọc tối ưu + Otsu + Hình thái": _recommended_otsu_config(noisy_name, invert=False),
        }
        for stage_label, cfg in ablation_cfgs.items():
            out = run_pipeline(img, cfg)
            m = evaluate_against_ground_truth(out.binary_final, gt)
            ablation_rows.append({
                "Image": noisy_name,
                "Stage": stage_label,
                "Threshold": out.threshold,
                "IoU": round(m.iou, 4),
                "Dice": round(m.dice, 4),
                "Accuracy_Pct": round(m.accuracy * 100.0, 2),
                "Components": out.components_final,
                "Runtime_ms": round(out.elapsed_ms, 2),
            })

    df_comp = pd.DataFrame(comparison_rows)
    df_ablation = pd.DataFrame(ablation_rows)
    df_opencv = pd.DataFrame(opencv_rows)

    df_comp.to_csv(TAB_DIR / "method_comparison.csv", index=False, encoding="utf-8-sig")
    df_ablation.to_csv(TAB_DIR / "ablation_study.csv", index=False, encoding="utf-8-sig")
    df_opencv.to_csv(TAB_DIR / "opencv_verification.csv", index=False, encoding="utf-8-sig")

    _export_fig1_histogram_variance(cached_outputs)
    _export_fig2_pipeline_stages(cached_outputs["03_parts_salt_pepper"])
    _export_fig3_methods_visual(cached_outputs)
    _export_fig4_iou_bar(df_comp)
    _export_fig5_ablation_bar(df_ablation)

    print("Hoàn tất thực nghiệm. Bảng số liệu và biểu đồ 300 DPI đã lưu tại outputs/.")


def _export_fig1_histogram_variance(cached: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    targets = [
        ("01_coins_bimodal", "Ảnh hai đỉnh rõ nét (01_coins_bimodal)"),
        ("04_low_contrast_dark", "Ảnh thiếu sáng tương phản thấp (04_low_contrast_dark)"),
    ]
    levels = np.arange(256)
    for ax, (key, title) in zip(axes, targets):
        out = cached[key]["results"]["Otsu_Raw"]
        ax.bar(levels, out.otsu_result.histogram, width=1.0, color="#4C78A8", alpha=0.65, label="Histogram h(i)")
        ax.set_xlabel("Mức xám (0 - 255)")
        ax.set_ylabel("Số điểm ảnh", color="#2B4C7E")
        ax.set_xlim(0, 255)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax2 = ax.twinx()
        ax2.plot(levels, out.otsu_result.between_variances, color="#C0392B", lw=1.6, label=r"σ_B²(t)")
        ax2.set_ylabel(r"Phương sai σ_B²(t)", color="#C0392B")
        ax.axvline(out.threshold, color="#1E8449", lw=1.8, label=f"Otsu T*={out.threshold}")
        ax.axvline(127, color="#D68910", ls="--", lw=1.3, label="Thủ công T=127")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_01_otsu_histogram_variance.png", dpi=300)
    plt.close(fig)


def _export_fig2_pipeline_stages(entry: dict) -> None:
    out = entry["results"]["Otsu_Full"]
    stages = [
        (entry["img"], "Ảnh gốc (Nhiễu 8%)"),
        (out.denoised, "Sau lọc trung vị 3x3"),
        (out.binary_raw, f"Ngưỡng Otsu (T*={out.threshold})"),
        (out.binary_final, "Sau Mở -> Đóng 3x3"),
        (entry["gt"], "Nhãn chuẩn (GT)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.9), dpi=300)
    for ax, (im, title) in zip(axes, stages):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_02_pipeline_stages.png", dpi=300)
    plt.close(fig)


def _export_fig3_methods_visual(cached: dict) -> None:
    selected = [
        ("02_cells_gaussian_noise", "Nhiễu Gaussian"),
        ("04_low_contrast_dark", "Thiếu sáng"),
        ("05_bright_overexposed", "Thừa sáng"),
    ]
    cols_spec = [
        ("img", "Ảnh gốc"),
        ("Manual_127", "Thủ công (T=127)"),
        ("Mean_Image", "Ngưỡng TB ảnh"),
        ("Otsu_Raw", "Otsu cơ bản"),
        ("Otsu_Full", "Otsu hoàn chỉnh"),
    ]
    fig, axes = plt.subplots(len(selected), len(cols_spec), figsize=(12.0, 7.2), dpi=300)
    for r_idx, (key, row_label) in enumerate(selected):
        for c_idx, (col_key, col_title) in enumerate(cols_spec):
            ax = axes[r_idx, c_idx]
            if col_key == "img":
                ax.imshow(cached[key]["img"], cmap="gray", vmin=0, vmax=255)
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold")
            else:
                res = cached[key]["results"][col_key]
                ax.imshow(res.binary_final, cmap="gray", vmin=0, vmax=255)
                ax.set_xlabel(f"T={res.threshold}", fontsize=8.5)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_03_methods_visual_comparison.png", dpi=300)
    plt.close(fig)


def _export_fig4_iou_bar(df_comp: pd.DataFrame) -> None:
    means = df_comp.groupby("Method")["IoU"].mean().sort_values(ascending=True)
    label_map = {
        "Manual_127": "Thủ công (T=127)",
        "Mean_Image": "Ngưỡng trung bình ảnh",
        "Percentile_65": "Ngưỡng phân vị (65%)",
        "Otsu_Raw": "Otsu cơ bản",
        "Otsu_Full": "Otsu hoàn chỉnh (Đề xuất)",
    }
    labels = [label_map.get(k, k) for k in means.index]
    colors = ["#95A5A6", "#7F8C8D", "#5DADE2", "#2E86C1", "#1E8449"]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=300)
    bars = ax.barh(labels, means.values, color=colors, height=0.58)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Chỉ số IoU trung bình trên 6 ảnh kiểm thử")
    ax.set_title("So sánh độ chính xác phân đoạn (IoU) giữa các phương pháp")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, means.values):
        ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_04_iou_comparison_bar.png", dpi=300)
    plt.close(fig)


def _export_fig5_ablation_bar(df_ablation: pd.DataFrame) -> None:
    sub = df_ablation[df_ablation["Image"] == "03_parts_salt_pepper"].copy()
    short_labels = ["Otsu gốc", "Mean+Otsu", "Median+Otsu", "Gauss+Otsu", "Đề xuất"]
    x = np.arange(len(short_labels))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)
    b1 = axes[0].bar(x, sub["IoU"].values, color=["#B0BEC5", "#78909C", "#42A5F5", "#5C6BC0", "#2E7D32"], width=0.55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, rotation=15)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Chỉ số IoU")
    axes[0].set_title("Cải thiện IoU trên ảnh nhiễu muối tiêu 8%")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b1, sub["IoU"].values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", fontsize=8.5)

    b2 = axes[1].bar(x, sub["Components"].values, color=["#E57373", "#FFB74D", "#64B5F6", "#9575CD", "#2E7D32"], width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, rotation=15)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Số vùng liên thông (thang log)")
    axes[1].set_title("Giảm đốm nhiễu rời rạc (chuẩn = 4 vật thể)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b2, sub["Components"].values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{int(val)}", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_05_ablation_noise_components.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    run_all_experiments()
