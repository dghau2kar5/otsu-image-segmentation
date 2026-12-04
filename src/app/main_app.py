from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.otsu import otsu_segment
from src.pipeline.metrics import evaluate_against_ground_truth
from src.pipeline.segmentation_pipeline import PipelineConfig, run_pipeline

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_GT_DIR = PROJECT_ROOT / "data" / "ground_truth"


def _load_image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def _mask_to_png_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return buf.getvalue()


def _plot_histogram_and_variance(
    histogram: np.ndarray,
    between_variances: np.ndarray,
    otsu_t: int,
    manual_t: int,
):
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    levels = np.arange(256)

    ax1.bar(levels, histogram, width=1.0, color="#4C78A8", alpha=0.65, label="Histogram h(i)")
    ax1.set_xlabel("Mức xám (0 - 255)")
    ax1.set_ylabel("Số lượng điểm ảnh", color="#2B4C7E")
    ax1.tick_params(axis="y", labelcolor="#2B4C7E")
    ax1.set_xlim(0, 255)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(
        levels,
        between_variances,
        color="#D62728",
        linewidth=1.8,
        label=r"Phương sai giữa hai lớp σ_B²(t)",
    )
    ax2.set_ylabel(r"Phương sai σ_B²(t)", color="#B22222")
    ax2.tick_params(axis="y", labelcolor="#B22222")

    ax1.axvline(
        otsu_t,
        color="#1B7837",
        linestyle="-",
        linewidth=2.0,
        label=f"Ngưỡng Otsu tối ưu (T* = {otsu_t})",
    )
    ax1.axvline(
        manual_t,
        color="#E67E22",
        linestyle="--",
        linewidth=1.6,
        label=f"Ngưỡng thủ công (T = {manual_t})",
    )

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=8.5)
    ax1.set_title("Biểu đồ Histogram và đường cong phương sai giữa các lớp Otsu")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Phân đoạn ảnh tự động bằng phương pháp Otsu",
        layout="wide",
    )

    st.markdown("<style>section.main,[data-testid=stMain]{overflow-y:scroll!important;}</style>", unsafe_allow_html=True)
    st.title("Phân đoạn ảnh tự động bằng phương pháp ngưỡng Otsu")
    st.caption(
        "Hệ thống tự cài đặt lõi thuật toán Otsu dựa trên Histogram, kết hợp lọc nhiễu "
        "tiền xử lý, phép toán hình thái hậu xử lý và đối chiếu đa phương pháp phân ngưỡng."
    )

    # Thanh điều khiển tham số bên trái
    st.sidebar.header("1. Nguồn ảnh đầu vào")
    sample_files = sorted(DATA_RAW_DIR.glob("*.png")) if DATA_RAW_DIR.exists() else []
    source_mode = st.sidebar.radio(
        "Chọn nguồn ảnh",
        options=["Bộ ảnh mẫu kiểm thử", "Tải ảnh từ máy tính"],
    )

    image_rgb: np.ndarray | None = None
    gt_mask: np.ndarray | None = None
    image_name = "custom_image"

    if source_mode == "Bộ ảnh mẫu kiểm thử" and sample_files:
        selected_name = st.sidebar.selectbox(
            "Chọn ảnh mẫu",
            options=[p.name for p in sample_files],
        )
        selected_path = DATA_RAW_DIR / selected_name
        image_rgb = _load_image_rgb(selected_path)
        image_name = selected_path.stem
        gt_path = DATA_GT_DIR / f"{selected_path.stem}_gt.png"
        if gt_path.exists():
            gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    else:
        uploaded = st.sidebar.file_uploader(
            "Tải tệp ảnh (PNG, JPG, BMP, TIF)",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )
        if uploaded is not None:
            image_rgb = np.array(Image.open(uploaded).convert("RGB"))
            image_name = Path(uploaded.name).stem

    if image_rgb is None:
        st.info("Vui lòng chọn ảnh mẫu hoặc tải lên một ảnh để bắt đầu phân đoạn.")
        return

    default_invert = "document" in image_name.lower()
    invert_mask = st.sidebar.checkbox(
        "Đảo ngược nền/đối tượng (đối tượng tối trên nền sáng)",
        value=default_invert,
    )

    st.sidebar.header("2. Tiền xử lý lọc nhiễu")
    filter_type = st.sidebar.selectbox(
        "Bộ lọc không gian",
        options=["none", "median", "gaussian", "mean"],
        index=1 if "salt_pepper" in image_name else (2 if "gaussian" in image_name else 0),
        format_func=lambda x: {
            "none": "Không lọc nhiễu",
            "median": "Lọc trung vị (Median)",
            "gaussian": "Lọc Gaussian",
            "mean": "Lọc trung bình (Mean)",
        }[x],
    )
    filter_kernel = st.sidebar.select_slider(
        "Kích thước mặt nạ lọc", options=[3, 5, 7], value=3, disabled=(filter_type == "none")
    )
    gaussian_sigma = st.sidebar.slider(
        "Độ lệch chuẩn Gaussian (sigma)",
        min_value=0.5,
        max_value=3.0,
        value=1.0,
        step=0.1,
        disabled=(filter_type != "gaussian"),
    )

    st.sidebar.header("3. Hậu xử lý hình thái học")
    morph_op = st.sidebar.selectbox(
        "Phép toán hình thái",
        options=["none", "opening", "closing", "opening_closing", "closing_opening"],
        index=3 if any(k in image_name for k in ("noise", "salt_pepper")) else 0,
        format_func=lambda x: {
            "none": "Không áp dụng",
            "opening": "Phép Mở (Opening - khử nhiễu nền)",
            "closing": "Phép Đóng (Closing - lấp lỗ đối tượng)",
            "opening_closing": "Mở -> Đóng (Opening + Closing)",
            "closing_opening": "Đóng -> Mở (Closing + Opening)",
        }[x],
    )
    morph_kernel = st.sidebar.select_slider(
        "Kích thước phần tử cấu trúc (SE)",
        options=[3, 5, 7],
        value=3,
        disabled=(morph_op == "none"),
    )
    morph_shape = st.sidebar.radio(
        "Hình dạng phần tử cấu trúc",
        options=["rect", "cross"],
        horizontal=True,
        disabled=(morph_op == "none"),
    )

    st.sidebar.header("4. Tham số so sánh")
    manual_t = st.sidebar.slider("Ngưỡng thủ công (Manual T)", 0, 255, 127)
    percentile_q = st.sidebar.slider("Phân vị mức xám (%)", 10, 90, 65)

    otsu_cfg = PipelineConfig(
        color_order="RGB",
        filter_type=filter_type,
        filter_kernel=filter_kernel,
        gaussian_sigma=gaussian_sigma,
        threshold_method="otsu",
        invert=invert_mask,
        morph_op=morph_op,
        morph_kernel=morph_kernel,
        morph_shape=morph_shape,
    )
    otsu_out = run_pipeline(image_rgb, otsu_cfg)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Quy trình Otsu",
        "Histogram & Phương sai",
        "So sánh phương pháp",
        "Kiểm chứng OpenCV",
    ])

    with tab1:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Ngưỡng Otsu (T*)", f"{otsu_out.threshold}")
        m2.metric("Độ phân tách (η)", f"{otsu_out.otsu_result.separability:.4f}")
        m3.metric("Vùng liên thông (Trước -> Sau)", f"{otsu_out.components_raw} -> {otsu_out.components_final}")
        m4.metric("Tỷ lệ đối tượng", f"{otsu_out.fg_ratio:.2f}%")
        m5.metric("Thời gian xử lý", f"{otsu_out.elapsed_ms:.2f} ms")

        cols = st.columns(5)
        cols[0].image(image_rgb, caption="1. Ảnh gốc", use_container_width=True)
        cols[1].image(otsu_out.gray, caption="2. Ảnh xám", use_container_width=True)
        cols[2].image(otsu_out.denoised, caption=f"3. Sau lọc ({filter_type})", use_container_width=True)
        cols[3].image(
            otsu_out.binary_raw,
            caption=f"4. Nhị phân Otsu (T*={otsu_out.threshold})",
            use_container_width=True,
        )
        cols[4].image(
            otsu_out.binary_final,
            caption=f"5. Sau hình thái ({morph_op})",
            use_container_width=True,
        )

        st.download_button(
            label="Tải ảnh mặt nạ phân đoạn (.png)",
            data=_mask_to_png_bytes(otsu_out.binary_final),
            file_name=f"{image_name}_otsu_mask.png",
            mime="image/png",
        )

    with tab2:
        fig = _plot_histogram_and_variance(
            otsu_out.otsu_result.histogram,
            otsu_out.otsu_result.between_variances,
            otsu_out.threshold,
            manual_t,
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown(
            f"- **Phương sai giữa các lớp cực đại** $\\sigma_B^2(T^*)$: "
            f"`{otsu_out.otsu_result.max_between_variance:.2f}`\n"
            f"- **Phương sai toàn ảnh** $\\sigma_T^2$: "
            f"`{otsu_out.otsu_result.total_variance:.2f}`\n"
            f"- **Chỉ số phân tách lớp** $\\eta = \\sigma_B^2(T^*) / \\sigma_T^2$: "
            f"`{otsu_out.otsu_result.separability:.4f}`"
        )

    with tab3:
        configs = {
            f"Ngưỡng thủ công (T={manual_t})": PipelineConfig(
                color_order="RGB",
                threshold_method="manual",
                manual_threshold=manual_t,
                invert=invert_mask,
            ),
            "Ngưỡng trung bình ảnh (Mean)": PipelineConfig(
                color_order="RGB",
                threshold_method="mean_intensity",
                invert=invert_mask,
            ),
            f"Ngưỡng phân vị (P{percentile_q})": PipelineConfig(
                color_order="RGB",
                threshold_method="percentile",
                percentile=float(percentile_q),
                invert=invert_mask,
            ),
            "Otsu cơ bản (Raw)": PipelineConfig(
                color_order="RGB",
                threshold_method="otsu",
                invert=invert_mask,
            ),
            "Otsu hoàn chỉnh (Đề xuất)": otsu_cfg,
        }

        vis_cols = st.columns(len(configs))
        rows = []
        for idx, (label, cfg) in enumerate(configs.items()):
            res = run_pipeline(image_rgb, cfg)
            vis_cols[idx].image(
                res.binary_final,
                caption=f"{label} (T = {res.threshold})",
                use_container_width=True,
            )
            row = {
                "Phương pháp": label,
                "Ngưỡng T": res.threshold,
                "Tỷ lệ đối tượng (%)": round(res.fg_ratio, 2),
                "Số vùng liên thông": res.components_final,
                "Thời gian (ms)": round(res.elapsed_ms, 2),
            }
            if gt_mask is not None:
                m = evaluate_against_ground_truth(res.binary_final, gt_mask)
                row["IoU"] = round(m.iou, 4)
                row["Dice (F1)"] = round(m.dice, 4)
                row["Accuracy (%)"] = round(m.accuracy * 100.0, 2)
                row["Precision"] = round(m.precision, 4)
                row["Recall"] = round(m.recall, 4)
            rows.append(row)

        st.subheader("Bảng tổng hợp so sánh định lượng")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if gt_mask is not None:
            with st.expander("Xem nhãn tham chiếu (Ground Truth) của ảnh mẫu"):
                st.image(gt_mask, caption=f"Ground Truth: {image_name}", width=320)

    with tab4:
        st.subheader("Đối chiếu thuật toán Otsu tự cài đặt với OpenCV (cv2.THRESH_OTSU)")
        gray_test = otsu_out.denoised

        t0 = time.perf_counter()
        custom_bin, custom_res = otsu_segment(gray_test, invert=invert_mask, tie_breaking="first")
        custom_ms = (time.perf_counter() - t0) * 1000.0

        flag = (cv2.THRESH_BINARY_INV if invert_mask else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        t1 = time.perf_counter()
        cv_t, cv_bin = cv2.threshold(gray_test, 0, 255, flag)
        cv_ms = (time.perf_counter() - t1) * 1000.0

        diff_pixels = int(np.sum(custom_bin != cv_bin))
        diff_ratio = (diff_pixels / gray_test.size) * 100.0

        c1, c2, c3 = st.columns(3)
        c1.metric("Ngưỡng tự cài đặt vs. OpenCV", f"{custom_res.threshold} vs {int(cv_t)}")
        c2.metric("Sai khác điểm ảnh", f"{diff_pixels} px ({diff_ratio:.4f}%)")
        c3.metric("Thời gian (Tự cài đặt / OpenCV)", f"{custom_ms:.2f} ms / {cv_ms:.2f} ms")

        v1, v2 = st.columns(2)
        v1.image(custom_bin, caption="Mặt nạ Otsu tự cài đặt", use_container_width=True)
        v2.image(cv_bin, caption="Mặt nạ OpenCV (cv2.THRESH_OTSU)", use_container_width=True)


if __name__ == "__main__":
    main()
