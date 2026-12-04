from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"


def _add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.rint(img.astype(np.float64) + noise), 0, 255).astype(np.uint8)


def _add_salt_pepper_noise(img: np.ndarray, density: float, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    probs = rng.random(img.shape)
    out[probs < (density / 2.0)] = 0
    out[probs > (1.0 - density / 2.0)] = 255
    return out


def _save_pair(name: str, image: np.ndarray, gt_mask: np.ndarray) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RAW_DIR / f"{name}.png"), image)
    cv2.imwrite(str(GT_DIR / f"{name}_gt.png"), gt_mask)


def generate_dataset(seed: int = 42) -> list[str]:
    """Khởi tạo bộ 6 ảnh kiểm thử đa kịch bản (512x512) kèm nhãn tham chiếu chuẩn."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    generated: list[str] = []

    # 1. Ảnh vật thể hai đỉnh rõ nét (đồng xu sáng trên nền tối)
    gt1 = np.zeros((h, w), dtype=np.uint8)
    circles = [(110, 120, 48), (270, 115, 55), (415, 140, 44), (140, 320, 62), (320, 310, 52), (420, 410, 38)]
    for cx, cy, r in circles:
        cv2.circle(gt1, (cx, cy), r, 255, -1)
    img1 = np.where(gt1 > 0, 205, 48).astype(np.uint8)
    img1 = cv2.GaussianBlur(img1, (3, 3), 0.7)
    img1 = _add_gaussian_noise(img1, sigma=7.0, rng=rng)
    _save_pair("01_coins_bimodal", img1, gt1)
    generated.append("01_coins_bimodal")

    # 2. Ảnh tế bào chịu nhiễu Gaussian mạnh và có lỗ nhỏ trong đối tượng
    gt2 = np.zeros((h, w), dtype=np.uint8)
    ellipses = [
        ((130, 140), (65, 45), 25),
        ((350, 130), (70, 50), -20),
        ((240, 285), (78, 52), 10),
        ((120, 405), (55, 40), -15),
        ((395, 385), (62, 46), 30),
    ]
    for center, axes, angle in ellipses:
        cv2.ellipse(gt2, center, axes, angle, 0, 360, 255, -1)
    img2 = np.where(gt2 > 0, 185, 72).astype(np.uint8)
    for cx, cy in [(130, 140), (350, 130), (240, 285)]:
        cv2.circle(img2, (cx, cy), 2, 65, -1)
    img2 = _add_gaussian_noise(img2, sigma=24.0, rng=rng)
    _save_pair("02_cells_gaussian_noise", img2, gt2)
    generated.append("02_cells_gaussian_noise")

    # 3. Ảnh linh kiện hình học bị nhiễu muối tiêu 8%
    gt3 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(gt3, (55, 65), (215, 195), 255, -1)
    cv2.circle(gt3, (370, 140), 68, 255, -1)
    tri = np.array([[80, 430], [210, 260], [310, 430]], dtype=np.int32)
    cv2.fillPoly(gt3, [tri], 255)
    cv2.rectangle(gt3, (345, 290), (455, 435), 255, -1)
    img3 = np.where(gt3 > 0, 210, 45).astype(np.uint8)
    img3 = _add_salt_pepper_noise(img3, density=0.08, rng=rng)
    _save_pair("03_parts_salt_pepper", img3, gt3)
    generated.append("03_parts_salt_pepper")

    # 4. Ảnh thiếu sáng, tương phản thấp (lệch trái [25..95])
    gt4 = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gt4, (165, 175), 75, 255, -1)
    cv2.rectangle(gt4, (275, 115), (445, 255), 255, -1)
    cv2.ellipse(gt4, (255, 380), (135, 55), 0, 0, 360, 255, -1)
    img4 = np.where(gt4 > 0, 88, 32).astype(np.uint8)
    img4 = _add_gaussian_noise(img4, sigma=6.0, rng=rng)
    _save_pair("04_low_contrast_dark", img4, gt4)
    generated.append("04_low_contrast_dark")

    # 5. Ảnh thừa sáng (lệch phải [155..242])
    gt5 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(gt5, (70, 85), (235, 240), 255, -1)
    cv2.circle(gt5, (365, 170), 72, 255, -1)
    hex_pts = np.array(
        [[180, 320], [330, 320], [380, 390], [330, 455], [180, 455], [130, 390]],
        dtype=np.int32,
    )
    cv2.fillPoly(gt5, [hex_pts], 255)
    img5 = np.where(gt5 > 0, 236, 162).astype(np.uint8)
    img5 = _add_gaussian_noise(img5, sigma=6.0, rng=rng)
    _save_pair("05_bright_overexposed", img5, gt5)
    generated.append("05_bright_overexposed")

    # 6. Ảnh văn bản tối trên nền sáng có chiếu sáng không đồng đều (khảo sát giới hạn Otsu)
    gt6 = np.zeros((h, w), dtype=np.uint8)
    lines = [
        ("OTSU THRESHOLD", (42, 115), 1.35, 4),
        ("HISTOGRAM 256", (42, 210), 1.35, 4),
        ("SEGMENTATION", (42, 305), 1.35, 4),
        ("MORPHOLOGY", (42, 400), 1.35, 4),
    ]
    for text, org, scale, thickness in lines:
        cv2.putText(gt6, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
    gt6 = np.where(gt6 > 127, 255, 0).astype(np.uint8)

    x_grad = np.linspace(235, 105, w, dtype=np.float64)[None, :]
    bg6 = np.repeat(x_grad, h, axis=0)
    img6 = np.where(gt6 > 0, 48.0, bg6)
    img6 = _add_gaussian_noise(np.clip(img6, 0, 255).astype(np.uint8), sigma=8.0, rng=rng)
    _save_pair("06_document_uneven_light", img6, gt6)
    generated.append("06_document_uneven_light")

    return generated


if __name__ == "__main__":
    names = generate_dataset(seed=42)
    print(f"Đã tạo thành công {len(names)} cặp ảnh mẫu & ground truth tại {RAW_DIR}:")
    for n in names:
        print(f"  - {n}.png")
