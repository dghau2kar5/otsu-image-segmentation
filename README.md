# Phân đoạn ảnh tự động bằng phương pháp ngưỡng Otsu (Đề tài 16)

Dự án cài đặt thuật toán phân đoạn ảnh tự động **Otsu** dựa trên biểu đồ tần suất mức xám (Histogram), kết hợp **lọc nhiễu miền không gian** ở bước tiền xử lý và **phép toán hình thái học** ở bước hậu xử lý, kèm ứng dụng giao diện web tương tác Streamlit và bộ kịch bản thực nghiệm định lượng.

## Thành phần chính

- **Thuật toán cốt lõi tự cài đặt bằng NumPy (`src/core/`):** Chuyển ảnh xám ITU-R BT.601, tính Histogram và phân bố xác suất, lọc không gian (Mean, Median, Gaussian), thuật toán Otsu cực đại hóa phương sai giữa hai lớp, phép toán hình thái học nhị phân (Erosion, Dilation, Opening, Closing) và các phương pháp ngưỡng đối chiếu.
- **Luồng xử lý & chỉ số đánh giá (`src/pipeline/`):** Kết nối toàn bộ công đoạn xử lý, tính IoU, Dice (F1), Accuracy, Precision, Recall, PSNR và đếm thành phần liên thông.
- **Ứng dụng web tương tác Streamlit (`src/app/main_app.py`):** Hỗ trợ chọn ảnh mẫu hoặc tải ảnh bất kỳ, tùy chỉnh bộ lọc, hình thái học, kéo thanh trượt ngưỡng thủ công để so sánh và kiểm chứng trực tiếp với `cv2.THRESH_OTSU`.
- **Thực nghiệm tái lập (`scripts/run_experiments.py`):** Xuất đầy đủ bảng số liệu CSV và biểu đồ 300 DPI vào `outputs/`.

## Chạy nhanh

```bash
pip install -r requirements.txt
streamlit run src/app/main_app.py
```
