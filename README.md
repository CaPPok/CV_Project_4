# Phân Tích Cảnh Giao Thông Từ Video

## 1. Giới thiệu

Repo này hiện được chốt theo một pipeline duy nhất là `classic_cv`, tập trung vào:

- tiền xử lý video;
- phát hiện làn đường;
- theo dõi phương tiện trong ROI của làn;
- đếm xe theo từng làn.

Phiên bản hiện tại đã lược bỏ toàn bộ phần thử nghiệm học sâu, file mô hình và các tài nguyên huấn luyện để repo gọn hơn và bám đúng phạm vi nộp cuối kỳ.

Video đầu vào mặc định:

```text
data/raw/HighwayHCM.mp4
```

## 2. Luồng xử lý

```text
Video đầu vào
-> preprocessing
-> lane detection
-> lane_config.json
-> classic_cv tracking/counting
-> video kết quả và file thống kê
```

Ba giai đoạn chính:

1. `Preprocessing`
   Chuẩn hóa frame về `1280 x 720`, tăng tương phản vùng trắng, chuyển grayscale, làm mượt và cắt ROI.

2. `Lane Detection`
   Dùng Canny + Hough Transform để suy ra các biên làn, chấm điểm frame và lưu cấu hình tốt nhất vào `lane_config.json`.

3. `Tracking + Counting`
   Dựa trên `lane_config.json` để dựng lane mask, áp dụng background subtraction, theo dõi đối tượng bằng tracker cổ điển và đếm số xe theo làn.

## 3. Cấu trúc thư mục

```text
highwayforadult/
├── config/
│   ├── __init__.py
│   └── config.py
├── data/
│   ├── raw/
│   │   └── HighwayHCM.mp4
│   ├── processed/
│   └── output/
│       ├── lane_detection/
│       └── classic_tracking/
├── report/
│   └── docs.txt
├── src/
│   ├── classic_cv/
│   │   ├── object_detection.py
│   │   └── tracker.py
│   ├── lane_detection.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── video_writer.py
│   └── visualization.py
├── util/
│   └── utils.py
├── requirements.txt
└── README.md
```

## 4. Cài đặt môi trường

Yêu cầu:

- Python 3.10 hoặc tương đương;
- OpenCV chạy được trên máy của bạn.

Tạo môi trường ảo:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Cài thư viện:

```bash
pip install -r requirements.txt
```

Các package hiện dùng trong repo:

- `opencv-python`
- `numpy`

## 5. Chạy toàn bộ pipeline

Chạy end-to-end:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4
```

Nếu không truyền `--input`, chương trình dùng mặc định `data/raw/HighwayHCM.mp4`.

Có thể bật preview:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4 --preview-preprocessing --preview-tracking
```

Các tham số hỗ trợ:

- `--preview-preprocessing`: mở cửa sổ xem các bước tiền xử lý;
- `--preview-tracking`: mở cửa sổ theo dõi ở bước cuối;
- `--progress-every`: chu kỳ in tiến độ export preprocessing.

Ví dụ:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4 --progress-every 200
```

## 6. Chạy từng module riêng

### 6.1. Lane detection

Tạo lại toàn bộ output và `lane_config.json`:

```bash
python src/lane_detection.py --mode fullflow --video data/raw/HighwayHCM.mp4
```

Dùng lại config đã có:

```bash
python src/lane_detection.py --mode use-config --video data/raw/HighwayHCM.mp4
```

### 6.2. Tracking và đếm xe

```bash
python src/classic_cv/object_detection.py --video data/raw/HighwayHCM.mp4 --config data/output/lane_detection/lane_config.json
```

Lệnh này yêu cầu `lane_config.json` đã tồn tại.

### 6.3. Tiền xử lý

Hiện tại bước tiền xử lý được gọi trực tiếp bên trong `src/pipeline.py`. Nếu chỉ cần xuất các video preprocessing thì cách đơn giản nhất là chạy pipeline tổng thể.

## 7. Đầu ra quan trọng

Preprocessing:

- `data/processed/1_resized.mp4`
- `data/processed/2_white_masked.mp4`
- `data/processed/3_processed_blur.mp4`
- `data/processed/4_roi_cropped.mp4`

Lane detection:

- `data/output/lane_detection/1_lane_edges.mp4`
- `data/output/lane_detection/2_hough_segments.mp4`
- `data/output/lane_detection/3_lane_detect_overlay.mp4`
- `data/output/lane_detection/4_lane_detect_fixed.mp4`
- `data/output/lane_detection/best_lane_config.png`
- `data/output/lane_detection/lane_config.json`

Tracking:

- `data/output/classic_tracking/classic_tracking_result.mp4`
- `data/output/classic_tracking/counting_summary.txt`

## 8. Vai trò các file chính

### `config/config.py`

Khai báo các đường dẫn dùng chung của dự án như thư mục dữ liệu, thư mục output và video đầu vào mặc định.

### `util/utils.py`

Chứa các hàm tiện ích cho lane detection như nội suy biên, scale line, tạo polygon làn và lưu/đọc `lane_config.json`.

### `src/preprocessing.py`

Tiền xử lý từng frame để phục vụ phát hiện làn đường.

### `src/lane_detection.py`

Sinh `lane_config.json` và các artifact phục vụ phân tích làn đường.

### `src/classic_cv/tracker.py`

Triển khai tracker nhiều đối tượng theo hướng cổ điển với Kalman filter đơn giản và ghép theo khoảng cách tâm.

### `src/classic_cv/object_detection.py`

Chạy background subtraction trong lane ROI, tạo detection, theo dõi quỹ đạo và đếm xe theo từng làn.

### `src/pipeline.py`

Entrypoint tổng thể để chạy full pipeline trong một lệnh.

## 9. Ghi chú sử dụng

- `lane_config.json` phụ thuộc vào góc quay của video. Nếu đổi video hoặc đổi camera, nên chạy lại lane detection.
- Các file trong `data/processed/` và `data/output/` là artifact sinh ra sau khi chạy.
- Repo hiện chỉ giữ phần đủ dùng cho pipeline `classic_cv` để đảm bảo chạy ổn định và dễ nộp.

## 10. Kết luận

Phiên bản hiện tại của dự án tập trung vào một hướng triển khai rõ ràng:

- `preprocessing` làm sạch dữ liệu đầu vào;
- `lane_detection` tạo cấu hình làn đường có thể tái sử dụng;
- `classic_cv` đảm nhiệm tracking và counting;
- `pipeline.py` nối toàn bộ hệ thống thành một quy trình chạy end-to-end.

Nhờ cắt bỏ phần thử nghiệm chưa hoàn thiện, repo bây giờ gọn hơn, ít phụ thuộc hơn và phản ánh đúng phạm vi của sản phẩm final.
