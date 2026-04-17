# Phân Tích Cảnh Giao Thông Từ Video

## 1. Giới thiệu dự án

Dự án này xây dựng một quy trình phân tích video giao thông theo hướng kết hợp giữa tiền xử lý ảnh, phát hiện làn đường và theo dõi phương tiện. Mục tiêu chính của hệ thống là:

- chuẩn hóa video đầu vào về cùng kích thước xử lý;
- làm nổi bật vạch làn để suy ra cấu hình làn đường;
- tạo cấu hình làn đường cố định dưới dạng `lane_config.json`;
- sử dụng cấu hình làn đường để giới hạn vùng quan tâm, theo dõi phương tiện và đếm số xe theo từng làn.

Trong trạng thái hiện tại, nhánh xử lý chính của dự án là `classic_cv`, tức sử dụng xử lý ảnh cổ điển cho bước theo dõi và đếm phương tiện. Ngoài ra, thư mục `src/deep_learning/` vẫn được giữ lại như một nhánh thử nghiệm riêng cho phát hiện đối tượng bằng YOLO.

Video đầu vào mặc định của toàn bộ hệ thống là:

```text
data/raw/HighwayHCM.mp4
```

## 2. Bài toán và luồng xử lý

Hệ thống được tổ chức theo ba giai đoạn nối tiếp:

1. `Preprocessing`
   Chuẩn hóa từng khung hình về kích thước `1280 x 720`, cân bằng sáng trên không gian màu HLS, tách vùng màu trắng, chuyển sang grayscale, làm mượt Gaussian blur và cắt ROI để phục vụ phát hiện làn đường.

2. `Lane Detection`
   Sử dụng ảnh ROI đã tiền xử lý để chạy Canny Edge Detection và Hough Transform, gom nhóm các đoạn thẳng, xây dựng 6 đường biên làn, chấm điểm từng khung hình và chọn khung tốt nhất để sinh `lane_config.json`.

3. `Object Detection + Tracking + Counting`
   Dựa trên `lane_config.json`, hệ thống dựng lại vùng làn đường, giới hạn ROI, áp dụng background subtraction, theo dõi đối tượng bằng bộ theo dõi nhiều mục tiêu và đếm số xe khi quỹ đạo cắt qua một đường đếm ảo.

Luồng tổng thể:

```text
Video đầu vào
-> preprocessing
-> lane detection
-> lane_config.json
-> classic_cv tracking/counting
-> video kết quả và thống kê đếm xe
```

## 3. Cấu trúc thư mục

```text
highwayforadult/
├── config/
│   ├── __init__.py
│   ├── config.py
│   └── data.yaml
├── data/
│   ├── raw/
│   │   └── HighwayHCM.mp4
│   ├── processed/
│   │   ├── 1_resized.mp4
│   │   ├── 2_white_masked.mp4
│   │   ├── 3_processed_blur.mp4
│   │   └── 4_roi_cropped.mp4
│   └── output/
│       ├── lane_detection/
│       │   ├── 1_lane_edges.mp4
│       │   ├── 2_hough_segments.mp4
│       │   ├── 3_lane_detect_overlay.mp4
│       │   ├── 4_lane_detect_fixed.mp4
│       │   ├── best_lane_config.png
│       │   ├── lane_config.json
│       │   └── top_lane/
│       └── classic_tracking/
│           ├── classic_tracking_result.mp4
│           └── counting_summary.txt
├── models/
│   └── runs/
├── src/
│   ├── classic_cv/
│   │   ├── object_detection.py
│   │   └── tracker.py
│   ├── deep_learning/
│   │   └── object_detection.py
│   ├── lane_detection.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── tracking.py
│   ├── video_writer.py
│   └── visualization.py
├── util/
│   └── utils.py
├── requirements.txt
└── README.md
```

## 4. Ý nghĩa các thư mục chính

### `config/`

Chứa cấu hình dùng chung của toàn dự án, bao gồm đường dẫn dữ liệu, thư mục đầu ra, video mặc định và mô hình YOLO. Khi import `config/config.py`, hệ thống cũng kiểm tra và giải nén file mô hình từ `models/runs/run1.zip` nếu cần.

### `data/raw/`

Chứa video gốc chưa qua xử lý. Đây là đầu vào chuẩn cho `pipeline.py`, `lane_detection.py` và nhánh `classic_cv`.

### `data/processed/`

Chứa các video trung gian của giai đoạn tiền xử lý. Các video này chủ yếu phục vụ việc kiểm tra trực quan và trình bày trong báo cáo.

### `data/output/lane_detection/`

Chứa toàn bộ kết quả liên quan đến phát hiện làn đường:

- video biên Canny;
- video Hough segments;
- video overlay lane detection;
- video lane cố định theo config;
- ảnh khung tốt nhất;
- file `lane_config.json`;
- các ảnh preview của những khung ứng viên tốt nhất.

### `data/output/classic_tracking/`

Chứa video kết quả của bước theo dõi cổ điển và file tổng hợp số lượng phương tiện đã đếm.

### `src/classic_cv/`

Chứa nhánh xử lý chính hiện tại cho theo dõi và đếm phương tiện bằng phương pháp cổ điển.

### `src/deep_learning/`

Chứa phần thử nghiệm phát hiện đối tượng bằng YOLO. Nhánh này đang được giữ độc lập, chưa phải luồng chạy mặc định của `pipeline.py`.

## 5. Cài đặt môi trường

### 5.1. Yêu cầu hệ thống

- Python 3.10 hoặc tương đương;
- hệ điều hành Windows, Linux hoặc macOS có hỗ trợ OpenCV;
- bộ giải mã video tương thích với `opencv-python`.

### 5.2. Tạo môi trường ảo

Trên Windows PowerShell:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Trên Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 5.3. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Danh sách thư viện hiện tại:

- `opencv-python`
- `numpy`
- `matplotlib`
- `ultralytics`
- `albumentations`

Lưu ý:

- Nhánh `classic_cv` chủ yếu cần `opencv-python` và `numpy`.
- `ultralytics` được dùng cho nhánh `deep_learning`.

## 6. Cách chạy toàn bộ pipeline trong một lệnh

Đây là cách chạy đầy đủ, tuần tự toàn bộ hệ thống từ đầu vào đến kết quả cuối cùng:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4
```

Nếu không truyền `--input`, hệ thống sẽ tự dùng video mặc định trong `config/config.py`.

### 6.1. Các bước mà pipeline thực hiện

Khi chạy `pipeline.py`, chương trình sẽ tự động thực hiện:

1. xuất 4 video trung gian của giai đoạn tiền xử lý vào `data/processed/`;
2. chạy `lane_detection.py` để suy ra cấu hình làn và lưu kết quả vào `data/output/lane_detection/`;
3. chạy `src/classic_cv/object_detection.py` để theo dõi và đếm xe, lưu kết quả vào `data/output/classic_tracking/`.

### 6.2. Tham số hỗ trợ

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4 --preview-preprocessing --preview-tracking
```

Trong đó:

- `--preview-preprocessing`: hiển thị các cửa sổ video trung gian của bước tiền xử lý;
- `--preview-tracking`: hiển thị cửa sổ theo dõi phương tiện trong bước cuối;
- `--progress-every`: quy định chu kỳ in tiến độ export preprocessing.

Ví dụ:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4 --progress-every 200
```

## 7. Cách chạy từng module riêng lẻ

### 7.1. Chạy riêng bước phát hiện làn đường

#### Tạo mới toàn bộ kết quả lane detection và config

```bash
python src/lane_detection.py --mode fullflow --video data/raw/HighwayHCM.mp4
```

Lệnh này sẽ:

- quét toàn bộ video;
- tạo video edges, Hough, overlay;
- chọn 10 khung ứng viên tốt nhất;
- sinh `lane_config.json`;
- tạo video lane cố định theo config.

#### Dùng lại config đã có

```bash
python src/lane_detection.py --mode use-config --video data/raw/HighwayHCM.mp4
```

Lệnh này không xây dựng lại config mà chỉ dùng `lane_config.json` đã tồn tại để vẽ lane cố định cho toàn bộ video.

### 7.2. Chạy riêng bước theo dõi và đếm xe theo nhánh `classic_cv`

```bash
python src/classic_cv/object_detection.py --video data/raw/HighwayHCM.mp4 --config data/output/lane_detection/lane_config.json
```

Lệnh này yêu cầu đã có `lane_config.json`. Kết quả được lưu vào:

- `data/output/classic_tracking/classic_tracking_result.mp4`
- `data/output/classic_tracking/counting_summary.txt`

### 7.3. Chạy riêng bước tiền xử lý

Hiện tại bước tiền xử lý được tích hợp trực tiếp trong `pipeline.py`. Nếu chỉ cần xuất 4 video preprocessing, cách đơn giản nhất là chạy:

```bash
python src/pipeline.py --input data/raw/HighwayHCM.mp4
```

và sử dụng các video sinh ra trong `data/processed/`.

### 7.4. Chạy nhánh thử nghiệm deep learning

`src/deep_learning/object_detection.py` hiện cung cấp hàm `detect_objects(frame, conf_threshold)` để phát hiện đối tượng bằng YOLO trên từng khung hình. File này chưa phải entrypoint CLI độc lập cho pipeline tổng thể, mà đóng vai trò mô-đun phát hiện trong các thử nghiệm riêng.

## 8. Các tệp đầu ra quan trọng

### 8.1. Kết quả preprocessing

- `data/processed/1_resized.mp4`
- `data/processed/2_white_masked.mp4`
- `data/processed/3_processed_blur.mp4`
- `data/processed/4_roi_cropped.mp4`

### 8.2. Kết quả lane detection

- `data/output/lane_detection/1_lane_edges.mp4`
- `data/output/lane_detection/2_hough_segments.mp4`
- `data/output/lane_detection/3_lane_detect_overlay.mp4`
- `data/output/lane_detection/4_lane_detect_fixed.mp4`
- `data/output/lane_detection/best_lane_config.png`
- `data/output/lane_detection/lane_config.json`

### 8.3. Kết quả classic tracking

- `data/output/classic_tracking/classic_tracking_result.mp4`
- `data/output/classic_tracking/counting_summary.txt`

## 9. Chức năng của từng tệp mã nguồn chính

### `config/config.py`

Quản lý cấu hình chung của hệ thống:

- xác định thư mục gốc của dự án;
- thiết lập đường dẫn dữ liệu và thư mục đầu ra;
- khai báo video đầu vào mặc định;
- khai báo đường dẫn mô hình YOLO;
- tự động giải nén trọng số nếu cần.

### `config/__init__.py`

Xuất lại các hằng số cấu hình để các mô-đun có thể import ngắn gọn dưới dạng:

```python
from config import DEFAULT_VIDEO_INPUT
```

### `util/utils.py`

Chứa các hàm tiện ích dùng chung:

- giải nén mô hình;
- nội suy tọa độ đường thẳng;
- scale line theo kích thước ảnh;
- tạo polygon của làn đường;
- lưu và đọc `lane_config.json`.

### `src/preprocessing.py`

Đảm nhiệm tiền xử lý từng khung hình cho bài toán phát hiện làn đường. Hàm `preprocess_frame()` hiện trả về 5 ảnh:

- ảnh đã resize;
- ảnh đã tách vùng trắng;
- ảnh grayscale + blur;
- ảnh ROI đã crop;
- ảnh grayscale trước khi blur.

### `src/lane_detection.py`

Là mô-đun phát hiện làn đường chính. File này thực hiện:

- chạy Canny trên ROI;
- chạy Hough Transform;
- lọc và gom nhóm các segment thành 6 đường biên;
- đánh giá chất lượng từng khung hình;
- chọn khung tốt nhất;
- sinh `lane_config.json`;
- tạo các video phục vụ phân tích và báo cáo.

### `src/visualization.py`

Chứa các hàm trực quan hóa thuần túy:

- vẽ boundary line;
- vẽ Hough segments;
- tô màu lane polygon;
- vẽ track, trace và HUD thống kê.

Việc tách riêng mô-đun này giúp phần logic xử lý và phần hiển thị không bị trộn lẫn.

### `src/video_writer.py`

Định nghĩa lớp `CustomVideoWriter` để chuẩn hóa việc ghi video:

- tự tạo thư mục đầu ra nếu chưa tồn tại;
- kiểm tra FPS;
- kiểm tra kích thước khung hình;
- hỗ trợ ghi video màu hoặc grayscale.

### `src/classic_cv/tracker.py`

Triển khai bộ theo dõi nhiều đối tượng theo hướng cổ điển:

- Kalman filter vận tốc không đổi;
- ghép track theo khoảng cách tâm;
- quản lý trạng thái track;
- xác nhận hoặc loại bỏ track theo số khung hình.

Đây là mô-đun tracking chính được dùng trong pipeline hiện tại.

### `src/classic_cv/object_detection.py`

Là mô-đun xử lý cuối của nhánh `classic_cv`. File này:

- đọc `lane_config.json`;
- dựng lại lane mask;
- tạo đường đếm ảo;
- áp dụng background subtraction trong ROI;
- phát hiện đối tượng chuyển động;
- gán đối tượng vào lane tương ứng;
- theo dõi và đếm số xe theo từng làn;
- ghi video kết quả và file tổng hợp thống kê.

### `src/deep_learning/object_detection.py`

Mô-đun thử nghiệm phát hiện đối tượng bằng YOLO:

- nạp mô hình từ `BEST_MODEL_PATH`;
- chạy suy luận trên từng frame;
- vẽ bounding box và nhãn lớp đối tượng.

Nhánh này hiện chưa được gắn trực tiếp vào `pipeline.py`.

### `src/pipeline.py`

Là entrypoint tổng thể của dự án. File này điều phối toàn bộ luồng:

```text
video đầu vào
-> preprocessing
-> lane detection
-> classic_cv tracking/counting
```

Đây là tệp được ưu tiên sử dụng khi cần chạy trọn vẹn hệ thống trong một lệnh.

### `src/tracking.py`

Tệp này hiện đang để trống và chưa tham gia vào pipeline chính. Có thể xem đây là vị trí dự phòng cho các thử nghiệm hoặc tái cấu trúc về sau.

## 10. Ghi chú khi sử dụng

- `lane_detection.py` và `classic_cv/object_detection.py` đều giả định video đầu vào cùng góc quay với video dùng để tạo `lane_config.json`.
- Nếu thay video đầu vào sang một góc quay khác, cần chạy lại bước `lane_detection` để sinh config mới.
- Các video trong `data/processed/` và `data/output/` là artifact của quá trình chạy, không phải mã nguồn.
- Nếu chỉ cần kết quả cuối cùng, nên ưu tiên chạy `pipeline.py`.

## 11. Kết luận

Cấu trúc hiện tại của dự án được tổ chức theo hướng mô-đun hóa rõ ràng:

- `preprocessing` phục vụ làm nổi bật thông tin làn đường;
- `lane_detection` chịu trách nhiệm xây dựng cấu hình làn;
- `classic_cv` đảm nhiệm theo dõi và đếm phương tiện;
- `deep_learning` được tách riêng để phục vụ các thử nghiệm mở rộng.

Với cách tổ chức này, hệ thống vừa thuận tiện cho việc chạy thực nghiệm end-to-end, vừa phù hợp để trình bày trong báo cáo học phần dưới góc nhìn kiến trúc, luồng xử lý và vai trò của từng mô-đun.
