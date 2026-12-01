# HỆ THỐNG GIÁM SÁT VÀ NHẬN DIỆN THÀNH VIÊN GIA ĐÌNH BẰNG COMPUTER VISION

Hệ thống thông minh phân tích video camera giám sát (CCTV) trong môi trường gia đình, tích hợp các mô hình học sâu (Deep Learning) và Computer Vision để:
1. **Phát hiện và theo dõi người**: YOLO + ByteTrack duy trì quỹ đạo di chuyển (TrackID).
2. **Nhận diện thành viên gia đình**: Trích xuất đặc trưng khuôn mặt (Face Embedding 512D) và so khớp Cosine Similarity với cơ sở dữ liệu.
3. **Phân biệt người nhà và người lạ**: Tự động gán nhãn thành viên hoặc đánh dấu người lạ (Stranger).
4. **Phát hiện hành vi bất thường & Cảnh báo an ninh**:
   - Cảnh báo người lạ xuất hiện.
   - Phát hiện đối tượng lảng vảng (Loitering Detection > 30s).
   - Cảnh báo xâm nhập khu vực cấm / khu vực nguy hiểm cho trẻ em và người già (ban công, cầu thang, cổng chính).
   - Cảnh báo nguy cơ té ngã / đột quỵ.
5. **Quản lý cơ sở dữ liệu hồ sơ gia đình & Nhật ký hoạt động**: Đăng ký thông tin, lưu trữ ảnh mẫu và tra cứu lịch sử xuất hiện.

---

## 📁 Cấu trúc thư mục dự án

```text
cctv_system/
├── configs/
│   ├── config.yaml              # Cấu hình toàn bộ hệ thống (ngưỡng, mô hình, đường dẫn)
│   └── zones.json               # Tọa độ các vùng an ninh / khu vực cấm nguy hiểm
├── data/
│   ├── cctv_system.db           # SQLite database mặc định
│   ├── members/                 # Thư mục lưu trữ ảnh khuôn mặt mẫu của thành viên (theo member_id)
│   ├── snapshots/               # Ảnh chụp bằng chứng các sự kiện cảnh báo
│   ├── evidences/               # Video CCTV mẫu (MOT17, MOT20, UCF...)
│   └── ground_truth/            # Ground truth annotations phục vụ đánh giá
├── docs/
│   ├── database_schema.md       # Thiết kế chi tiết cơ sở dữ liệu và sơ đồ ER
│   ├── system_architecture.md   # Thiết kế kiến trúc phân tầng và pipeline xử lý
│   ├── doc1.txt                 # Đặc tả chức năng hệ thống (từ Google Docs)
│   └── doc2.txt                 # Báo cáo mô tả đề tài (từ Google Docs)
├── outputs/                     # Video kết quả phân tích xuất ra
├── results/                     # Báo cáo đánh giá mô hình và logs
├── scripts/
│   ├── init_database.py         # Script khởi tạo database và nạp dữ liệu mẫu
│   └── manage_members.py        # Công cụ CLI quản lý thành viên gia đình
├── src/
│   ├── __init__.py
│   ├── database/                # Phân hệ quản lý cơ sở dữ liệu & Vector matching
│   │   ├── __init__.py
│   │   ├── connection.py        # Kết nối DB và quản lý phiên làm việc
│   │   ├── models.py            # SQLAlchemy ORM models (Member, Face, Activity, Alert)
│   │   └── member_service.py    # Service CRUD thành viên và so khớp vector khuôn mặt
│   ├── preprocessing/           # Tiền xử lý dữ liệu và khung hình
│   │   ├── preprocess_mot17.py
│   │   └── preprocess_mot20.py
│   ├── detection/               # Module phát hiện người và khuôn mặt
│   │   ├── detect_people.py
│   │   └── compare_detection.py
│   ├── tracking/                # Module theo dõi đa đối tượng (ByteTrack)
│   ├── recognition/             # Module trích xuất embedding và nhận diện khuôn mặt
│   ├── behavior/                # Module phân tích hành vi và sự kiện an ninh
│   ├── pipeline/                # Luồng tích hợp toàn bộ pipeline
│   ├── ui/                      # Giao diện ứng dụng (Streamlit)
│   └── utils/                   # Hàm tiện ích dùng chung
├── tests/
│   ├── __init__.py
│   └── test_database.py         # Unit tests kiểm thử cơ sở dữ liệu và vector search
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Hướng dẫn cài đặt và sử dụng

### 1. Cài đặt các gói phụ thuộc
```bash
pip install -r requirements.txt
```

### 2. Khởi tạo Cơ sở dữ liệu và Nạp dữ liệu mẫu
Chạy lệnh khởi tạo cơ sở dữ liệu SQLite tại `data/cctv_system.db`:
```bash
python scripts/init_database.py
```
Lệnh này sẽ:
- Khởi tạo 4 bảng: `members`, `member_faces`, `activity_logs`, `security_alerts`.
- Nạp sẵn các thành viên mẫu (Bố, Mẹ, Con trai nhỏ, Ông nội) kèm lưu ý an toàn.
- Đăng ký vector đặc trưng mẫu (ArcFace 512 chiều) và kiểm tra so khớp Cosine Similarity.
- Ghi nhận nhật ký di chuyển và cảnh báo mẫu.

### 3. Quản lý thành viên qua dòng lệnh (CLI)

- **Xem danh sách thành viên:**
  ```bash
  python scripts/manage_members.py list
  ```

- **Tìm kiếm thành viên:**
  ```bash
  python scripts/manage_members.py search "Con"
  ```

- **Thêm thành viên mới:**
  ```bash
  python scripts/manage_members.py add --name "Nguyễn Văn C" --role "Người giúp việc" --age 30 --phone "0911223344" --notes "Có chìa khóa cổng phụ"
  ```

- **Xem lịch sử xuất hiện và cảnh báo của thành viên:**
  ```bash
  python scripts/manage_members.py history --id 1
  ```

- **Xóa thành viên:**
  ```bash
  python scripts/manage_members.py delete --id 5
  ```

### 4. Chạy kiểm thử tự động (Unit Tests)
```bash
python -m unittest discover tests
```

## Task 02 — Person Detection với ChokePoint

Chạy từ thư mục gốc của repo trong PowerShell. Dùng Python 3.11 đã cập nhật hoặc phiên bản mới hơn, với OpenCV, Ultralytics, PyTorch và NumPy cho pipeline mới. Pipeline đọc trực tiếp từng ảnh BGR `uint8`, còn Ultralytics xử lý letterbox, NMS và trả tọa độ theo ảnh gốc. Nếu `python` trên Windows trỏ tới alias Microsoft Store, chọn Python đã cài đặt. Ví dụ với môi trường dùng để nghiệm thu.

```powershell
Set-Alias -Name python -Value "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" -Scope Local
python --version
```

### Đặt dữ liệu và giải nén

Đặt các gói tải về trong `datasets/ChokePoint/archives` hoặc truyền đường dẫn thực tế. Ba gói session gốc chứa các gói camera lồng nhau. Lệnh dưới kiểm tra dung lượng, từ chối mục archive không an toàn và giải nén vào thư mục đích mới. Dữ liệu được cung cấp cho nghiên cứu phi thương mại theo điều kiện của NICTA. [ChokePoint Dataset và giấy phép](https://arma.sourceforge.net/chokepoint/) · [Bản phát hành Zenodo](https://zenodo.org/records/815657)

```powershell
python -m src.preprocessing.chokepoint_archives datasets/ChokePoint/archives/groundtruth.tar.xz datasets/ChokePoint/groundtruth
foreach ($session in 'P1E_S1', 'P1E_S2', 'P1E_S3') {
    python -m src.preprocessing.chokepoint_archives "datasets/ChokePoint/archives/$session.tar.xz" "datasets/ChokePoint/images/$session"
}
```

Loader nhận thư mục gốc `images` hoặc một thư mục session/camera. Ví dụ `images/P1E_S1/P1E_S1_C1/00000000.jpg`. Camera là `C1`, session là `P1E_S1` và sequence là `P1E_S1_C1`. Loader xếp ảnh theo giá trị số và giữ nguyên chuỗi ID gồm các số 0 đầu. Khoảng trống giữa các số là một đặc điểm của bản phát hành. Kiểm tra ảnh thiếu bằng đối chiếu với danh sách frame trong XML. Có thể dùng `discover_chokepoint(Path(...))` để lấy các luồng riêng rồi gọi `image_frames(key, paths)` để đọc `FrameData`.

```powershell
python -m src.preprocessing.chokepoint_inventory --root datasets/ChokePoint/images --output outputs/ChokePoint/local_inventory.json
python -m src.preprocessing.chokepoint_annotations --xml-root datasets/ChokePoint/groundtruth --images datasets/ChokePoint/images --session P1E_S1 --session P1E_S2 --session P1E_S3 --output outputs/ChokePoint/local_annotations.json
```

`--images` là tùy chọn của lệnh XML. Khi bỏ tùy chọn này, trạng thái liên kết ảnh là `unchecked`. Parser xuất ID chủ thể, tọa độ hai mắt, đường dẫn ảnh khớp, cờ `deleted` và chi tiết lỗi. Các nhãn mắt phục vụ phân tích khuôn mặt. Để tính AP hay IoU cho Person Detection, cần nhãn bounding box toàn thân tương ứng.

### Chạy YOLO11n trên ChokePoint

```powershell
python -m src.pipeline.person_detection --dataset chokepoint --root datasets/ChokePoint/images --session P1E_S1 --sequence P1E_S1_C1 --camera C1 --start 221 --limit 30 --output-fps 30 --output outputs/ChokePoint/local_demo --save-crops --max-crops 12 --device cpu --cpu-threads 4
```

Dùng `--session`, `--camera` hoặc `--sequence` để lọc luồng. Bỏ `--limit` và dùng bước mặc định `--stride 1` để xử lý toàn bộ. `--start` tính từ vị trí 0 trong danh sách đã sắp xếp. `--output-fps` cấu hình tốc độ phát MP4. Tốc độ xử lý được ghi riêng trong `summary.json`. Các frame được chọn sẽ được lưu liền nhau theo thứ tự xử lý, kể cả khi ID bị gián đoạn. Tùy chọn inference gồm `--weights`, `--conf`, `--iou`, `--imgsz`, `--max-det` và `--device`. Ngưỡng confidence mặc định là `0.25`, theo pipeline MOT17 hiện có.

Mỗi luồng tạo thư mục con riêng với `annotated.mp4`, `predictions.csv`, `frames.csv`, `summary.json` và `sample_frames/`. `frames.csv` ghi số detection trên từng ảnh đã đọc, kể cả khi bằng 0, và trạng thái lỗi cho ảnh bị hỏng. `--sample-id 00000233` cho phép lưu thêm frame đại diện trong phạm vi đang chạy. Bật crop bằng `--save-crops` và giới hạn theo luồng bằng `--max-crops`. Cột `crop_path` liên kết crop với frame và detection. Detection ID tính lại từ 1 trong mỗi frame.

### Chuyển toàn bộ ảnh thành MP4 và xuất video demo

```powershell
python -m src.preprocessing.preprocess_chokepoint --root datasets/ChokePoint/images --output data/evidences/ChokePoint --fps 30
python -m src.pipeline.person_detection --dataset chokepoint --root datasets/ChokePoint/images --output-fps 30 --output outputs/ChokePoint/full_demo_local --device cpu --cpu-threads 2 --batch-size 4
```

Lệnh tiền xử lý tạo MP4 gốc trong `data/evidences/ChokePoint/<sequence>/<sequence>.mp4`, cùng `frames.csv` để xem frame thứ mấy của video tương ứng với ảnh nào. Có thể chọn một luồng bằng `--sequence P1E_S1_C1` ở cả hai lệnh. Ảnh được ghi theo thứ tự ID và mỗi JPEG xuất hiện một lần. Video demo dùng cùng thứ tự ảnh nguồn và giữ cả frame có 0 detection. Box và confidence được vẽ trên từng frame khi YOLO trả về detection. `--batch-size` chỉ thay đổi số ảnh đưa vào một lần suy luận. Để dùng GPU NVIDIA, chọn `--device 0` với bản PyTorch hỗ trợ CUDA.

Chọn `--output` mới khi chạy lại. Bản demo toàn bộ frame đã xuất nằm trong `outputs/ChokePoint/full_demo/<sequence>/annotated.mp4`. Với camera C2, dùng thêm `--camera C2 --imgsz 800` khi muốn tái hiện cấu hình demo đã dùng để giảm lỗi vùng ghế.

### MOT17, video và kiểm thử

```powershell
# Chuẩn bị lại từ ảnh MOT17 gốc bằng đường dẫn dữ liệu trên máy
python -m src.preprocessing.preprocess_mot17 --root datasets/MOT17/train --video-dir outputs/MOT17/local_preprocessing/video --gt-dir outputs/MOT17/local_preprocessing/gt

# Entry point MOT17 cũ vẫn ghi đúng định dạng cũ vào results/
python src/detection/detect_people.py
python src/detection/compare_detection.py

# Đầu ra mới trong thư mục chạy riêng, dùng được cả với video khác
python -m src.pipeline.person_detection --dataset mot17 --video data/evidences/MOT17/MOT17-02-FRCNN.mp4 --limit 30 --output outputs/MOT17/local_demo
python -m unittest discover tests -v
```

Với nguồn khác, dùng `--dataset video --video đường_dẫn.mp4` hoặc `--dataset video --camera-index 0`. Thêm `--output-fps` khi nguồn thiếu metadata FPS. Các thư mục dữ liệu và kết quả Task 02 được Git bỏ qua.

## Task 03 — Face Detection và Face Quality

SCRFD-500M phát hiện mặt trên crop người (A) và toàn khung hình (B). Cả hai nhánh dùng cùng JPEG nguồn. Pipeline trả về box, 5 landmark, các thước đo chất lượng trên ảnh gốc và ảnh căn chỉnh cho mẫu đạt chuẩn. Các thông số độc lập nằm trong `configs/face_quality.yaml`. Trạng thái `AMBIGUOUS` chỉ liên quan đến quan hệ giữa crop người và các ứng viên mặt.

Đặt `det_500m.onnx` từ gói `buffalo_sc.zip` vào `models/scrfd_det_500m.onnx`. SHA-256 của tệp đã kiểm thử là `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`. Trọng số InsightFace dùng cho nghiên cứu phi thương mại. [Gói phát hành](https://github.com/deepinsight/insightface/releases/tag/v0.7) · [Điều kiện dùng model](https://github.com/deepinsight/insightface/tree/master/model_zoo)

```powershell
python -m src.pipeline.face_detection --person-cache outputs/ChokePoint/full_demo --sequence P1E_S1_C1 --start 110 --stride 10 --limit 25 --sample-crops 4 --output outputs/ChokePoint/face_detection/local_demo
python -m src.pipeline.face_evaluation --predictions outputs/ChokePoint/face_detection/local_demo --annotations outputs/ChokePoint/annotations/annotations.json --frames-root datasets/ChokePoint/images --video-sequence P1E_S1_C1 --output outputs/ChokePoint/face_detection/local_evaluation
python -m scripts.plot_face_results --predictions outputs/ChokePoint/face_detection/local_demo --evaluation outputs/ChokePoint/face_detection/local_evaluation --output outputs/ChokePoint/face_detection/local_charts
python -m unittest discover tests
```

Bỏ `--person-cache` để chạy YOLO trực tiếp. Cache Task 02 kiểm tra danh sách ảnh, metadata, kích thước ảnh, cấu hình và checksum checkpoint. Bỏ tùy chọn chọn mẫu để chạy toàn camera hoặc bỏ `--sequence` để chạy cả chín luồng. `--sample-crops` giới hạn mẫu lưu cho mỗi nhóm trạng thái và phương án trong từng luồng. Các lần chạy cần thư mục đầu ra mới.

`annotated.mp4` đặt A ở bên trái và B ở bên phải. `predictions.jsonl` có một object trên mỗi detection. `frames.jsonl` lưu cả frame có 0 mặt hoặc ảnh lỗi. Lệnh evaluation đọc JSON nhãn đã chuẩn hóa từ XML và ghi riêng coverage, NME và video đối chiếu. Quy tắc ghép yêu cầu hai mắt nhãn nằm trong box dự đoán, NME ≤ 0,25 và ghép một-một. Hai chỉ số này mô tả phần ảnh có nhãn mắt. Các ảnh mặt và kết quả định lượng lưu cục bộ trong `outputs/`.
