# KIẾN TRÚC HỆ THỐNG VÀ ĐƯỜNG ỐNG XỬ LÝ (PIPELINE)

## 1. Tổng quan kiến trúc hệ thống

Hệ thống được thiết kế theo mô hình phân tầng hướng module hóa cao (Modular Computer Vision Pipeline), phân định rõ ràng giữa:
- **Tầng Thu thập & Tiền xử lý (Data Ingestion & Preprocessing)**: Đọc video tệp hoặc luồng RTSP/CCTV, chia khung hình và điều phối FPS.
- **Tầng Nhận thức Thị giác (Vision Perception Layer)**:
  - Person Detection (YOLO)
  - Multi-Object Tracking (ByteTrack)
  - Face Detection & Feature Extraction (RetinaFace / InsightFace ArcFace)
- **Tầng So khớp Danh tính & Phân tích Sự kiện (Matching & Behavior Analysis)**:
  - So khớp vector khuôn mặt với Database thành viên gia đình (Cosine Similarity).
  - Phân loại Người nhà vs Người lạ.
  - Phân tích quỹ đạo di chuyển (Loitering, Restricted Zone Intrusion, Fall Detection).
- **Tầng Dữ liệu (Data Persistence Layer)**:
  - Quản lý hồ sơ thành viên, ảnh mẫu, vector đặc trưng, nhật ký và cảnh báo an ninh.
- **Tầng Ứng dụng & Giao diện (Presentation & Dashboard)**:
  - Giao diện trực quan Streamlit / API FastAPI.

```mermaid
flowchart TD
    VideoSource["Camera RTSP / Video CCTV"] --> FrameExtractor["Frame Preprocessing & Resize"]
    FrameExtractor --> PersonDet["YOLO Person Detection"]
    PersonDet --> MOT["ByteTrack Tracking (TrackID)"]
    MOT --> FaceDet["Face Detection on Crop"]
    FaceDet --> FaceEmb["Face Embedding (InsightFace ArcFace 512D)"]
    
    subgraph DatabaseManagement ["Database Quản lý Thành viên"]
        DB[(Cơ sở dữ liệu CCTV)]
        MembersTable["Bảng members (Hồ sơ)"]
        FacesTable["Bảng member_faces (Vector 512D)"]
        LogsTable["Bảng activity_logs (Lịch sử)"]
        AlertsTable["Bảng security_alerts (Cảnh báo)"]
        DB --- MembersTable
        DB --- FacesTable
        DB --- LogsTable
        DB --- AlertsTable
    end

    FaceEmb --> VectorMatcher["Face Matcher (Cosine Similarity)"]
    FacesTable -. Nạp dữ liệu mẫu .-> VectorMatcher
    
    VectorMatcher --> Decision{"Độ tương đồng >= Ngưỡng?"}
    Decision -- Có --> Known["Gán nhãn: Tên thành viên gia đình"]
    Decision -- Không --> Stranger["Gán nhãn: Người lạ (Stranger)"]

    Known --> BehaviorEngine["Bộ máy phân tích hành vi & an toàn"]
    Stranger --> BehaviorEngine

    BehaviorEngine --> Loitering["Phát hiện lảng vảng (>30s)"]
    BehaviorEngine --> Intrusion["Xâm nhập khu vực cấm / nguy hiểm"]
    BehaviorEngine --> Fall["Phát hiện té ngã / sự cố"]

    BehaviorEngine -. Ghi nhận nhật ký .-> LogsTable
    BehaviorEngine -. Kích hoạt cảnh báo .-> AlertsTable

    Known --> Visualizer["Vẽ Bounding Box, TrackID, Nhãn, Quỹ đạo"]
    Stranger --> Visualizer
    Visualizer --> OutputVideo["Luồng Video Giám Sát Trực Quan / Web UI"]
```

---

## 2. Ánh xạ các thư mục trong mã nguồn

| Thư mục | Chức năng tương ứng trong hệ thống |
| :--- | :--- |
| `configs/` | Chứa cấu hình chung (`config.yaml`), tọa độ các khu vực cấm / nguy hiểm (`zones.json`) |
| `data/` | Lưu trữ tệp CSDL SQLite (`cctv_system.db`), ảnh khuôn mặt mẫu (`data/members/`), video CCTV (`data/evidences/`), ảnh chụp cảnh báo (`data/snapshots/`) |
| `docs/` | Tài liệu đặc tả chức năng, mô tả đề tài, tài liệu thiết kế database và kiến trúc |
| `src/database/` | ORM Models, kết nối CSDL, dịch vụ CRUD thành viên, quản lý vector và so khớp khuôn mặt |
| `src/preprocessing/`| Tiền xử lý benchmark video MOT17, MOT20 và chuẩn hóa frame |
| `src/detection/` | Phát hiện người (YOLO), phát hiện khuôn mặt, so sánh các phiên bản mô hình |
| `src/tracking/` | Thuật toán duy trì định danh đa đối tượng (ByteTrack / Sort) |
| `src/recognition/` | Trích xuất vector đặc trưng khuôn mặt (InsightFace/ArcFace) và tính toán khoảng cách vector |
| `src/behavior/` | Logic phát hiện hành vi: lảng vảng, đột nhập vùng cấm, phát hiện người lạ, té ngã |
| `src/pipeline/` | Đường ống kết nối liên hoàn toàn bộ luồng xử lý từ video đến cảnh báo |
| `src/ui/` | Giao diện điều khiển Streamlit giám sát trực tiếp, quản lý thành viên và xem nhật ký |
| `src/utils/` | Các hàm tiện ích bổ trợ vẽ hình, xuất video, logging |
| `scripts/` | Các kịch bản chạy độc lập: khởi tạo database (`init_database.py`), quản lý thành viên qua CLI (`manage_members.py`) |
| `tests/` | Bộ kiểm thử tự động (Unit Tests) cho các module |
