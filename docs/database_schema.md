# CƠ SỞ DỮ LIỆU QUẢN LÝ THÀNH VIÊN VÀ AN NINH GIA ĐÌNH

Hệ thống sử dụng cơ sở dữ liệu quan hệ (mặc định là **SQLite** tại `data/cctv_system.db`, có thể cấu hình chuyển sang **PostgreSQL** thông qua biến môi trường `DATABASE_URL` hoặc tệp cấu hình `configs/config.yaml`).

---

## 1. Sơ đồ thực thể quan hệ (ER Diagram)

```mermaid
erDiagram
    MEMBERS ||--o{ MEMBER_FACES : "sở hữu (1-N)"
    MEMBERS ||--o{ ACTIVITY_LOGS : "ghi nhận (1-N)"
    MEMBERS ||--o{ SECURITY_ALERTS : "liên quan (1-N)"

    MEMBERS {
        int id PK "Khóa chính tự tăng"
        string full_name "Họ và tên thành viên"
        string role "Vai trò: Bố, Mẹ, Con cái, Ông, Bà..."
        int age "Tuổi"
        string date_of_birth "Ngày sinh (YYYY-MM-DD)"
        string gender "Giới tính (Nam, Nữ, Khác)"
        string phone_number "Số điện thoại khẩn cấp"
        text safety_notes "Lưu ý an toàn: trẻ em, người già..."
        boolean is_active "Trạng thái kích hoạt"
        datetime created_at "Thời gian tạo"
        datetime updated_at "Thời gian cập nhật"
    }

    MEMBER_FACES {
        int id PK "Khóa chính tự tăng"
        int member_id FK "Liên kết với members.id (CASCADE)"
        string image_path "Đường dẫn tệp ảnh mẫu trên đĩa"
        blob embedding "Vector đặc trưng khuôn mặt (Float32 Binary)"
        int embedding_dim "Số chiều vector (512 cho ArcFace)"
        string model_name "Mô hình trích xuất (ArcFace / FaceNet)"
        float quality_score "Điểm chất lượng ảnh khuôn mặt"
        boolean is_primary "Ảnh đại diện chính"
        datetime created_at "Thời gian đăng ký"
    }

    ACTIVITY_LOGS {
        int id PK "Khóa chính tự tăng"
        string session_id "Phiên giám sát video"
        int track_id "TrackID từ module ByteTrack"
        int member_id FK "ID thành viên (NULL nếu là Người lạ)"
        string person_name "Tên thành viên / Người lạ"
        boolean is_stranger "True nếu là Người lạ (Stranger)"
        float confidence "Độ tin cậy nhận diện (Cosine Similarity)"
        string camera_id "Định danh camera giám sát"
        string location "Khu vực xuất hiện (Cổng, Phòng khách...)"
        datetime first_seen "Thời điểm xuất hiện lần đầu"
        datetime last_seen "Thời điểm xuất hiện lần cuối"
        float duration_seconds "Thời lượng xuất hiện (giây)"
        string snapshot_path "Ảnh chụp lưu vết"
    }

    SECURITY_ALERTS {
        int id PK "Khóa chính tự tăng"
        string alert_type "Loại cảnh báo: stranger_detected, loitering, zone_intrusion..."
        string severity "Mức độ: LOW, MEDIUM, HIGH, CRITICAL"
        int member_id FK "Thành viên liên quan (nếu có)"
        int track_id "TrackID liên quan"
        string camera_id "Camera phát hiện"
        string location "Khu vực xảy ra cảnh báo"
        text description "Nội dung mô tả chi tiết cảnh báo"
        string evidence_image_path "Đường dẫn ảnh bằng chứng vi phạm"
        string evidence_video_path "Clip video ngắn bằng chứng"
        boolean is_resolved "Đã xác nhận / xử lý chưa"
        datetime created_at "Thời gian phát sinh cảnh báo"
    }
```

---

## 2. Chi tiết các bảng dữ liệu

### 2.1. Bảng `members` (Hồ sơ thành viên gia đình)
Lưu trữ thông tin nhân thân và các lưu ý an toàn của từng cá nhân trong gia đình hoặc khách quen được phân quyền.

| Cột | Kiểu dữ liệu | Ràng buộc | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Định danh duy nhất của thành viên |
| `full_name` | VARCHAR(100) | NOT NULL, INDEX | Họ và tên đầy đủ |
| `role` | VARCHAR(50) | NOT NULL, INDEX | Vai trò (Bố, Mẹ, Con cái, Ông nội, Người giúp việc...) |
| `age` | INTEGER | NULLABLE | Tuổi |
| `date_of_birth` | VARCHAR(20) | NULLABLE | Ngày tháng năm sinh (định dạng `YYYY-MM-DD`) |
| `gender` | VARCHAR(20) | NULLABLE | Giới tính (Nam / Nữ / Khác) |
| `phone_number` | VARCHAR(20) | NULLABLE | Số điện thoại liên lạc khi có sự cố khẩn cấp |
| `safety_notes` | TEXT | NULLABLE | Hướng dẫn và lưu ý cảnh báo riêng (ví dụ: trẻ em không được ra ban công; người già có tiền sử té ngã) |
| `is_active` | BOOLEAN | DEFAULT TRUE, NOT NULL | Đang hoạt động hay tạm khóa |
| `created_at` | DATETIME | NOT NULL | Thời điểm tạo hồ sơ |
| `updated_at` | DATETIME | NOT NULL | Thời điểm cập nhật hồ sơ gần nhất |

### 2.2. Bảng `member_faces` (Ảnh mẫu & Vector đặc trưng khuôn mặt)
Một thành viên có thể đăng ký nhiều góc chụp ảnh mẫu (chính diện, nghiêng trái, nghiêng phải, có kính/không kính) để tăng độ bền vững khi nhận diện từ CCTV.

| Cột | Kiểu dữ liệu | Ràng buộc | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Mã định danh mẫu khuôn mặt |
| `member_id` | INTEGER | FK -> `members.id`, ON DELETE CASCADE | Thành viên sở hữu ảnh |
| `image_path` | VARCHAR(255) | NOT NULL | Đường dẫn file ảnh được lưu trữ tại `data/members/{member_id}/...` |
| `embedding` | BLOB | NOT NULL | Vector đặc trưng (mảng NumPy float32 được tuần tự hóa dạng nhị phân, chuẩn hóa L2) |
| `embedding_dim` | INTEGER | DEFAULT 512, NOT NULL | Số chiều vector đặc trưng (512 với InsightFace ArcFace) |
| `model_name` | VARCHAR(50) | DEFAULT 'insightface-arcface', NOT NULL | Tên kiến trúc mô hình trích xuất đặc trưng |
| `quality_score` | FLOAT | NULLABLE | Điểm đánh giá chất lượng ảnh mẫu |
| `is_primary` | BOOLEAN | DEFAULT FALSE, NOT NULL | Đánh dấu ảnh khuôn mặt đại diện chính |
| `created_at` | DATETIME | NOT NULL | Thời điểm đăng ký ảnh mẫu |

### 2.3. Bảng `activity_logs` (Nhật ký xuất hiện & Di chuyển)
Ghi nhận mọi lần đối tượng (người nhà hoặc người lạ) xuất hiện trong tầm quan sát của camera.

| Cột | Kiểu dữ liệu | Ràng buộc | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Mã nhật ký |
| `session_id` | VARCHAR(64) | NULLABLE, INDEX | ID phiên phân tích luồng video |
| `track_id` | INTEGER | NOT NULL, INDEX | ID theo dõi liên tục qua các frame từ ByteTrack |
| `member_id` | INTEGER | FK -> `members.id`, ON DELETE SET NULL | Khóa ngoại tới thành viên; `NULL` nếu là Người lạ |
| `person_name` | VARCHAR(100) | DEFAULT 'Stranger', NOT NULL | Tên thành viên hoặc nhãn 'Stranger' |
| `is_stranger` | BOOLEAN | DEFAULT FALSE, NOT NULL, INDEX | Cờ phân biệt nhanh người nhà / người lạ |
| `confidence` | FLOAT | DEFAULT 0.0, NOT NULL | Độ tương đồng Cosine Similarity khi so khớp |
| `camera_id` | VARCHAR(50) | NOT NULL | Tên camera ghi nhận |
| `location` | VARCHAR(100) | NULLABLE | Tên khu vực (Cổng chính, Phòng khách, Ban công...) |
| `first_seen` | DATETIME | NOT NULL, INDEX | Thời điểm bắt đầu thấy đối tượng |
| `last_seen` | DATETIME | NOT NULL | Thời điểm kết thúc thấy đối tượng |
| `duration_seconds` | FLOAT | DEFAULT 0.0, NOT NULL | Thời gian xuất hiện (giây) |
| `snapshot_path` | VARCHAR(255) | NULLABLE | Ảnh chụp khoảnh khắc nhận diện rõ nhất |

### 2.4. Bảng `security_alerts` (Cảnh báo an ninh & Hành vi bất thường)
Ghi nhận các sự kiện vi phạm hoặc bất thường được thuật toán phát hiện theo thời gian thực.

| Cột | Kiểu dữ liệu | Ràng buộc | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Mã cảnh báo |
| `alert_type` | VARCHAR(50) | NOT NULL, INDEX | Loại cảnh báo: `stranger_detected`, `loitering`, `zone_intrusion`, `fall_detected`, `curfew_violation` |
| `severity` | VARCHAR(20) | DEFAULT 'MEDIUM', NOT NULL | Mức độ cảnh báo: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` |
| `member_id` | INTEGER | FK -> `members.id`, ON DELETE SET NULL | Thành viên liên quan (ví dụ: cảnh báo trẻ nhỏ đi lại ban công) |
| `track_id` | INTEGER | NULLABLE | Track ID của đối tượng gây cảnh báo |
| `camera_id` | VARCHAR(50) | NOT NULL | Tên camera phát hiện |
| `location` | VARCHAR(100) | NULLABLE | Vị trí xảy ra sự kiện |
| `description` | TEXT | NOT NULL | Nội dung mô tả chi tiết của cảnh báo |
| `evidence_image_path`| VARCHAR(255) | NULLABLE | Đường dẫn ảnh chụp bằng chứng vi phạm |
| `evidence_video_path`| VARCHAR(255) | NULLABLE | Đường dẫn clip ngắn ghi lại sự kiện |
| `is_resolved` | BOOLEAN | DEFAULT FALSE, NOT NULL | Trạng thái xử lý của gia chủ |
| `created_at` | DATETIME | NOT NULL, INDEX | Thời điểm phát sinh sự cố |

---

## 3. Cơ chế Lưu trữ và So khớp Vector Đặc trưng (Embedding Matching)

1. **Chuẩn hóa vector**: Mọi vector đặc trưng $E \in \mathbb{R}^{512}$ trích xuất từ ArcFace đều được chuẩn hóa độ dài đơn vị:
   $$\hat{E} = \frac{E}{\|E\|_2}$$
2. **Lưu trữ**: Vector được chuyển đổi sang kiểu `np.float32` và lưu dưới dạng chuỗi byte nhị phân thô (`np.ndarray.tobytes()`) trong trường `BLOB` của cơ sở dữ liệu. Cách lưu này tương thích với cả SQLite và PostgreSQL, giúp tiết kiệm bộ nhớ và đạt tốc độ đọc/ghi cao nhất.
3. **So khớp Cosine Similarity**:
   Khi phát hiện khuôn mặt $Q$ trong luồng video:
   $$\text{Score}(Q, D) = \frac{Q \cdot D}{\|Q\|_2 \cdot \|D\|_2}$$
   - Nếu $\max(\text{Score}) \ge \text{Threshold}$ (ví dụ $0.55$): Đối tượng được gán danh tính của thành viên tương ứng.
   - Nếu $\max(\text{Score}) < \text{Threshold}$: Gán nhãn **Người lạ (Stranger)** và kích hoạt logic giám sát lảng vảng / đột nhập.
