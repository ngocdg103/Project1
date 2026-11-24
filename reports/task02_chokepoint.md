# Task 02 — ChokePoint và Person Detection

## 1. Trạng thái

**DONE.** Đợt kiểm thử lấy mẫu dùng 534 frame thuộc 3 session và 9 luồng camera, xuất 580 detection và 108 crop. Baseline và regression MOT17 có đầu ra trùng từng byte.

## 2. Kiểm tra codebase và baseline

Repo ở nhánh `main`. Trước khi thực hiện, `README.md`, `.gitignore` và `requirements.txt` đã có thay đổi. Các thư mục cấu hình, tài liệu, test và module cơ sở dữ liệu cũng có tệp chưa được theo dõi. Không tìm thấy `AGENTS.md` tại repo và các thư mục cha của dự án. Pipeline hiện hành gồm bộ tiền xử lý MOT17/MOT20, script YOLO, script đánh giá MOT17 và CLI quản lý thành viên. Tracking, recognition, behavior và UI đang ở mức cấu trúc module.

Kiểm thử dùng Python 3.14.2, OpenCV 4.13.0, Ultralytics 8.4.190, PyTorch 2.11.0+cpu, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1 và SQLAlchemy 2.0.49. Lệnh `python` trên PATH của phiên Windows trỏ tới alias không chạy được, nên các phép thử dùng trực tiếp Python 3.14 đã cài đặt. Chạy CPU với 4 luồng PyTorch.

Bounding box trên video MOT17 đến từ `model.predict` và được vẽ bằng `Results.plot()`. Đây là YOLO11n detect, checkpoint pretrained trên COCO `yolo11n.pt`, với 80 class và class `0 = person`. Metadata checkpoint ghi Ultralytics 8.2.100 và cấu hình train `coco.yaml`. SHA-256 từ tệp đã dùng là `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Mô hình và weights được tái sử dụng trực tiếp. [Tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11)

MOT17 đọc video bằng OpenCV. Ultralytics nhận ảnh BGR 8-bit, chuyển RGB, letterbox với `imgsz=640`, chuẩn hóa tensor và đưa box về kích thước gốc. Cấu hình inference đã kiểm tra gồm `conf=0.25`, NMS IoU `0.70`, `rect=True` và tối đa 300 box mỗi frame. `configs/config.yaml` hiện chứa ngưỡng dự kiến `0.35/0.45` và pipeline legacy đang lấy giá trị từ script cùng mặc định Ultralytics.

Bộ tiền xử lý tạo MP4 theo FPS trong `seqinfo.ini` và chuyển `gt.txt` thành CSV với nhãn người đi bộ và visibility dương. Bộ đánh giá độc lập đọc prediction và CSV nhãn, rồi ghép box một-một theo IoU ≥ 0.50 bằng Hungarian. Video và CSV legacy xuất vào `results/`. Baseline được chạy trong thư mục output riêng để bảo toàn kết quả có sẵn.

| Phép thử trước thay đổi | Kết quả |
| --- | --- |
| Ảnh JPEG tách từ video, chỉ cung cấp ảnh cho YOLO | 10 detection, confidence 0.253–0.854 |
| `MOT17-02-FRCNN` | 600 frame, 5.791 detection, 95,70 s, 6,27 FPS |
| Đánh giá legacy | TP 4.518, FP 1.273, FN 8.612, precision 0,7802, recall 0,3441, F1 0,4776 |

| Module | Trạng thái ban đầu | Có thể tái sử dụng | Thay đổi và lý do |
| --- | --- | --- | --- |
| YOLO11n, weights, thư viện tiền/hậu xử lý | Inference đang chạy | Có | Tách lời gọi predict thành detector dùng chung |
| Đọc video MOT17 và vẽ legacy | Đọc qua OpenCV, vẽ qua Ultralytics | Có | Đọc bằng `VideoSource`, giữ cách vẽ để so sánh regression |
| Tiền xử lý và đánh giá MOT17 | Đã có chuyển MP4, TXT và tính IoU | Có | Thêm tham số root cho tiền xử lý, giữ phần đánh giá |
| Đọc dữ liệu ChokePoint | Chưa có | Dùng cấu trúc frame và detector chung | Thêm index ảnh theo camera, kiểm kê và giải nén |
| XML và xuất ChokePoint | Chưa có | Dùng box đã scale về ảnh nguồn | Thêm parser riêng, log frame, crop, MP4 và mẫu |

## 3. Dữ liệu ChokePoint

Tìm thấy `groundtruth.tar.xz` và XML đã giải nén trong Downloads. Ba gói ảnh P1E không xuất hiện trong các thư mục đã dò. Tệp tải dở tìm thấy có header ZIP và tên mục `Anomaly-Videos-Part-1/`. Ba gói P1E được lấy từ bản phát hành ChokePoint trên Zenodo và đối chiếu MD5 của nhà phát hành. Mỗi gói session được giải nén qua staging vào `datasets/ChokePoint/images/<session>/`. Gói gốc gồm ba `.tar.xz` camera ở cấp ngoài. Dung lượng khả dụng ban đầu khoảng 644 GB, và trình giải nén kiểm tra dung lượng trước mỗi tầng. [Bản phát hành ChokePoint](https://zenodo.org/records/815657)

Phạm vi kiểm kê gồm 3 session, 3 camera và 9 sequence camera. Toàn bộ 21.387 ảnh là JPEG 800 × 600, decode thành công. Tên ảnh có 8 chữ số và loader sắp xếp theo giá trị nguyên. Khoảng trống trong dãy số được kiểm tra với XML.

| Session | Ảnh C1 | Ảnh C2 | Ảnh C3 | Tổng ảnh | ID đầu–cuối |
| --- | ---: | ---: | ---: | ---: | --- |
| P1E_S1 | 2.292 | 2.292 | 2.292 | 6.876 | 00000000–00004409 |
| P1E_S2 | 2.369 | 2.369 | 2.369 | 7.107 | 00000000–00004392 |
| P1E_S3 | 2.468 | 2.468 | 2.468 | 7.404 | 00000000–00004518 |

Mỗi thư mục camera có `all_file.txt` và `bg_img.txt`. Cả 9 danh sách `all_file.txt` trùng chính xác về tên và thứ tự số với JPEG. Mỗi `bg_img.txt` liệt kê 100 ảnh riêng biệt và tất cả ảnh đều có mặt. Hai tệp chứa danh sách tên ảnh. [Kiểm tra danh sách ảnh](../outputs/ChokePoint/inventory/release_manifests.json)

Nguồn công bố ghi 30 FPS. Cấu hình phát MP4 thử nghiệm là 30 FPS. MP4 mẫu hiển thị liên tiếp từng ảnh được chọn theo bước lấy mẫu, còn FPS xử lý lấy từ đồng hồ của pipeline. [ChokePoint Dataset của NICTA](https://arma.sourceforge.net/chokepoint/)

MOT17-02-FRCNN quay không gian ngoài trời ở 1.920 × 1.080, với nhiều người trải khắp khung hình. ChokePoint quay từ các góc cố định quanh cửa và hành lang trong nhà. Người đi từ cuối hành lang tối đến vùng sáng gần camera, nên kích thước người trong khung thay đổi rõ và khung cửa thường che một phần cơ thể.

C1 hướng dọc hành lang và cho thấy mặt rõ hơn khi người tiến gần cửa, chẳng hạn S1 C1 frame `00000659`. S1 C1 frame `00000132` cho thấy một phần người sau cửa nhưng YOLO trả về 0 box, trong khi frame `00000172` phát hiện người ở xa. Frame `00000252` có hai người quan sát được và hai box. C3 quan sát chéo lối ra nên thường thấy mặt nghiêng hoặc người bị cửa che, như S2 C3 frame `00001334`. C1 là lựa chọn đầu tiên để xem chất lượng mặt ở gần. Các crop C2 có thể bổ sung góc nhìn và cần lọc lỗi vùng nền. Những ảnh đã xem cho thấy chất lượng thay đổi rõ theo vị trí người và camera, nên chưa đủ cơ sở để xếp hạng chất lượng ảnh toàn bộ theo session.

## 4. Ground truth XML

Các tệp XML dùng `<!DOCTYPE GroundTruth>` và root `<dataset name="P1E_S1_C1">`. Mỗi phần tử `<frame number="00000233">` có thể chứa `<person id="0003">` với `<leftEye x="..." y="..."/>` và `<rightEye x="..." y="..."/>`. Frame trống biểu diễn không có nhãn mắt. `deleted="true"` đánh dấu hai frame trong `P1E_S3_C2`. Mối liên kết dùng root/sequence name và so khớp nguyên chuỗi `frame.number == image.stem`. Các trường này mô tả danh tính và vị trí mắt, nên phép đo Person Detection toàn thân cần bộ nhãn riêng.

Cả 9 XML đều hợp lệ. Có 21.387 mục frame, 11.476 frame trống về nhãn mắt và 2 frame mang cờ deleted. Toàn bộ 21.387 ảnh có mục frame tương ứng. Hai frame có cờ deleted trong S3 C2 là `00001617` và `00001618`. Cả hai vẫn có JPEG 800 × 600 đọc được. Parser giữ cờ XML cùng đường dẫn ảnh, còn bộ đọc ảnh xử lý chúng như frame nguồn. Phát hiện 0 ảnh thiếu, 0 ảnh dư và 0 ID frame hoặc annotation trùng. 9.909 annotation người–mắt hợp lệ đều liên kết được với ảnh. Số annotation không hợp lệ là 0. Tọa độ mắt nằm trong khoảng x 16–793 và y 145–541, đều trong ảnh nguồn.

| Session | Nhãn C1 | Nhãn C2 | Nhãn C3 | Tổng nhãn | ID khác nhau |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1E_S1 | 1.382 | 1.073 | 453 | 2.908 | 25 |
| P1E_S2 | 1.438 | 1.135 | 836 | 3.409 | 25 |
| P1E_S3 | 1.407 | 1.256 | 929 | 3.592 | 25 |

S1, S2, S3 có cùng 25 ID và mỗi cặp session giao nhau đủ 25 ID. Dùng S1 để enrollment, S2 để chọn ngưỡng và S3 để test là cách chia theo buổi quay cho bài toán nhận diện danh tính đã đăng ký. Cần thêm người ngoài nhóm enrollment để đo khả năng từ chối người lạ. Các camera quan sát cùng buổi quay nên giữ nguyên nhóm session khi chia dữ liệu.

## 5. Thay đổi mã nguồn

| File | Hành động | Nội dung và lý do |
| --- | --- | --- |
| `src/detection/person_detector.py` | CREATED | Tái sử dụng inference YOLO và chuẩn hóa các box hợp lệ cùng crop |
| `src/preprocessing/frame_sources.py` | CREATED | Dùng `FrameData` cho ảnh, video và camera, giữ metadata luồng |
| `src/preprocessing/chokepoint_annotations.py` | CREATED | Kiểm tra XML và liên kết ảnh, xuất JSON độc lập |
| `src/preprocessing/chokepoint_archives.py` | CREATED | Kiểm tra gói lồng nhau và giải nén an toàn vào thư mục mới |
| `src/preprocessing/chokepoint_inventory.py` | CREATED | Kiểm kê và decode ảnh, ghi ID, định dạng, kích thước và lỗi |
| `src/pipeline/person_detection.py` | CREATED | CLI, trực quan hóa, thống kê và xuất theo từng luồng |
| `tests/test_chokepoint.py` | CREATED | Fixture tổng hợp cho parser, loader, crop, archive và pipeline |
| `src/detection/detect_people.py` | MODIFIED | Sử dụng detector và nguồn video chung qua entry point cũ |
| `src/preprocessing/preprocess_mot17.py` | MODIFIED | Cấu hình root và thư mục đầu ra qua CLI |
| `README.md`, `.gitignore` | MODIFIED | Hướng dẫn và bỏ qua dữ liệu, media, weights và output cục bộ |
| `src/detection/compare_detection.py`, `yolo11n.pt` | REUSED | Giữ evaluator và checkpoint của baseline |

Pipeline mới dùng các dependency dự án đã có. Dữ liệu, crop và kết quả thực nghiệm nằm trong các thư mục Git bỏ qua. Repo đã theo dõi checkpoint và một số media legacy từ trước. Các mẫu ChokePoint được lưu cục bộ trong phạm vi nghiên cứu.

## 6. Kết quả triển khai

Luồng ảnh được định danh bằng session, sequence và camera. Loader xếp frame theo số, giữ nguyên ID gốc và ghi ảnh không đọc được vào `frames.csv`. Detector lọc class person, cắt box tại mép ảnh và loại box suy biến. Visualizer vẽ box cùng confidence, session, camera, frame và FPS. Crop lấy lát cắt từ ảnh nguồn và lưu theo giới hạn mỗi luồng khi được bật. Cột `crop_path` trong dự đoán liên kết về frame và detection. ID detection chỉ có nghĩa trong một frame.

## 7. Kết quả kiểm thử

| Phép thử | Kỳ vọng | Kết quả | Trạng thái |
| --- | --- | --- | --- |
| unittest discover | Parser, loader, thứ tự và metadata, ảnh lỗi, box, crop, tích hợp output và archive | 15/15 gồm 10 test Task 02 và 5 test DB hiện có | PASS |
| Inference ảnh MOT17 không có annotation | Có box dự đoán | 10 box trên một JPEG | PASS |
| Smoke P1E_S1_C1 | YOLO và toàn bộ output hoạt động độc lập với XML | 10 ảnh, 7 detection, 3 frame không detection, 6 crop, MP4 đọc lại đủ 10 frame | PASS |
| Tích hợp ChokePoint | MP4 tách riêng, CSV khớp theo frame, crop đọc được và box hợp lệ | 534 frame mẫu trên 9 luồng S1–S3 | PASS |
| P1E_S1_C2 thử cấu hình | So sánh lại chính xác cùng danh sách frame | Hai lượt trên cùng 58 frame | PASS |
| CLI nguồn MOT17 và video | Xuất inference từ nguồn video qua luồng chung | Mỗi lượt 3 frame, 29 detection | PASS |
| Quan hệ XML và ảnh | Liên kết đúng sequence và ID gốc | Đối chiếu toàn bộ 9 sequence, giữ hai cờ deleted cùng ảnh khớp | PASS |
| Regression MOT17 | Đầu ra trước và sau đồng nhất | 3 đầu ra detector/evaluator và 6 đầu ra preprocessing trùng SHA-256 | PASS |
| Tính điểm Person Detection ChokePoint | Cần nhãn toàn thân | XML chỉ có nhãn mắt | SKIPPED |

## 8. Hiệu năng theo camera

Đợt kiểm thử lấy mẫu dùng 4 luồng CPU, `conf 0.25`, `imgsz 640`, NMS IoU 0.70, bước lấy mẫu 40, tối đa 60 ảnh mỗi luồng. Bảng gồm 534/21.387 ảnh. Mỗi camera S1 có 58 ảnh được lấy mẫu và mỗi camera S2/S3 có 60 ảnh. Thời gian end-to-end gồm đọc, dự đoán, vẽ và ghi các đầu ra. FPS inference tính từ tổng thời gian gọi detector và chuẩn hóa box.

| Sequence | Đầu vào | Xử lý | Lỗi | Detection | Frame có detection | Frame không detection | Confidence TB | Giây | FPS inference | FPS end-to-end | Crop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1E_S1_C1 | 58 | 58 | 0 | 55 | 52 | 6 | 0,878 | 10,18 | 6,70 | 5,70 | 12 |
| P1E_S1_C2 | 58 | 58 | 0 | 113 | 58 | 0 | 0,598 | 7,03 | 10,32 | 8,25 | 12 |
| P1E_S1_C3 | 58 | 58 | 0 | 27 | 26 | 32 | 0,912 | 6,99 | 10,22 | 8,30 | 12 |
| P1E_S2_C1 | 60 | 60 | 0 | 48 | 45 | 15 | 0,873 | 11,37 | 6,62 | 5,28 | 12 |
| P1E_S2_C2 | 60 | 60 | 0 | 121 | 59 | 1 | 0,579 | 13,75 | 5,41 | 4,36 | 12 |
| P1E_S2_C3 | 60 | 60 | 0 | 30 | 29 | 31 | 0,902 | 21,58 | 3,26 | 2,78 | 12 |
| P1E_S3_C1 | 60 | 60 | 0 | 47 | 47 | 13 | 0,887 | 12,60 | 5,84 | 4,76 | 12 |
| P1E_S3_C2 | 60 | 60 | 0 | 106 | 58 | 2 | 0,591 | 12,56 | 6,03 | 4,78 | 12 |
| P1E_S3_C3 | 60 | 60 | 0 | 33 | 33 | 27 | 0,904 | 8,60 | 9,18 | 6,98 | 12 |

## 9. Regression MOT17

MOT17 chạy lại qua detector và video loader dùng chung. 600 frame và 5.791 detection trong 78,43 s, tương đương 7,65 FPS trong lần chạy đó. SHA-256 của MP4, `predictions.csv` và `evaluation.csv` trùng baseline. Ba video và ba CSV tạo bởi bộ tiền xử lý từ MOT17 ảnh gốc cũng trùng từng byte giữa bản trước và bản sau. Thời gian hai lần chạy dùng làm số đo thực tế trên máy, với tải nền và khởi tạo thư viện có thể khác nhau.

## 10. Demo và output

- Video mẫu [S1 C1](../outputs/ChokePoint/demo/P1E_S1/P1E_S1_C1/annotated.mp4), [S2 C2](../outputs/ChokePoint/demo/P1E_S2/P1E_S2_C2/annotated.mp4), [S3 C3](../outputs/ChokePoint/demo/P1E_S3/P1E_S3_C3/annotated.mp4). Toàn bộ 9 luồng ở [thư mục demo](../outputs/ChokePoint/demo/).
- Dữ liệu xuất gồm [CSV dự đoán S1 C1](../outputs/ChokePoint/demo/P1E_S1/P1E_S1_C1/predictions.csv), [log theo frame](../outputs/ChokePoint/demo/P1E_S1/P1E_S1_C1/frames.csv), [annotation JSON đã liên kết ảnh](../outputs/ChokePoint/annotations/annotations.json) và [kiểm kê ảnh](../outputs/ChokePoint/inventory/all.json).
- Các mẫu gồm [người ở gần](../outputs/ChokePoint/quality_samples/near_P1E_S1_C1_00000659_annotated.jpg), [người ở xa](../outputs/ChokePoint/quality_samples/far_detected_P1E_S1_C1_00000172_annotated.jpg), [hai người trong frame](../outputs/ChokePoint/quality_samples/two_people_P1E_S1_C1_00000252_annotated.jpg), [bị che một phần](../outputs/ChokePoint/quality_samples/partly_hidden_P1E_S2_C3_00001334_annotated.jpg), [bỏ sót người sau cửa](../outputs/ChokePoint/quality_samples/far_occluded_miss_P1E_S1_C1_00000132_annotated.jpg), [cảnh trống](../outputs/ChokePoint/quality_samples/empty_P1E_S1_C1_00000000_annotated.jpg) và [một người ở S3](../outputs/ChokePoint/quality_samples/s3_single_P1E_S3_C1_00000576_annotated.jpg). Ảnh nguồn nằm trong [thư mục ảnh đại diện](../outputs/ChokePoint/quality_samples/).
- Lỗi nền đã xem ở [frame mặc định](../outputs/ChokePoint/quality_samples/c2_background_base_P1E_S1_C2_00000000_annotated.jpg), đối chiếu với [confidence 0.60](../outputs/ChokePoint/quality_samples/c2_background_conf060_P1E_S1_C2_00000000_annotated.jpg) và [imgsz 800](../outputs/ChokePoint/quality_samples/c2_background_img800_P1E_S1_C2_00000000_annotated.jpg).
- [Person crops S1 C1](../outputs/ChokePoint/demo/P1E_S1/P1E_S1_C1/person_crops/), [smoke ChokePoint](../outputs/ChokePoint/smoke/P1E_S1_C1/annotated.mp4), [baseline MOT17](../outputs/MOT17/baseline/detection_visualization.mp4) và [regression MOT17](../outputs/MOT17/regression/detection_visualization.mp4).

Ví dụ chạy lại một camera vào thư mục mới.

```powershell
python -m src.pipeline.person_detection --dataset chokepoint --root datasets/ChokePoint/images --session P1E_S1 --camera C1 --limit 60 --stride 40 --output-fps 30 --output outputs/ChokePoint/replay_s1_c1 --save-crops --max-crops 12 --device cpu --cpu-threads 4
```

## 11. Hạn chế

Trên S1 C2 frame `00000000`, mô hình gán nhầm ghế văn phòng ở phòng bên trái thành person. Hai lần chạy lại trên cùng 58 frame cho phép kiểm tra tác động của confidence và kích thước inference. ROI dùng để đếm lỗi lặp lại trên vùng ghế gồm `90 < x1 < 170`, `x2 < 220` và `140 < y1 < 220`, với tọa độ theo ảnh gốc.

| Cấu hình S1 C2 | Detection | Box trong ROI ghế | Frame có detection |
| --- | ---: | ---: | ---: |
| `conf 0.25`, `imgsz 640` | 113 | 70 | 58 |
| `conf 0.60`, `imgsz 640` | 41 | 0 | 38 |
| `conf 0.25`, `imgsz 800` | 43 | 0 | 39 |

Cả hai cấu hình thử nghiệm loại bỏ box trong ROI này. Ngưỡng 0.60 cũng bỏ hai box ngoài ROI có confidence lần lượt khoảng 0.43. Việc tăng `imgsz` thay đổi tập box ngoài ROI dù tổng số box ngoài ROI bằng với baseline. Bảng chỉ phản ánh 58 frame của một camera và không đủ để chọn mặc định chung. Đợt kiểm thử lấy mẫu dùng cấu hình baseline.

Chỉ số confidence mô tả điểm số do mô hình trả về. IoU, precision, recall, F1, AP, FP và FN cho ChokePoint cần tập nhãn toàn thân được kiểm tra thủ công. Các kết quả MOT17 dùng quy tắc evaluator có sẵn trong dự án. Nguồn webcam trực tiếp chưa được thử trên thiết bị.

## 12. Đề xuất bước tiếp theo

Đánh giá Face Detection và chất lượng mặt trên crop đã xuất, phân tầng theo camera, kích thước mặt, góc quay, ánh sáng và che khuất. Ưu tiên tập mẫu đại diện từ cả ba session. So sánh cùng một người qua các session, rồi dùng thêm video tại bối cảnh gia đình với sự đồng ý của người tham gia để đánh giá chất lượng và bài toán người lạ. Nếu cần đo Person Detection định lượng, gán box toàn thân thủ công trên mẫu bao phủ vị trí xa, cửa ra vào, che khuất, nhiều người và cảnh trống.

ChokePoint được phát hành bởi NICTA. Tham chiếu bài báo của Y. Wong, S. Chen, S. Mau, C. Sanderson và B.C. Lovell, *Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition*, IEEE Biometrics Workshop, CVPR Workshops, 2011, trang 81–88. [ChokePoint Dataset và điều kiện sử dụng](https://arma.sourceforge.net/chokepoint/)

## 13. Video toàn bộ frame

Bổ sung 9 MP4 gốc và 9 MP4 demo, bao phủ đủ 21.387 ảnh theo thứ tự gốc của từng camera. Mỗi MP4 có độ phân giải 800 × 600, tốc độ phát 30 FPS. MP4 gốc dùng OpenCV và codec `mp4v` như bộ tiền xử lý MOT17/MOT20. Tệp `frames.csv` cạnh mỗi MP4 gốc ánh xạ vị trí video, tính từ 1, về ID JPEG. Demo vẽ box cùng confidence trên frame có detection và giữ đủ 7.199 frame có 0 detection.

Suy luận chạy trên từng JPEG nguồn theo đúng thứ tự đã mã hóa MP4, giữ chất lượng ảnh đầu vào và ID gốc. Toàn bộ clip xuất 14.805 detection với checkpoint `yolo11n.pt` và `conf=0.25`. Có 2 luồng chạy CPU với batch 4 và 7 luồng chạy CUDA trên GTX 1650 Ti với batch 8. Bản PyTorch CUDA được cài cục bộ cho lần chạy này. [PyTorch CUDA 12.8](https://pytorch.org/get-started/previous-versions/)

C1 và C3 dùng `imgsz=640`. C2 dùng `imgsz=800` dựa trên phép thử cùng 20 ảnh mỗi session ở C2. Số box trong vùng ghế giảm từ 75 xuống 1 trên tổng 60 ảnh thử. Các box trong video là dự đoán của YOLO và có thể vẫn nhầm hoặc bỏ sót người.

| Luồng | Frame mỗi MP4 | Thời lượng | Detection | Frame có detection | MP4 gốc | Video demo |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| P1E_S1_C1 | 2.292 | 76,40 s | 2.056 | 1.922 | [MP4](../data/evidences/ChokePoint/P1E_S1_C1/P1E_S1_C1.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S1_C1/annotated.mp4) |
| P1E_S1_C2 | 2.292 | 76,40 s | 1.716 | 1.575 | [MP4](../data/evidences/ChokePoint/P1E_S1_C2/P1E_S1_C2.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S1_C2/annotated.mp4) |
| P1E_S1_C3 | 2.292 | 76,40 s | 1.106 | 1.062 | [MP4](../data/evidences/ChokePoint/P1E_S1_C3/P1E_S1_C3.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S1_C3/annotated.mp4) |
| P1E_S2_C1 | 2.369 | 78,97 s | 2.030 | 1.936 | [MP4](../data/evidences/ChokePoint/P1E_S2_C1/P1E_S2_C1.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S2_C1/annotated.mp4) |
| P1E_S2_C2 | 2.369 | 78,97 s | 1.682 | 1.582 | [MP4](../data/evidences/ChokePoint/P1E_S2_C2/P1E_S2_C2.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S2_C2/annotated.mp4) |
| P1E_S2_C3 | 2.369 | 78,97 s | 1.178 | 1.142 | [MP4](../data/evidences/ChokePoint/P1E_S2_C3/P1E_S2_C3.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S2_C3/annotated.mp4) |
| P1E_S3_C1 | 2.468 | 82,27 s | 2.046 | 2.015 | [MP4](../data/evidences/ChokePoint/P1E_S3_C1/P1E_S3_C1.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S3_C1/annotated.mp4) |
| P1E_S3_C2 | 2.468 | 82,27 s | 1.670 | 1.636 | [MP4](../data/evidences/ChokePoint/P1E_S3_C2/P1E_S3_C2.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S3_C2/annotated.mp4) |
| P1E_S3_C3 | 2.468 | 82,27 s | 1.321 | 1.318 | [MP4](../data/evidences/ChokePoint/P1E_S3_C3/P1E_S3_C3.mp4) | [Demo](../outputs/ChokePoint/full_demo/P1E_S3_C3/annotated.mp4) |

Đối chiếu cả 18 MP4 với danh sách JPEG và log theo từng frame. Kiểm tra số frame, FPS, thứ tự ID, số detection và đọc lại các frame đầu, giữa, cuối cùng các mẫu có hoặc không có box trong từng video. 17/17 unit test đạt, gồm kiểm thử thứ tự khi suy luận batch và kiểm thử chuyển MP4. Ba frame đầu của MOT17-02-FRCNN cho 29 detection giống baseline.

[Bảng kết quả từng video](../outputs/ChokePoint/full_video_manifest.json) · [Lệnh tạo lại MP4 và chạy demo](../README.md#chuyển-toàn-bộ-ảnh-thành-mp4-và-xuất-video-demo)
