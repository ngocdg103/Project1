# Task 03 — Face Detection và đánh giá chất lượng khuôn mặt

## 1. Trạng thái

**DONE.** Đã xử lý đủ 21.387 frame ở cả hai nhánh SCRFD và xác minh 9 video. Kết quả kiểm thử, thử nghiệm và output chỉ lưu cục bộ.

## 2. Baseline và môi trường

Task 02 có đủ 9 MP4 gốc, 9 video minh họa, 9 tệp prediction và 9 log theo frame. Kiểm đếm lại được 21.387 frame, 14.805 dự đoán người, 108 crop mẫu và 9.909 nhãn mắt. YOLO11n xuất box class 0 theo tọa độ JPEG nguồn. Crop người lấy trực tiếp từ JPEG trước khi vẽ và detection ID được cấp lại ở từng frame.

Môi trường kiểm thử gồm Python 3.14.2, OpenCV 4.13.0, Ultralytics 8.4.190, PyTorch 2.11.0+cpu, ONNX Runtime 1.31.1 và Matplotlib 3.10.8. ONNX Runtime liệt kê Azure và CPU provider. SCRFD chạy bằng CPUExecutionProvider, batch 1. Máy có GTX 1650 Ti và bản PyTorch CUDA riêng từ Task 02. Provider CUDA của ONNX Runtime chưa có trong môi trường này.

Baseline đạt 17/17 test. Task 02 dùng yolo11n.pt, confidence 0,25, NMS IoU mặc định 0,70, kích thước 640 cho C1/C3 và 800 cho C2. Các giá trị 0,35/0,45 trong configs/config.yaml thuộc cấu hình hệ thống dự kiến. Task 03 thêm cấu hình riêng và giữ hành vi mặc định của Person Detection.

Git đang theo dõi checkpoint YOLO và một số video, annotation legacy từ trước. Các checkpoint mới trong models/ và toàn bộ kết quả Task 03 trong outputs/ thuộc diện bỏ qua. Kiểm tra và thực nghiệm thực hiện cục bộ.

## 3. Lựa chọn detector

| Mô hình | Khả năng và runtime | Kiểm tra trong dự án |
| --- | --- | --- |
| SCRFD-500M | Ba stride cho mặt ở các kích thước khác nhau, nhiều box và 5 landmark qua ONNX | Chọn det_500m.onnx, 2.524.817 byte. Smoke ảnh S1 C1 00000659 cho box hợp lệ, confidence 0,817 và 5 điểm. |
| YuNet 2023mar | 5 landmark, NMS nhiều mặt, OpenCV DNN CPU, checkpoint 232.589 byte | Cùng ảnh cho confidence 0,943. Khoảng 67 ms sau warm-up tại 800 × 600. |
| RetinaFace | 5 landmark trong cấu hình chuẩn, có biến thể MobileNet/ResNet với chi phí khác nhau | So sánh theo tài liệu upstream. Chưa chạy checkpoint RetinaFace trong thí nghiệm này. |

SCRFD mất khoảng 39–48 ms trong hai lượt ONNX ở 640 × 480 trên ảnh smoke. Kích thước và phạm vi đo khác phép gọi YuNet, nên các số này chỉ xác nhận khả năng tích hợp. Chọn SCRFD theo ưu tiên thực nghiệm và đánh giá mặt nhỏ, mặt nghiêng trên ChokePoint qua hai nhánh A/B. SHA-256 SCRFD là `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`. Trọng số InsightFace và ChokePoint dùng trong phạm vi nghiên cứu phi thương mại. [SCRFD và benchmark upstream](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) · [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) · [YuNet và giấy phép MIT](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [ChokePoint](https://arma.sourceforge.net/chokepoint/)

## 4. Kiến trúc và thay đổi mã nguồn

| Tệp | Thay đổi |
| --- | --- |
| src/detection/face_detector.py | Tiền xử lý SCRFD, giải mã anchor stride 8/16/32, NMS, box và 5 landmark |
| src/detection/face_quality.py | Đo chất lượng trên ảnh gốc, phân loại theo từng tiêu chí, căn chỉnh |
| src/preprocessing/person_cache.py | Kiểm tra cache Task 02 theo stream, thứ tự và số frame, đường dẫn JPEG, kích thước, checkpoint và cấu hình |
| src/pipeline/face_detection.py | A/B trên cùng frame, video, JSONL, mẫu gốc/căn chỉnh và thời gian phân rã |
| src/pipeline/face_evaluation.py | Đối chiếu mắt và video đánh giá riêng |
| scripts/plot_face_results.py | Tổng hợp và xuất chín biểu đồ |
| configs/face_quality.yaml, tests/test_face_detection.py | Ngưỡng và fixture tổng hợp |
| README.md, .gitignore, requirements.txt | Hướng dẫn, lưu local và khai báo SciPy/Matplotlib đã dùng trong môi trường |

Nhánh A thêm padding 12% mỗi phía box người, cắt tại biên ảnh và chạy SCRFD với cạnh dài 320. Nhánh B chạy trên toàn ảnh với cạnh dài 480. Hai nhánh dùng cùng trọng số, score tối thiểu 0,40 và NMS 0,40. Phép biến đổi tọa độ đảo resize theo từng trục và phần đệm về crop trước khi cộng offset JPEG. Detector đọc JPEG nguồn và không phụ thuộc XML.

Vùng người có nhiều ứng viên được ghi là mơ hồ. Các box từ crop khác nhau có IoU ≥ 0,50 được gom và lưu các detection ID người ứng viên. Kết quả mơ hồ có `person_detection_id=null`. Nhánh B giữ các phát hiện sau NMS và không yêu cầu có box người trước. Log mỗi frame có số người, số mặt, trạng thái từng nhánh và ID các crop người chưa thấy mặt.

Cache kiểm tra cả checkpoint theo SHA-256 ghi ở Task 02. Do cache cũ chưa có digest từng JPEG, phép kiểm tra tập ảnh dùng đường dẫn, danh sách ID, kích thước và số dòng. Bỏ `--person-cache` để chạy YOLO trực tiếp.

## 5. Chất lượng và căn chỉnh

Kích thước, diện tích box và khoảng cách mắt tính theo pixel ảnh nguồn. Độ nét là phương sai Laplacian của crop grayscale gốc. Ánh sáng dùng trung bình, độ lệch chuẩn, tỷ lệ pixel ≤ 30 hoặc ≥ 225 và chênh lệch độ sáng hai nửa crop. Pose proxy gồm roll của đường nối mắt và độ lệch hình chiếu mũi khỏi trung điểm mắt, chia cho khoảng cách hai mắt. Đây là các đặc trưng hình học từ 5 điểm.

Ngưỡng chốt gồm cạnh ngắn ≥ 48 px, khoảng mắt ≥ 16 px, confidence ≥ 0,55, Laplacian ≥ 35, độ sáng trung bình trong [55, 210] và độ lệch chuẩn ≥ 16. YAML chứa các tiêu chí độc lập còn lại. Mỗi face có thể ghi nhiều lý do loại. Cơ chế dùng quy tắc nên quality_score là null. NO_FACE ghi ở mức frame, còn QUALIFIED, REJECTED và AMBIGUOUS có ở mức detection.

Landmark được kiểm tra tính hữu hạn, thứ tự, biên và hình học. Phép similarity dùng SVD để xoay, co giãn đồng nhất và tịnh tiến. Mỗi detection đạt tiêu chí được căn chỉnh 112 × 112 trên JPEG gốc, với kích thước có thể cấu hình. Mẫu gốc và mẫu căn chỉnh lưu riêng, giới hạn theo trạng thái và nhánh.

## 6. Thực nghiệm và hiệu chỉnh

S1 dùng khảo sát. Smoke S1 C1 có 25 frame, 27 detection A, 24 detection B và cả hai ghép 7/7 nhãn mắt. Đợt khảo sát stride 40 có 174 frame S1. Validation S2 có 180 frame. Padding 12% và 0% đều ghép 85/85 nhãn ở A, với mean NME tương ứng 0,0644 và 0,0634. Số box B chưa có đối ứng A ở IoU 0,50 giảm từ 4 xuống 2 khi thêm padding. Chọn 12% để giữ thêm vùng sát mép crop.

Quét từng ngưỡng trên mẫu S2, gồm kích thước 32/48/64/80, confidence, khoảng mắt, blur, sáng và pose. Ở cấu hình khảo sát, tăng cạnh ngắn 32 → 48 → 64 → 80 làm số mặt đạt của A giảm 83 → 78 → 69 → 47 và B giảm 80 → 76 → 67 → 46. Giữ 48 px vì các crop sát ngưỡng gồm mặt bị cửa che hoặc rộng chỉ 26 px.

Rà thủ công 9 crop S2 phân tầng theo camera và trường hợp đạt, kích thước, sáng/góc mặt. C3 frame 00003471 còn thấy rõ điểm chính dù tương phản chỉ 16,47. C1 frame 00003109 thiếu tương phản rõ ở 14,60. Hạ ngưỡng 18 xuống 16 giúp số mặt đạt tăng 78 → 81 ở A và 76 → 79 ở B khi áp lại quy tắc trên cùng dự đoán. Mặt hơi nghiêng C3 frame 00004079 vẫn qua bộ lọc, cho thấy giới hạn của pose proxy. Mẫu còn nhỏ và chưa có đối chiếu giữa nhiều người chấm.

Rà thêm các mẫu có độ nét tương đối thấp, pose proxy cao hoặc ánh sáng yếu trên S2 với cấu hình đã chốt. C1 frame 00002900 nằm sát ngưỡng sáng (54,997) và bị loại dù vẫn thấy cấu trúc mặt, một trường hợp có thể lọc chặt. C1 frame 00002940 qua ngưỡng pose (0,325), nhưng góc nhìn nghiêng và kính làm một phần mắt khó quan sát, một trường hợp có thể lọc lỏng. Giữ cấu hình đã chốt. [Phiếu kiểm tra bổ sung theo độ nét, góc và ánh sáng](../outputs/ChokePoint/face_detection/validation_review_extended.jpg)

Chốt cấu hình trước thí nghiệm mặt ở S3. Task 02 từng dùng một phần S3 để khảo sát Person Detection, nên phần thử S3 kế thừa giới hạn này. [Phiếu ảnh S2 ở ngưỡng 18](../outputs/ChokePoint/face_detection/validation_review.jpg) · [Quét ngưỡng S2](../outputs/ChokePoint/face_detection/validation_sweeps.json)

Thử riêng C2 frame 00000000 với YOLO imgsz 640, cấu hình từng gán nhầm ghế văn phòng thành người. YOLO tạo một box, còn A và B đều trả về NO_FACE. Ở C1 frame 00000132, một phần người bị che phía sau cửa. YOLO trả về 0 box và SCRFD toàn ảnh cũng trả về 0 mặt. [Ghế bị YOLO gán nhầm](../outputs/ChokePoint/face_detection/edge_cases/P1E_S1_C2/annotated.mp4) · [Người bị che ở xa](../outputs/ChokePoint/face_detection/edge_cases/P1E_S1_C1/annotated.mp4)

## 7. Đối chiếu XML

Ghép theo dataset, session, sequence, camera và frame. Kiểm tra cả 9.909 cặp đều có left_eye_x < right_eye_x. Chuẩn hóa thứ tự theo phía ảnh cho cả XML lẫn model. Một annotation đủ điều kiện khi frame hợp lệ và liên kết với JPEG, cự ly mắt dương và frame thuộc phạm vi đánh giá. Hai frame có cờ deleted được tách khỏi đối chiếu. Chúng vẫn đi qua inference vì JPEG đọc được.

NME là trung bình hai khoảng cách Euclid giữa các mắt dự đoán và ground truth, chia cho cự ly hai mắt ground truth. Ghép Hungarian một-một với điều kiện cả hai mắt nhãn nằm trong box dự đoán và NME ≤ 0,25. Coverage là số nhãn đủ điều kiện đã ghép chia tổng số nhãn đủ điều kiện. Mean/median/P90/P95 chỉ tính trên cặp đã ghép. Ghi số miss, prediction chưa ghép và prediction trên frame không nhãn riêng. Để tính mAP hay precision/recall đầy đủ, cần tập nhãn Face Bounding Box bao phủ mọi mặt.

## 8. Kết quả

Hai nhánh đã xử lý chính xác cùng 21.387 ảnh, không có lỗi decode và đảm bảo đủ số frame ở cả 9 video. Nhánh A tái sử dụng đủ 14.805 box người từ Task 02. FPS bên dưới là tốc độ xử lý và video phát ở 30 FPS.

| Sequence | Frame | Box người | Mặt A | Đạt / Loại / Mơ hồ A | Mặt B | Đạt / Loại B | FPS A+B | Video |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| P1E_S1_C1 | 2.292 | 2.056 | 1.751 | 1.231 / 454 / 66 | 1.735 | 1.265 / 470 | 8,58 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/annotated.mp4) |
| P1E_S1_C2 | 2.292 | 1.716 | 1.445 | 987 / 387 / 71 | 1.417 | 1.009 / 408 | 9,17 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C2/annotated.mp4) |
| P1E_S1_C3 | 2.292 | 1.106 | 915 | 339 / 531 / 45 | 900 | 362 / 538 | 10,39 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C3/annotated.mp4) |
| P1E_S2_C1 | 2.369 | 2.030 | 1.616 | 1.326 / 284 / 6 | 1.632 | 1.327 / 305 | 8,72 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S2/P1E_S2_C1/annotated.mp4) |
| P1E_S2_C2 | 2.369 | 1.682 | 1.290 | 1.062 / 225 / 3 | 1.296 | 1.057 / 239 | 9,24 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S2/P1E_S2_C2/annotated.mp4) |
| P1E_S2_C3 | 2.369 | 1.178 | 1.007 | 854 / 143 / 10 | 1.007 | 861 / 146 | 10,02 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S2/P1E_S2_C3/annotated.mp4) |
| P1E_S3_C1 | 2.468 | 2.046 | 1.773 | 1.173 / 594 / 6 | 1.774 | 1.186 / 588 | 8,75 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S3/P1E_S3_C1/annotated.mp4) |
| P1E_S3_C2 | 2.468 | 1.670 | 1.425 | 1.184 / 235 / 6 | 1.436 | 1.185 / 251 | 9,11 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S3/P1E_S3_C2/annotated.mp4) |
| P1E_S3_C3 | 2.468 | 1.321 | 1.124 | 990 / 133 / 1 | 1.136 | 984 / 152 | 10,81 | [MP4](../outputs/ChokePoint/face_detection/full/P1E_S3/P1E_S3_C3/annotated.mp4) |

### So sánh hai nhánh

| Chỉ số | A · Person crop | B · Full frame |
| --- | ---: | ---: |
| Frame kiểm thử | 21.387 | 21.387 |
| Phát hiện mặt | 12.346 | 12.333 |
| Nhãn đủ điều kiện | 9.909 | 9.909 |
| Nhãn ghép | 9.894 | 9.884 |
| Nhãn chưa ghép | 15 | 25 |
| Coverage | 99,85% | 99,75% |
| Dự đoán chưa ghép | 2.452 | 2.449 |
| Dự đoán trên frame không có nhãn mắt | 2.182 | 2.200 |
| Mean NME | 0,0668 | 0,0685 |
| Median NME | 0,0596 | 0,0610 |
| P90 NME | 0,1142 | 0,1161 |
| P95 NME | 0,1340 | 0,1387 |
| Qua lọc và căn chỉnh | 9.146 (74,08%) | 9.236 (74,89%) |
| Thời gian riêng từng nhánh (s) | 330,19 | 1009,00 |
| FPS face inference | 72,91 | 21,86 |

B ghép thêm 7 nhãn mà A không ghép được. A ghép thêm 17 nhãn. Có 132 dự đoán B chưa có box đối ứng A tại IoU ≥ 0,50, và 0 nhãn được B ghép trong frame có 0 box người.
Các trường hợp chưa ghép gồm cả mặt có thể không được gán nhãn. Bảng đo coverage nhãn mắt trên tập có annotation.

| Camera | Coverage A | Mean NME A | Coverage B | Mean NME B |
| --- | ---: | ---: | ---: | ---: |
| C1 | 99,81% | 0,0683 | 99,74% | 0,0693 |
| C2 | 99,91% | 0,0592 | 99,83% | 0,0609 |
| C3 | 99,82% | 0,0756 | 99,64% | 0,0790 |

| Cạnh ngắn box mặt | Cặp A | Mean NME A | Cặp B | Mean NME B |
| --- | ---: | ---: | ---: | ---: |
| <32 | 0 | — | 2 | 0,1176 |
| 32–47 | 398 | 0,0971 | 382 | 0,1000 |
| 48–63 | 1.931 | 0,0758 | 1.991 | 0,0770 |
| 64+ | 7.565 | 0,0629 | 7.509 | 0,0647 |

Đối chiếu trên đúng 534 ID lấy mẫu của Task 02 cho A 249/249 và B 249/249 nhãn ghép. [Kết quả tập 534 frame](../outputs/ChokePoint/face_detection/task02_sample_evaluation/evaluation.json)

### Lý do loại và hiệu năng

Tỷ lệ dưới đây lấy mẫu số là tất cả dự đoán của từng nhánh. Một mặt có thể thuộc nhiều nhóm.

| Lý do | A · lượt (%) | B · lượt (%) |
| --- | ---: | ---: |
| FACE_TOO_SMALL | 1.304 (10,56%) | 1.236 (10,02%) |
| LOW_CONFIDENCE | 442 (3,58%) | 384 (3,11%) |
| BLURRY_FACE | 181 (1,47%) | 187 (1,52%) |
| TOO_DARK | 248 (2,01%) | 226 (1,83%) |
| OVEREXPOSED | 0 (0,00%) | 0 (0,00%) |
| LOW_CONTRAST | 624 (5,05%) | 604 (4,90%) |
| UNEVEN_LIGHT | 125 (1,01%) | 129 (1,05%) |
| EXTREME_POSE | 899 (7,28%) | 876 (7,10%) |
| INVALID_LANDMARKS | 688 (5,57%) | 725 (5,88%) |
| AMBIGUOUS_ASSOCIATION | 214 (1,73%) | 0 (0,00%) |
| ALIGNMENT_FAILED | 0 (0,00%) | 0 (0,00%) |

Tổng thời gian cộng theo từng luồng là 2283,3 s, tương ứng 9,37 FPS end-to-end chung theo luồng. Ba session chạy đồng thời, nên đây là tổng thời gian từng luồng và không phải thời gian đồng hồ của cả đợt.
Tra cache người 0,24 s, SCRFD A/B 293,3/978,5 s, đánh giá chất lượng A/B 24,4/18,9 s, căn chỉnh A/B 12,2/11,6 s và trực quan hóa/ghi video 536,9 s. Việc đọc JPEG và ghi log nằm trong end-to-end.
Cạnh ngắn trung vị của crop người có phát hiện mặt lần lượt theo camera C1/C2/C3 là 306,0 / 327,0 / 319,0 px. So sánh A/B đồng thời phản ánh kích thước inference, mất ngữ cảnh và sự phụ thuộc vào YOLO.

## 9. Kiểm thử và output

| Kiểm thử | Kết quả |
| --- | --- |
| Baseline | 17/17 test trước khi sửa |
| Unit và tích hợp fixture | 24/24, gồm kiểm tra box, landmark, các phép đổi tọa độ, ảnh lỗi, alignment, chất lượng, ghép nhãn và xuất video |
| Smoke chạy YOLO trực tiếp, không kèm XML | 8 frame, 10 box người, 8 mặt ở mỗi nhánh, đọc được video |
| Smoke với cache và đối chiếu XML riêng | 25 frame, 7/7 nhãn ghép ở mỗi nhánh |
| Regression MOT17 | 600 frame, CSV dự đoán, CSV đánh giá và MP4 có SHA-256 trùng baseline |
| Regression ChokePoint | 9 bộ cache và log frame khớp 14.805 box người. Tests loader, XML và output được chạy lại. |
| Kiểm tra video toàn bộ | 9 clip A/B, đủ frame, 30 FPS. Đọc lại đầu, giữa, cuối và xác nhận ảnh căn chỉnh 112 × 112. |

- Video A/B [S1 C1](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/annotated.mp4) và [đối chiếu landmark XML](../outputs/ChokePoint/face_detection/evaluation/evaluation.mp4).
- Cặp crop [JPEG gốc](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/face_samples/person_crop/QUALIFIED/00000237_2_original.jpg) và [ảnh đã căn chỉnh](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/face_samples/person_crop/QUALIFIED/00000237_2_aligned.jpg).
- [Chín biểu đồ](../outputs/ChokePoint/face_detection/quality_reports/face_results.png), [thống kê quality](../outputs/ChokePoint/face_detection/quality_reports/statistics.json) và [đối chiếu XML](../outputs/ChokePoint/face_detection/evaluation/evaluation.json).
- [Prediction JSONL](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/predictions.jsonl), [frame JSONL](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/frames.jsonl) và [kiểm tra toàn bộ output](../outputs/ChokePoint/face_detection/full_verification.json).

[Ảnh minh họa A/B trên cùng frame S1 C1](../outputs/ChokePoint/face_detection/full/P1E_S1/P1E_S1_C1/comparison_00000659.jpg)

## 10. Chạy lại local

```powershell
python -m src.pipeline.face_detection --person-cache outputs/ChokePoint/full_demo --sequence P1E_S1_C1 --start 110 --stride 10 --limit 25 --sample-crops 4 --output outputs/ChokePoint/face_detection/replay
python -m src.pipeline.face_evaluation --predictions outputs/ChokePoint/face_detection/replay --annotations outputs/ChokePoint/annotations/annotations.json --frames-root datasets/ChokePoint/images --video-sequence P1E_S1_C1 --output outputs/ChokePoint/face_detection/replay_eval
python -m unittest discover tests
```

## 11. Hạn chế và hướng tiếp theo

Độ khó thay đổi theo kích thước mặt, góc camera và che khuất. Phương sai Laplacian có thể tăng do khung cửa, kính hoặc nhiễu, nên cần kết hợp với các tiêu chí khác. Tỷ lệ QUALIFIED là tỷ lệ qua bộ lọc dự án. ChokePoint thiếu nhãn chất lượng thủ công và 5 landmark chỉ cho phép ước lượng góc mặt sơ bộ.

Ưu tiên A khi đã có box người. Trong lần chạy có cache, nhánh này có coverage nhãn mắt cao hơn nhẹ và tổng thời gian riêng khoảng một phần ba B. B ghép được 7 nhãn mà A bỏ lỡ. Cả 7 frame đều có box người và có phát hiện mặt ở A, trong đó 6 frame của A thiếu mặt đạt chất lượng. Ví dụ S1 C3 frame 00003419 có detection ở cả hai nhánh và ghép nhãn chỉ ở B. Trạng thái chất lượng và kết quả đối chiếu nhãn đo hai khía cạnh khác nhau. [Ảnh đối chiếu frame 00003419](../outputs/ChokePoint/face_detection/full_frame_only_example.jpg)

Nên tạo tập mẫu chất lượng được kiểm tra thủ công theo camera và độ khó, bổ sung một phiên ghi hình độc lập có sự đồng ý, rồi xác nhận các ngưỡng trước khi sử dụng ảnh căn chỉnh trong nghiên cứu enrollment.
