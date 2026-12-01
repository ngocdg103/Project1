# Phát hiện và đánh giá chất lượng khuôn mặt trên dữ liệu ChokePoint

## Mục tiêu

Thí nghiệm đánh giá liệu crop người từ YOLO11n có đủ thông tin cho phát hiện mặt và trích xuất landmark trong cảnh hành lang, đồng thời chọn ảnh đạt tiêu chí đầu vào cho các bước xử lý khuôn mặt tiếp theo. Phạm vi gồm 3 session và 9 camera-sequence của ChokePoint.

## Phương pháp và công nghệ

SCRFD-500M chạy bằng ONNX Runtime CPU. Mỗi ảnh nguồn được đưa qua hai phương án dùng chung checkpoint. A chạy SCRFD trong crop người có padding, còn B chạy trực tiếp toàn khung hình. Kết quả A được đổi về tọa độ JPEG để đối chiếu với B và nhãn. Những crop có nhiều ứng viên được lưu trạng thái mơ hồ.

Đo kích thước mặt, khoảng cách mắt, độ nét Laplacian, phân bố độ sáng và hình học từ năm landmark. Những mặt qua bộ lọc được căn chỉnh bằng phép similarity về 112 × 112. Cấu hình được khảo sát trên S1, hiệu chỉnh trên S2 và chốt trước khi chạy S3. Mẫu S3 có thể chịu ảnh hưởng vì Task 02 từng khảo sát Person Detection trên một phần dữ liệu này.

## Thiết kế đánh giá

Dùng cùng 21.387 JPEG cho cả hai nhánh. Với hai mắt dự đoán p₁, p₂ và hai mắt nhãn g₁, g₂, NME = (‖p₁ − g₁‖ + ‖p₂ − g₂‖) / (2 ‖g₁ − g₂‖). Một matching hợp lệ có NME ≤ 0,25, hai mắt nhãn nằm trong box dự đoán và tuân thủ ghép một-một. Coverage là tỷ lệ nhãn mắt đủ điều kiện đã ghép.

## Kết quả

| Chỉ số | A · Crop người | B · Toàn ảnh |
| --- | ---: | ---: |
| Mặt phát hiện | 12.346 | 12.333 |
| Nhãn mắt ghép | 9.894/9.909 | 9.884/9.909 |
| Coverage | 99,85% | 99,75% |
| Mean NME | 0,0668 | 0,0685 |
| Mặt đạt và căn chỉnh | 9.146 | 9.236 |

B ghép được 7 nhãn mà A bỏ lỡ, trong đó 0 nhãn thuộc frame không có box người. A ghép thêm 17 nhãn riêng. Điều này cho thấy hai nhánh có thể bổ sung nhau và việc chỉ sử dụng crop người có thể bỏ lỡ các mặt nằm ngoài vùng YOLO phát hiện.

## Hạn chế và kết luận

Nhãn mắt hỗ trợ đánh giá vị trí landmark nhưng không bao phủ đầy đủ tất cả khuôn mặt hoặc chất lượng từng crop. NME được tính trên các cặp ghép. Coverage nhãn mắt và tỷ lệ qua bộ lọc mô tả hai khía cạnh khác nhau. Góc quay và mức che khuất làm thay đổi khả năng quan sát mặt. Nên kiểm thử việc dùng B để bổ sung các frame mà A thiếu mặt và rà soát mẫu ảnh mặt theo camera trước bước nghiên cứu enrollment.

[Kết quả kỹ thuật và video](task03_face_detection.md) · [Biểu đồ thực nghiệm](../outputs/ChokePoint/face_detection/quality_reports/face_results.png)
