# Đối chiếu đề cương DM26-12

Đã đọc De_cuong_15_de_tai_Khai_pha_du_lieu_2026-2027.docx, SHA-256 6abc6a17228a15d6bca7fe764e54d9f4044b41ce4d71e4af8b060b098b8c7166. Dùng phần 3 đề DM26-12 từ trang 56 và mục 4.1–4.2. Xem [bản PDF](Bao_cao_DM26_12.pdf), [Word](Bao_cao_DM26_12.docx) và [slide](Thuyet_trinh_DM26_12.pptx).

| Mục | Điều kiện | Minh chứng và kết luận | Trạng thái |
|---|---|---|---|
| A–C | Bối cảnh, người dùng, bài toán so sánh | Chương 1. Kỹ sư chất lượng, quản lý, 2.366 lượt trên 236.634 sản phẩm | PASS |
| M1, F1–2 | Đọc khối, chia trước lấy mẫu, giữ Test tự nhiên | course_data.py, course_benchmark.py, §24.1. 50.000 mẫu đạt và tối đa 5.091 lỗi Fit | PASS |
| M2, F3 | Loại thiếu trên 95%, lộ trình | 428 cột Numeric, 35 cờ trạm, 12 thống kê, PCA10. Bảng fields.csv | PASS |
| M3, F4 | IF và LOF chỉ học từ mẫu đạt | Chương 4. Sử dụng nhãn Validation để chọn ngưỡng MCC được công khai. Không dùng nhãn lỗi trong fit hai mô hình này | PASS |
| M4, F5 | Phân lớp với trọng số và cùng đầu vào | GB cân bằng lớp, cùng PCA10. Nhánh 99 là nghiên cứu riêng | PASS |
| M5, F6 | P@K, R@K, PR-AUC, MCC và ROC-AUC | [budget.csv](../course/budget.csv), [metrics.csv](../course/metrics.csv), chương 5. Dùng Holdout tự nhiên cho quyết định | PASS |
| M6 | Bốn tỷ lệ nhãn | [Hình](labels.png) và bảng 5.1. Nhóm hai người vẫn báo cả bốn mức đã thực hiện | PASS |
| M7 | 20 trường hợp, trạm, lộ trình và nhãn | [Bảng giải thích từng Id](../stage6/interpretation.csv), [ví dụ lỗi bổ sung](../stage6/positive_examples.csv), chương 6. Không thay các trường hợp nhãn 0 | PASS |
| D1–D2 | Số lỗi bắt được và số nhãn cần dùng | IF 5, LOF 30. Với 509 lỗi Fit, GB tìm 93 ở mức 1%. Chưa định vị điểm vượt dưới 509 | PASS trong các mức đã thử |
| D3–D4 | Lộ trình rủi ro, lý do báo động giả và bỏ sót | Chương 6, [routes.csv](../course/routes.csv), [rules.csv](../course/rules.csv). Phân biệt hiếm với lỗi | PASS |
| E | Bộ dữ liệu, thời điểm tải và quyền | Tên, nguồn chính thức và băm có sẵn. Chưa có biên nhận thời điểm tải và bản điều khoản đã chấp nhận | PARTIAL |
| G | Kết quả, đồ thị, phần mở rộng và khuyến nghị | Luật tập trạm → lỗi. Khi thiếu nhãn có thể thử LOF ở ngân sách 1%, khi đủ nhãn kiểm chứng GB trên lô mới. Không tự quy điểm | PASS |
| H | Kế hoạch 4 tuần, đóng góp, phản biện | Phụ lục B và bảng dưới. Không suy tác giả từ vị trí trong nhóm | PARTIAL |
| I | Vấn đáp và tránh lỗi | AUC không quy định số FP tại K. Mẫu âm ít làm P tăng khi số TP giữ nguyên. Điểm bất thường mô tả độ hiếm. Điền 0 có cờ hoặc số đếm. Chương 3–6 | PASS |
| K | Tài nguyên | CPU 3 luồng, đọc khối, số đo thực trong projection_cost.csv, train_cost.csv, test_cost.csv. Máy 16 GB, chưa thử giới hạn hệ thống 8 GB | PARTIAL |
| 4.1.1, 4.2 | Báo cáo 7 chương, 15–25 trang nội dung A4, Times New Roman 13, 1,3 | 16 trang nội dung PDF, thêm bìa và hai trang phụ lục. Chương 1 trang 2, 2 trang 3–4, 3 trang 5–7 với 5 hình EDA, 4 trang 8–9, 5 trang 10–13, 6 trang 14–16, 7 trang 17. Định dạng thân bài Word, trang PDF dàn riêng | PASS |
| 4.1.2–5 | Notebook, mã, README và kết quả trong Git | Notebook NV04 95 ô mã, kết quả CSV/PNG, hướng dẫn. Chưa commit/push theo yêu cầu | PARTIAL |
| 4.1.6 | 10–12 slide cho 10 phút | 11 slide có ghi chú, dự kiến 40 giây mở đầu, 50 giây mỗi slide 2–10, 70 giây kết luận và 40 giây dự phòng. Chưa diễn tập | PASS về tệp |
| 4.1.7 | Chứng cứ đóng góp có xác nhận | Chưa có bản ký, lịch tuần từng người, tỷ lệ và phiếu chéo mục 8.3 | BLOCKED |

## Phân công và nhật ký có bằng chứng

| Thành viên | Đề xuất từ README trước | Bằng chứng và giới hạn |
|---|---|---|
| Trần Anh Hải | Tích hợp, đặc trưng, mô hình | Tên xuất hiện trong hai tài liệu tuần 1–3 bên dưới. Chưa xác nhận tác giả từng phần, Git, tỷ lệ hoặc chữ ký |
| Lê Trung Hiếu | EDA, tiền xử lý, kiểm thử, trực quan hóa | Chưa có ánh xạ xác thực giữa tên và tài khoản hoặc tài liệu ghi người thực hiện. Không quy tài liệu “Thành viên 2” cho cá nhân |

- Tuần 1–3 có báo cáo nghiệp vụ DM26-12_Bao_cao_va_phan_tich_nghiep_vu.docx (SHA-256 ff13b4594eea668feeA96aa3a242827ad3df2f28b987f23272ae026bd983f2b6) và kịch bản DM26-12_Kich_ban_bao_cao_tuan_1_3.docx (699b7a30143256053aa832d574f324701910e7708ca35efd116f0572c983a280). Chưa có nhật ký theo ngày. Không đóng gói tài liệu cá nhân.
- Ngày 29/12/2026 có commit a3da804 và 451690e dưới tài khoản hai12354, 720e36b và caec177 dưới tài khoản Thái tử 2K6. Chưa chứng minh liên hệ tên thật. Ghi nhận kỹ thuật 31/12 gồm khóa 05:06:25 UTC, mở Test 05:06:36 và ghi điểm 05:07:09. Đây là nhật ký chạy máy.
- Cần sinh viên bổ sung mã số, lớp, giảng viên, tỷ lệ được hai bên đồng ý và ký, nhật ký tuần và phiếu đánh giá chéo thật. Codex hỗ trợ tra cứu, lập trình, chạy đối chứng, kiểm thử, phân tích, soạn báo cáo, notebook, slide và đóng gói. Sinh viên cần xác nhận phạm vi AI, tự kiểm tra nội dung và giải thích được phương pháp.
