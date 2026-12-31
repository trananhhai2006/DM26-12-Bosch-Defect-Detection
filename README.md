# DM26-12 — Phát hiện sản phẩm lỗi trên dây chuyền Bosch

## Nhiệm vụ 04

Xem [báo cáo §25](BAO_CAO_NGHIEM_THU_DM12_V3.md#task04), [notebook 04](notebooks/DM12_V3_NV04.ipynb), [hướng dẫn chạy và thời gian dự kiến](results/task04/REPRODUCE.md), [môi trường](results/task04/requirements.txt), [PDF](results/task04/Bao_cao_DM26_12.pdf), [Word](results/task04/Bao_cao_DM26_12.docx), [slide](results/task04/Thuyet_trinh_DM26_12.pptx) và [đối chiếu đề cương](results/task04/course_check.md).

Đã tái lập từ sáu CSV với 37 tệp trùng byte, khớp 2.875 quyết định lọc và 2.315 thứ hạng Fit. Trên Test 1:1 cùng quy tắc ngưỡng Validation, F1 trung bình 17 biến đạt 50,10% và nhánh 99 biến đạt 42,51%. Tại 1% trên Test tự nhiên, hai nhánh bắt 111,4 và 112 lỗi trong 964. Chưa có bằng chứng để thay baseline. Mục tiêu 70% chưa đạt. Còn tám kiểm thử lịch sử bị chặn và chưa có lô độc lập.

Mã mới bắt đầu bằng t04_ trong src. Thư mục results/task04 chứa mô hình, bảng điểm, biểu đồ, logs và hồ sơ. Các mục bên dưới lưu quy trình V3 trước đợt này. Phân công mới chỉ là đề xuất. AI hỗ trợ phân tích, mã và tài liệu.

**Nhóm 2 | Đồ án Khai phá dữ liệu | Phiên bản V3**

Trường Đại học Thủy Lợi – Phân hiệu TP.HCM, ngành Trí tuệ nhân tạo.

## 1. Thành viên

| STT | Họ và tên | Vai trò đề xuất |
|---|---|---|
| 1 | **Trần Anh Hải** | Tích hợp pipeline, khai phá đặc trưng nâng cao, huấn luyện và đánh giá mô hình |
| 2 | Lê Trung Hiếu | Khảo sát dữ liệu, tiền xử lý, trực quan hóa và phối hợp kiểm thử |

## 2. Giới thiệu

Đồ án sử dụng bộ dữ liệu [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data) để phát hiện sản phẩm lỗi dựa trên dữ liệu cảm biến, thuộc tính phân loại và thời gian tại các trạm sản xuất. Nhãn `Response = 1` biểu thị sản phẩm lỗi; `Response = 0` biểu thị sản phẩm không lỗi.

Dữ liệu huấn luyện gốc gồm 1.183.747 sản phẩm, trong đó 6.879 sản phẩm lỗi (khoảng 0,58%). Các thách thức chính là mất cân bằng nhãn, dữ liệu thiếu do tuyến sản xuất khác nhau, số chiều lớn và quan hệ thời gian giữa các sản phẩm.

Mục tiêu thực nghiệm là đạt Precision, Recall và F1-score từ 70% trở lên trên giao thức đánh giá cân bằng 1:1.

## 3. Nghiệm thu Giai đoạn 4–6

Dùng [RUNBOOK](RUNBOOK.md) để cài môi trường, kiểm tra gói và chạy [notebook](notebooks/DM12_V3_FINAL.ipynb). [Báo cáo §§22–24](BAO_CAO_NGHIEM_THU_DM12_V3.md#stage-04) và [MANIFEST](MANIFEST.md) ghi phạm vi chi tiết.

| Holdout 236.634 Id, 964 lỗi | Precision | Recall | F1 | MCC | Lỗi bắt ở top 1% |
|---|---:|---:|---:|---:|---:|
| Final hồi cứu 30 biến, 0,5 |3,84%|76,66%|7,31%|0,1602|213|
| Past-only 17, trung bình 5 seed tại ngưỡng Validation |8,83%|10,68%|9,66%|0,0930|111,4|

Chỉ Final trên mẫu 1:1 hồi cứu đạt cả ba mục tiêu 70%. Final có thông tin tương lai. Holdout theo Date đã dùng lại. Chưa kiểm định độc lập hoặc chứng minh điều kiện triển khai. [Thí nghiệm riêng theo đề cương](results/course/budget.csv) phát hiện 5 lỗi bằng IF, 30 bằng LOF và 93 bằng LightGBM với 509 nhãn Fit khi kiểm tra 1%. [Đối chiếu nguồn](results/stage5/comparison.md) ghi các khác biệt về giao thức.

![Ngân sách kiểm tra](results/stage6/budget.png)

## 4. Cấu trúc

- src và tests chứa mã Python và kiểm thử.
- results/stage3 lưu minh chứng kiểm toán. results/stage4 lưu khóa, mô hình, điểm, bootstrap và chi phí.
- results/stage5 lưu đối chiếu, results/course lưu thí nghiệm học phần, results/stage6 lưu minh họa và phân tích trường hợp.
- Các mục 5–6 sau mô tả baseline lịch sử. Số cột sàng lọc theo bảng lưu, chưa xác minh đầy đủ từ ma trận gốc.

## 5. Quy trình thực hiện

| Giai đoạn | Nội dung | Đầu ra |
|---|---|---|
| 1. Hiểu dữ liệu | Phân tích nhãn, Numeric/Categorical/Date, missing values, phân bố cảm biến, dây chuyền và trạm | Bảng thống kê, biểu đồ EDA |
| 2. Tiền xử lý | Bảo toàn missing mask, kiểm tra chất lượng, chuyển đổi Parquet, chia theo thời gian và Random Undersampling | Train/Validation/Test cân bằng |
| 3. Khai phá | Đặc trưng trạm, tuyến, chuỗi, đồ thị, cảm biến, lịch sử và quan hệ liên sản phẩm | Các nhóm đặc trưng ứng viên |
| 4. Khai phá nâng cao | Tái lập/tham khảo nhóm R1–R6, R1stations, R2csr, R3sort2, R3neighbor và các nhóm liên quan; kiểm tra phạm vi sử dụng dữ liệu | 675 đặc trưng bổ sung sau bước làm sạch ban đầu |
| 5. Sàng lọc | Hợp nhất 2.875 ứng viên, loại toàn NaN, hằng và trùng lặp trên Fit | 2.315 đặc trưng |
| 6. Xếp hạng | Mutual Information, LightGBM Gain, Temporal Lift, Temporal AUC và Outside S32 Temporal AUC | Các tập đặc trưng xếp hạng |
| 7. Huấn luyện | So sánh 22 cấu hình cuối, lựa chọn `no_membership_top30` trên Validation | LightGBM 30 đặc trưng, 140 cây |
| 8. Kiểm thử | Tái lập 25 đặc trưng liên sản phẩm, 4 History và 1 Route; dùng mô hình đã khóa | Kết quả holdout và ma trận nhầm lẫn |

### Phân chia dữ liệu thực nghiệm

| Tập | Không lỗi | Có lỗi | Tổng |
|---|---:|---:|---:|
| Train | 5.091 | 5.091 | 10.182 |
| Validation | 712 | 712 | 1.424 |
| Test | 964 | 964 | 1.928 |

### Sàng lọc đặc trưng

Từ 2.200 ứng viên ban đầu, bổ sung 675 đặc trưng để có 2.875 ứng viên. Loại 11 đặc trưng toàn NaN, 121 đặc trưng hằng và 428 đặc trưng trùng lặp, còn 2.315 đặc trưng để xếp hạng. Mô hình cuối sử dụng 30 đặc trưng, ngưỡng 0,5 và seed 42.

## 6. Kết quả Final hồi cứu trên Test 1:1

| Chỉ số | Validation 1:1 | Test 1:1 |
|---|---:|---:|
| Precision | 93,80% | 90,67% |
| Recall | 78,65% | 76,66% |
| F1-score | 85,56% | 83,08% |
| Accuracy | 86,73% | 84,39% |
| ROC-AUC | 0,900545 | 0,864015 |
| AP | 0,925001 | 0,884884 |
| MCC | 0,7443 | 0,696125 |

Ma trận nhầm lẫn Test (hàng là nhãn thực, cột là nhãn dự đoán):

| | Dự đoán không lỗi | Dự đoán lỗi |
|---|---:|---:|
| Thực tế không lỗi | 888 | 76 |
| Thực tế lỗi | 225 | 739 |

Mô hình phát hiện đúng 739/964 sản phẩm lỗi. Cả ba chỉ số Precision, Recall và F1-score đều vượt mục tiêu 70% trong giao thức cân bằng. Kết quả cuối được lưu tại `results/modeling/competition_holdout/`; mô hình đã khóa tại `results/modeling/competition_fixed/no_membership_top30.txt` (nếu các tệp này được giữ trong bản phân phối).

## 7. Phân công nhiệm vụ nhóm 2

> Bảng phân công đề xuất để hai thành viên xác nhận và điều chỉnh theo công việc thực tế trước khi nộp báo cáo.

| Giai đoạn | **Trần Anh Hải** | Lê Trung Hiếu |
|---|---|---|
| Hiểu bài toán | **Xác định mục tiêu, thiết kế giao thức đánh giá** | Tìm hiểu bộ dữ liệu, thống kê thuộc tính và nhãn |
| EDA | **Phân tích quan hệ liên sản phẩm và luồng sản xuất** | Phân tích missing values, cảm biến, trạm và trực quan hóa |
| Tiền xử lý | **Thiết kế chia tập theo thời gian, kiểm tra rò rỉ dữ liệu** | Kiểm tra chất lượng, chuyển đổi định dạng và hỗ trợ cân bằng dữ liệu |
| Khai phá đặc trưng | **Phát triển History, đặc trưng liên sản phẩm, tái lập R1–R6 và tích hợp các nhóm đặc trưng** | Khai phá đặc trưng Missing, Station, Route; kiểm tra và giải thích kết quả |
| Chọn đặc trưng | **Hợp nhất, sàng lọc, xếp hạng và chọn 30 đặc trưng** | Hỗ trợ đối chiếu thống kê, bảng biểu và chất lượng đặc trưng |
| Mô hình | **Huấn luyện, so sánh cấu hình và khóa LightGBM cuối cùng** | Hỗ trợ tổng hợp kết quả, so sánh các chỉ số |
| Đánh giá | **Tái lập đặc trưng Test, kiểm tra mô hình và đánh giá holdout** | Phân tích ma trận nhầm lẫn, hỗ trợ kiểm thử và trực quan hóa |
| Bàn giao | **Tích hợp notebook, mã nguồn, môi trường và GitHub** | Tổng hợp nội dung báo cáo, rà soát hình ảnh và chuẩn bị thuyết trình |

Chưa xác nhận đóng góp thực tế hoặc tỷ lệ từng người. Xem báo cáo §24.3 về bằng chứng còn thiếu và việc sử dụng AI.

## 8. Kiểm thử

Sáu [kiểm thử mới](results/stage4/tests.log) và [hai kiểm tra bàn giao](results/stage6/delivery.log) đã đạt. Fixture V4/V5 cũ thiếu active.parquet và population.parquet. Lệnh tái lập ở [RUNBOOK](RUNBOOK.md).
