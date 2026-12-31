# NHIỆM VỤ 01: AUDIT DATA LEAKAGE VÀ KIỂM CHỨNG 30 ĐẶC TRƯNG FINAL

## 1. Vai trò và bối cảnh

Bạn là cộng sự kỹ thuật phụ trách kiểm tra mã nguồn, dữ liệu và thực nghiệm của đồ án DM26-12-Bosch-Defect-Detection V3 Final.

ChatGPT đóng vai trò quản lý kỹ thuật, phân công nhiệm vụ và nghiệm thu kết quả của bạn.

Repository:
https://github.com/trananhhai2006/DM26-12-Bosch-Defect-Detection

Hãy đọc toàn bộ file PLAN.MD trước khi thực hiện.

Trong nhiệm vụ này, bạn chỉ được thực hiện Giai đoạn 1 và Giai đoạn 2 của kế hoạch. Không tự ý chuyển sang các giai đoạn tiếp theo.

## 2. Bảo toàn kết quả hiện tại

Mô hình Final hiện tại là LightGBM với 30 đặc trưng, có kết quả Test 1:1 được ghi nhận:

- Precision: 90,67%.
- Recall: 76,66%.
- F1-score: 83,08%.
- MCC: 0,696125.
- ROC-AUC: 0,8640.

Đây là các kết quả cần kiểm chứng, không phải kết quả mặc định được công nhận là hợp lệ.

Không xóa, ghi đè hoặc thay thế kết quả Final hiện tại.

Trước khi thao tác, kiểm tra Git status và bảo toàn các thay đổi đang có của người dùng. Không tự ý commit hoặc push lên GitHub.

## 3. Nhiệm vụ A — Rà soát toàn bộ dự án

Đọc và xác định:

- Cấu trúc thư mục.
- Các notebook và script xử lý dữ liệu.
- Pipeline từ dữ liệu Bosch gốc đến mô hình Final.
- Quy trình Feature Engineering.
- Quy trình Feature Selection.
- Phương pháp chia Train, Validation, Test và Holdout.
- Quy trình Random Undersampling.
- Quy trình huấn luyện LightGBM.
- Phương pháp lựa chọn threshold.
- Nguồn gốc các chỉ số thực nghiệm hiện tại.
- Những nội dung đã hoàn thành, chưa hoàn thành hoặc chưa có bằng chứng xác nhận.

Ưu tiên tái sử dụng mã nguồn, notebook và tài liệu hiện có.

## 4. Nhiệm vụ B — Kiểm tra Data Leakage

Kiểm tra các nguy cơ sau:

### 4.1. Temporal Leakage

- Shift âm.
- Rolling window sử dụng dữ liệu tương lai hoặc cửa sổ hai phía.
- Backward fill có sử dụng thông tin chưa tồn tại tại thời điểm dự đoán.
- Đặc trưng liên sản phẩm được tính từ sản phẩm tương lai.
- Đặc trưng sử dụng thời điểm kết thúc của quá trình sản xuất khi thông tin đó chưa khả dụng.
- Thứ tự sản phẩm theo ID có thực sự tương ứng với thứ tự thời gian hay không.
- Các trường hợp trùng thời điểm và cách xác định thứ tự giữa chúng.

### 4.2. Target Leakage

- Response được đưa trực tiếp hoặc gián tiếp vào đặc trưng.
- Đặc trưng History có phụ thuộc vào nhãn lỗi của các sản phẩm khác hay không.
- Nếu History sử dụng nhãn trong quá khứ, kiểm tra nhãn đó có thực sự khả dụng tại thời điểm dự đoán không.
- Target Encoding và Weight of Evidence có được fit chỉ trên dữ liệu Train hay không.
- Kiểm tra nguy cơ rò rỉ nhãn khi tạo các giá trị encoding trên chính tập Train.

### 4.3. Train-Test Leakage

- Feature Selection sử dụng toàn bộ dữ liệu.
- Preprocessing được fit trước khi chia tập.
- Sản phẩm hoặc vector đặc trưng trùng lặp giữa Train, Validation và Test.
- Kiểm tra các sản phẩm trùng bằng ID và hash đặc trưng phù hợp.
- Kiểm tra việc sử dụng Test để điều chỉnh mô hình hoặc lựa chọn threshold.
- Kiểm tra Holdout có bị sử dụng nhiều lần để định hướng cải tiến mô hình hay không.

### 4.4. Sampling Leakage

- Random Undersampling được thực hiện ở giai đoạn nào.
- Train và Test có được phân tách trước quá trình lấy mẫu hay không.
- Các đặc trưng liên sản phẩm có bị thay đổi do việc loại bỏ sản phẩm trong quá trình Undersampling không.
- Test 1:1 và Test tự nhiên có được mô tả, tạo lập và sử dụng đúng mục đích không.

Mỗi phát hiện phải được chứng minh bằng mã nguồn, đường dẫn, tên hàm hoặc notebook cell, kết quả kiểm thử và giải thích cơ chế gây leakage.

Không được kết luận rằng một nguy cơ chắc chắn tồn tại nếu chưa có bằng chứng.

## 5. Nhiệm vụ C — Kiểm chứng 30 đặc trưng Final

Truy vết chính xác toàn bộ 30 đặc trưng:

- 25 đặc trưng Inter-product.
- 4 đặc trưng History.
- 1 đặc trưng Route.

Lập bảng kiểm chứng gồm các cột:

1. STT.
2. Tên đặc trưng.
3. Nhóm đặc trưng.
4. Công thức tính thực tế.
5. Nguồn dữ liệu.
6. Vị trí mã nguồn.
7. Thời điểm thông tin khả dụng.
8. Có sử dụng thông tin tương lai không?
9. Có phụ thuộc vào Response không?
10. Có phụ thuộc vào Undersampling không?
11. Có hợp lệ cho phân tích hồi cứu không?
12. Có hợp lệ cho dự đoán tại thời điểm triển khai không?
13. Mức độ rủi ro.
14. Phương án xử lý đề xuất.
15. Bằng chứng kiểm chứng.

Không tự suy diễn tên hoặc công thức của đặc trưng. Nếu không truy vết được, đánh dấu BLOCKED hoặc PARTIAL.

## 6. Nhiệm vụ D — Kiểm thử

Thực hiện các kiểm thử phù hợp để xác nhận phát hiện từ quá trình audit.

Ưu tiên:

- Kiểm thử thay đổi dữ liệu tương lai và quan sát đặc trưng quá khứ.
- Kiểm thử thay đổi Response ngoài phạm vi được phép và quan sát sự thay đổi đặc trưng.
- Kiểm thử trùng lặp giữa các tập dữ liệu.
- Kiểm thử tính nhất quán của đặc trưng trước và sau Undersampling.
- Kiểm thử việc fit preprocessing và feature selection trên các tập dữ liệu.
- Kiểm chứng sự phù hợp giữa chỉ số đã lưu và các kết quả dự đoán hiện có, nếu đủ dữ liệu.

Ghi lại câu lệnh chạy, kết quả thực tế, lỗi và các điều kiện tái lập.

Nếu thiếu dữ liệu gốc hoặc tài nguyên máy tính, phải báo cáo rõ. Không được tạo kết quả giả để thay thế.

## 7. Nhiệm vụ E — Đề xuất phương án Past-only

Dựa trên kết quả audit:

- Xác định đặc trưng có thể giữ nguyên.
- Xác định đặc trưng cần sửa công thức.
- Xác định đặc trưng cần loại bỏ.
- Đề xuất phương án xử lý từng đặc trưng không hợp lệ.
- Xác định liệu các đặc trưng History có thể sử dụng hợp lệ khi triển khai thực tế hay không.
- Đề xuất phương án kiểm định độc lập nếu Holdout cũ đã ảnh hưởng đến quá trình phát triển.

Chỉ đề xuất thiết kế Past-only trong nhiệm vụ này. Chưa triển khai toàn bộ pipeline hoặc huấn luyện mô hình đối chứng.

## 8. Quy định bắt buộc

- Không xây dựng lại toàn bộ dự án.
- Không tự ý tăng số lượng đặc trưng.
- Không thay đổi thuật toán LightGBM Final.
- Không sử dụng Test để lựa chọn đặc trưng, tham số hoặc threshold.
- Không làm đẹp số liệu.
- Không bịa đặt kết quả kiểm thử.
- Không che giấu các vấn đề phát hiện được.
- Phân biệt rõ mô hình phân tích hồi cứu và mô hình dự đoán khi triển khai.
- Không kết luận Final không có Data Leakage nếu chưa đủ bằng chứng kiểm chứng.

## 9. Kết quả bàn giao

Ưu tiên cập nhật báo cáo nghiệm thu hiện có. Nếu chưa có tài liệu phù hợp, tạo duy nhất một báo cáo chính có tên AUDIT_STAGE_01_02.md để tổng hợp kết quả.

Báo cáo phải bao gồm:

1. Tóm tắt điều hành.
2. Cấu trúc và luồng xử lý của dự án.
3. Kết quả kiểm tra Data Leakage theo từng nhóm.
4. Bảng kiểm chứng đầy đủ 30 đặc trưng.
5. Bằng chứng mã nguồn.
6. Kết quả kiểm thử.
7. Kiểm chứng các chỉ số Final hiện tại.
8. Đề xuất thiết kế Past-only.
9. Những vấn đề chưa thể xác minh.
10. Danh sách file đã chỉnh sửa hoặc tạo mới.
11. Hướng dẫn tái lập kết quả.
12. Bảng nghiệm thu theo mẫu:

| Nội dung | Trạng thái trước | Công việc thực hiện | Bằng chứng | Trạng thái sau |
|---|---|---|---|---|

Trạng thái hợp lệ: PASS, PARTIAL, FAIL, PENDING, BLOCKED.

## 10. Các câu hỏi phải trả lời khi bàn giao

- Mô hình Final hiện tại có bằng chứng bị Data Leakage hay không?
- Có bao nhiêu đặc trưng hợp lệ, không hợp lệ và chưa xác minh được?
- Đặc trưng nào gây ra rủi ro lớn nhất?
- Các kết quả Final hiện tại đáng tin cậy đến mức nào?
- Holdout còn đủ tính độc lập hay không?
- Có thể xây dựng Past-only theo phương án nào?
- Dự án đã đủ điều kiện chuyển sang Giai đoạn 3 chưa?

Sau khi hoàn thành, gửi báo cáo tổng kết để ChatGPT nghiệm thu.

Dừng lại và chờ phê duyệt trước khi triển khai giai đoạn tiếp theo.