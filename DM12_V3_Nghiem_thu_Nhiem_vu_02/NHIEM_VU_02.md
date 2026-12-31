# NHIỆM VỤ 02 — HOÀN THIỆN KIỂM TOÁN, KHAI PHÁ DỮ LIỆU VÀ XÂY DỰNG PAST-ONLY

## 1. Quyết định từ quản lý kỹ thuật

ChatGPT đã nghiệm thu báo cáo BAO_CAO_NGHIEM_THU_DM12_V3.md, đặc biệt là mục 20.

Các kết luận được chấp nhận trong phạm vi bằng chứng hiện có:

- Đã truy vết 30/30 đặc trưng Final.
- 25 đặc trưng Inter-product không đáp ứng yêu cầu dự đoán Past-only.
- 4 đặc trưng History và 1 đặc trưng Route có khả năng sử dụng nếu đáp ứng điều kiện về thời điểm dữ liệu khả dụng.
- R3__start_next chiếm 69,20% tổng Feature Gain.
- Nhóm Inter-product chiếm 91,69% tổng Feature Gain.
- Chưa phát hiện bằng chứng sử dụng trực tiếp nhãn Holdout trong 30 đặc trưng.
- F1-score 83,08% chỉ được giữ làm kết quả baseline hồi cứu.
- Holdout cũ không còn đủ cơ sở để công nhận là tập kiểm định độc lập.

Phê duyệt có điều kiện việc chuyển sang Giai đoạn 3 của PLAN.MD.

## 2. Nhiệm vụ A — Giải quyết các trở ngại của lần audit trước

Kiểm tra lại khả năng truy cập:

- data/raw/
- E:\DM26-12-Bosch-V3_BACKUP_20261229
- Môi trường Python dùng cho dự án.
- LightGBM và PyArrow.
- Các tệp Parquet và cache còn thiếu ghi trong mục 20.5.
- Membership gốc, split manifest và dữ liệu dự đoán.

Ưu tiên khôi phục từ dữ liệu gốc và bản sao lưu hiện có. Không ghi đè lên kết quả Final.

Kiểm tra phiên bản, schema, kích thước, ID, số hàng và checksum của các tệp được khôi phục.

Nếu đủ dữ liệu, hoàn thành kiểm thử K6:

1. Kiểm tra vector đặc trưng trùng giữa các tập.
2. Kiểm tra danh sách ID sau RUS.
3. Replay dự đoán của mô hình Final.
4. Tính lại toàn bộ chỉ số, bao gồm AUC và AP.
5. Kiểm tra nguồn dữ liệu đã tạo 2.315 đặc trưng ứng viên.
6. Xác minh bước lọc đặc trưng hằng, trùng, toàn NaN có chỉ sử dụng Fit không.

Nếu không có dữ liệu hoặc bản sao lưu, liệt kê chính xác những file người dùng cần cung cấp.

Không được tạo dữ liệu giả để thay thế dữ liệu Bosch.

## 3. Nhiệm vụ B — Khai phá sâu 30 đặc trưng Final

Phân tích riêng:

- 25 đặc trưng Inter-product.
- 4 đặc trưng History.
- 1 đặc trưng Route.

Với từng đặc trưng hoặc nhóm đặc trưng, phân tích:

- Ý nghĩa thực tế có thể giải thích được.
- Phân bố giữa sản phẩm tốt và sản phẩm lỗi.
- Tỷ lệ dữ liệu thiếu.
- Mức độ phân biệt hai lớp.
- Tính ổn định theo thời gian.
- Tương quan giữa các đặc trưng.
- Mức độ phụ thuộc vào thông tin tương lai.
- Khả năng thay thế bằng thông tin quá khứ.

Phân tích trên Fit và Validation để định hướng phương án mới. Không dùng kết quả Holdout để lựa chọn đặc trưng.

Tạo biểu đồ có giá trị giải thích, tránh các biểu đồ trùng lặp hoặc không có kết luận.

## 4. Nhiệm vụ C — Xây dựng bộ đặc trưng Past-only

Xây dựng một phương án riêng, không thay thế mô hình Final hồi cứu.

### 4.1. Nguyên tắc thời gian

Chốt thời điểm dự đoán tại cuối quá trình ghi nhận của sản phẩm.

Đặc trưng của sản phẩm i chỉ được sử dụng:

- Thông tin của chính sản phẩm i đã khả dụng tại thời điểm dự đoán.
- Thông tin của sản phẩm j đã hoàn tất trước sản phẩm i và đã được tiếp nhận.

Không sử dụng:

- Negative shift theo thứ tự thời gian.
- Next-product features.
- Rolling window hai phía.
- Backward fill từ sản phẩm tương lai.
- Thông tin hoàn chỉnh của nhóm chưa kết thúc.
- Test membership.
- Khoảng cách ID không có cơ sở về thứ tự vật lý.

Các sản phẩm có cùng thời điểm kết thúc phải được xử lý theo nhóm. Không sử dụng trạng thái của một sản phẩm đồng thời để tạo đặc trưng cho sản phẩm khác trong cùng nhóm.

Nếu không có thời điểm tiếp nhận dữ liệu thực tế tại nhà máy, phải ghi rõ Past-only được kiểm chứng theo đồng hồ Date và giả định dữ liệu khả dụng tại thời điểm kết thúc.

Không tuyên bố đã xác nhận khả năng triển khai thực tế nếu chưa có bằng chứng về độ trễ.

### 4.2. Thay thế đặc trưng

Đối với 25 đặc trưng Inter-product không hợp lệ:

- Loại bỏ các công thức không có ý nghĩa nhân quả.
- Thay thế những công thức phù hợp bằng thống kê từ sản phẩm đã hoàn tất trước đó.
- Ưu tiên lịch sử theo cùng cảm biến, trạm hoặc tuyến sản xuất.
- Chỉ đếm phần chuỗi đã quan sát.
- Không thay next bằng previous một cách máy móc nếu khóa sắp xếp không đại diện cho thời gian.

Đối với History và Route:

- Giữ lại có điều kiện.
- Kiểm tra cửa sổ thời gian.
- Xử lý đúng các giá trị thiếu.
- Không sử dụng Response.
- Không cập nhật trạng thái từ sản phẩm chưa hoàn tất.

Bộ Past-only cuối cùng không vượt quá 30 đặc trưng.

Mỗi đặc trưng thay thế phải có công thức, nguồn dữ liệu, lý do lựa chọn và mã nguồn rõ ràng.

Có thể giữ ít hơn 30 đặc trưng nếu không đủ đặc trưng hợp lệ.

### 4.3. Quy trình xử lý dữ liệu

Tách Fit, Validation và Holdout theo thời gian.

Tính đặc trưng lịch sử từ luồng sản phẩm tự nhiên theo đúng thứ tự khả dụng, sau đó mới trích mẫu RUS.

Các tham số preprocessing, lựa chọn biến và quy tắc thống kê học từ dữ liệu phải được xác định chỉ trong phạm vi Fit hoặc tiền tố Fit phù hợp.

Không ghép toàn bộ Train và Test chính thức để tính đặc trưng xuyên thời gian.

Thông tin quá khứ không nhãn của các sản phẩm đã hoàn tất trong tập đang dự đoán chỉ được sử dụng nếu cơ chế cập nhật mô phỏng đúng luồng dữ liệu tại thời điểm dự đoán.

## 5. Nhiệm vụ D — Kiểm thử tính hợp lệ của Past-only

Tạo hoặc mở rộng bộ kiểm thử hiện có.

Bắt buộc kiểm tra:

1. Thay đổi toàn bộ dữ liệu tương lai không làm thay đổi đặc trưng quá khứ.
2. Thêm sản phẩm tương lai không làm thay đổi đặc trưng của sản phẩm đã xử lý.
3. Đảo Response của Validation và Holdout không làm thay đổi đặc trưng.
4. Thay đổi dữ liệu sau ranh giới Fit không làm thay đổi tham số preprocessing của Fit.
5. Đổi seed RUS không làm thay đổi giá trị đặc trưng của cùng một ID nếu nguồn lịch sử giữ nguyên.
6. Không có phép nối dữ liệu từ sản phẩm chưa khả dụng.
7. Các sản phẩm đồng thời không ảnh hưởng lẫn nhau.
8. Batch processing và replay theo thứ tự thời gian cho kết quả tương đương.
9. Kiểm tra trường hợp thiếu dữ liệu và không đủ lịch sử.

Chạy kiểm thử trên cả dữ liệu tổng hợp để kiểm tra cơ chế và dữ liệu Bosch thật nếu có đủ đầu vào.

Không công nhận PASS toàn bộ nếu chỉ chạy trên dữ liệu tổng hợp.

## 6. Nhiệm vụ E — Phân tích điểm yếu của Final

Sau khi khóa thiết kế Past-only, thực hiện phân tích hồi cứu riêng trên các kết quả đã lưu:

- 225 sản phẩm lỗi bị bỏ sót.
- 76 sản phẩm tốt bị cảnh báo nhầm.
- Nhóm sản phẩm thiếu F3850.
- Vai trò của từng nhóm đặc trưng trong các trường hợp dự đoán sai.

Sử dụng SHAP nếu đủ model và ma trận đặc trưng thực tế.

Phân biệt rõ các phát hiện từ mô hình 30 đặc trưng Final với các phát hiện từ mô hình 160 đặc trưng hoặc Blending trong các thực nghiệm cũ.

Không sử dụng phân tích lỗi trên Holdout để quay lại điều chỉnh Past-only.

Nếu thiếu dữ liệu dự đoán thì đánh dấu BLOCKED, không suy diễn kết quả từ các chỉ số tổng hợp.

## 7. Nhiệm vụ F — Chuẩn bị giao thức thực nghiệm Giai đoạn 4

Chỉ chuẩn bị, chưa huấn luyện mô hình đối chứng.

Lập phương án:

- So sánh Final hồi cứu và Past-only.
- Đánh giá trên Test 1:1.
- Đánh giá trên Test tự nhiên.
- Đánh giá theo nhiều seed Random Undersampling.
- Ablation Study theo nhóm Inter-product, History và Route.
- Đánh giá ngân sách kiểm tra 0,5%, 1% và 2%.
- Tính khoảng tin cậy.
- Đo thời gian huấn luyện, dự đoán và RAM.
- Lựa chọn threshold trên Validation.
- Kiểm định độc lập trên lô mới chưa từng được sử dụng, nếu có.

Không tuyên bố kiểm định độc lập bằng cách chỉ chia lại tập dữ liệu đã được khai thác xuyên tập.

Ghi rõ phương án nào khả thi và phương án nào cần thêm dữ liệu.

## 8. Bảo toàn dự án

- Không thay đổi hoặc ghi đè mô hình Final.
- Không huấn luyện LightGBM mới trong đợt này.
- Không thay đổi thuật toán chính thức.
- Không tạo thêm notebook tổng hợp nếu notebook hiện có đáp ứng được nhu cầu.
- Không làm đẹp hoặc giả mạo kết quả.
- Không tự ý commit hoặc push.
- Không tuyên bố đạt mục tiêu 70% khi chưa thực nghiệm.

## 9. Yêu cầu bàn giao

Cập nhật BAO_CAO_NGHIEM_THU_DM12_V3.md bằng mục 21 dành riêng cho nhiệm vụ 02.

Báo cáo phải có:

1. Kết quả xử lý các mục BLOCKED của nhiệm vụ 01.
2. Bảng đối chiếu đặc trưng Final và Past-only.
3. Công thức và bằng chứng tính nhân quả của từng đặc trưng mới.
4. Kết quả khai phá và biểu đồ.
5. Kết quả kiểm thử Past-only.
6. Phân tích các trường hợp dự đoán sai nếu đủ dữ liệu.
7. Giao thức thực nghiệm Giai đoạn 4.
8. Danh sách tệp thay đổi.
9. Hướng dẫn tái lập.
10. Bảng nghiệm thu với trạng thái PASS, PARTIAL, FAIL, PENDING, BLOCKED.

Cuối báo cáo, trả lời:

- Đã khôi phục được những dữ liệu nào?
- Past-only có bao nhiêu đặc trưng?
- Có bao nhiêu đặc trưng được giữ, thay thế và loại bỏ?
- Đã kiểm chứng Past-only trên dữ liệu Bosch thật chưa?
- Những nội dung nào còn thiếu bằng chứng?
- Đã đủ điều kiện chuyển sang huấn luyện đối chứng chưa?

Nếu thiếu dữ liệu gốc, chỉ triển khai những phần có thể kiểm chứng hợp lệ và dừng trước các công việc phụ thuộc vào dữ liệu đó.

Hoàn thành nhiệm vụ, gửi báo cáo và chờ ChatGPT nghiệm thu trước khi chuyển sang Giai đoạn 4.