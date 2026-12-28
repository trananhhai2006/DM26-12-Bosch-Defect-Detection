# Duplicate & Constant Feature Handling — Bosch V3

**Status:** DONE

## Phương pháp Fit-only

- Dùng Missing Mask đã đóng băng, căn chỉnh theo Fit Id. Kiểm tra SHA-256 từng train shard.
- Quét ba CSV Train theo chunk, chỉ tích lũy giá trị quan sát của Fit. Không đọc Response hoặc giá trị Test.
- Cùng Missing Mask không đồng nghĩa trùng giá trị. Exact duplicate cần mask giống và mọi giá trị quan sát giống.
- Chỉ gộp ứng viên raw value/mask trong cùng modality và station. Cặp trùng khác trạm chỉ ghi nhận.
- Gần hằng: tỷ lệ modal value trên phần quan sát >= ngưỡng; giữ để rà soát, không loại vì thưa/gần hằng.
- Cột hằng trên phần quan sát vẫn có thể có missing mask biến thiên; giữ đại diện mask nếu có.
- Date giữ nguyên nguồn cho Feature Engineering; mặc định không đưa timestamp thô vào ma trận model.
- Không xóa file/cột gốc. Candidate policy chỉ dành cho mô hình hồi cứu, chưa xác nhận prediction-time availability.

## Kết quả

| Loại | Gốc | Fit rỗng | Hằng quan sát | Gần hằng | Raw value candidates | Mask candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| numeric | 968 | 11 | 8 | 82 | 908 | 137 |
| categorical | 2,140 | 355 | 1,411 | 0 | 54 | 135 |
| date | 1,156 | 13 | 4 | 0 | 0 | 0 |

- Cặp EDA tái kiểm chứng: 236.
- Nhóm giá trị trùng có ít nhất 2 cột quan sát: 301.
- Cột variable trùng giá trị loại khỏi danh sách raw mặc định: 361.
- Fit-only exact equality không bảo đảm tương đương ngoài Fit. Có thể đo drift sau khi chốt feature set, nhưng không chọn bằng Test/Holdout.
- Dùng 08_model_feature_lists.json và 01_feature_policy.csv ở bước encoding/engineering. Không tự động dùng S32 cho dự đoán sớm.
- Khi chọn lại cấu hình, kiểm tra Model Validation chỉ bằng Validation; Holdout đã từng được khảo sát trong EDA.
