# Missing Value Handling — Bosch V3

**Status:** DONE

## Phương pháp và phạm vi

- Giữ NaN cho mô hình cây hỗ trợ missing; +/-inf được xem là missing, không đồng nhất zero với NaN.
- Categorical: null và ô trống là thiếu; giữ nguyên mã literal, không điền mode hoặc encode tại bước này.
- Date: không điền trung bình/0 cho sự kiện không ghi nhận. Zero timestamp là giá trị hợp lệ.
- Mean Numeric chỉ học từ Fit, lưu để dùng tùy chọn với model cần impute; cột Fit rỗng không có mean.
- Không tự động loại thuộc tính. Các nhãn sparse/empty là đề xuất rà soát Fit-only.
- Không sử dụng nhãn hoặc giá trị mã hóa từ cache EDA. Không chọn đặc trưng từ Holdout/Test.

## Tỷ lệ thiếu theo các tập chính

| Split | Modality | Rows | Missing cells (%) | Products all missing |
| --- | --- | ---: | ---: | ---: |
| fit | numeric | 690,157 | 81.576108 | 0 |
| validation | numeric | 234,178 | 79.643832 | 0 |
| holdout | numeric | 236,634 | 81.264321 | 0 |
| test | numeric | 1,183,748 | 81.089062 | 583 |
| fit | categorical | 690,157 | 97.247885 | 124,330 |
| validation | categorical | 234,178 | 96.929485 | 41,004 |
| holdout | categorical | 236,634 | 98.104483 | 61,873 |
| test | categorical | 1,183,748 | 97.330832 | 229,259 |
| fit | date | 690,157 | 82.627212 | 0 |
| validation | date | 234,178 | 80.748461 | 0 |
| holdout | date | 236,634 | 82.849865 | 0 |
| test | date | 1,183,748 | 82.248656 | 583 |

## Chính sách Fit-only

- Cột không quan sát trên Fit: 379.
- Cột thiếu >= 99% trên Fit: 2,474.
- Cột Numeric có mean hợp lệ: 957.
- Số shard missing masks: 360.

## Sử dụng trong bước tiếp theo

- 03_fit_missing_policy.csv là chính sách đóng băng; chỉ tìm tham số từ Fit.
- Để đọc mask: lấy thứ tự cột từ mask_schema.json, dùng np.unpackbits(observed_bits, axis=1, bitorder='little', count=feature_count). 1=observed, 0=missing.
- Mỗi shard gồm ids, partition_code, observed_bits và observed_count. Dùng Id để ghép, không giả định thứ tự hàng.
- Các mask được quan sát hồi cứu toàn bản ghi; dự đoán sớm cần dựng mask as-of, không dùng thông tin tương lai.
- Không xuất ma trận feature hoàn chỉnh; raw không sửa. Hàm apply_numeric_policy tái sử dụng mean Fit-only hoặc giữ NaN ở bước materialization/mô hình.
- Validation/Holdout/Test missing-rate chỉ là chẩn đoán drift; không tối ưu theo các tập này ở bước này.
