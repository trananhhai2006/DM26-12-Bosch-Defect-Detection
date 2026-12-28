# Data Splitting — Bosch V3

**Status:** DONE

## Phương pháp

- Chia theo earliest recorded Date của labeled Train; không dùng nhãn để cân bằng/chọn mốc.
- Giữ toàn bộ sản phẩm cùng first Date trong cùng nhóm thời gian ban đầu.
- Purge nhóm Fit/Validation khi last recorded Date chạm hoặc vượt mốc kế tiếp (gồm margin nếu đặt).
- Undated và purged là nhóm lưu riêng, không bị xóa trong dữ liệu gốc.
- Official Test không nhãn, giữ nguyên và không xác định mốc chia.
- Holdout nội bộ đã được xem qua trong EDA trước đó; không phải đánh giá độc lập hoàn toàn.
- Last recorded Date không xác minh thời điểm Response đã biết. Prediction horizon vẫn cần xác minh.

## Kết quả

| Nhóm | Sản phẩm | Lỗi | Tỷ lệ lỗi (%) |
| --- | ---: | ---: | ---: |
| fit | 690,157 | 5,091 | 0.737658 |
| validation | 234,178 | 712 | 0.304042 |
| holdout | 236,634 | 964 | 0.407380 |
| purged_fit | 19,728 | 94 | 0.476480 |
| purged_validation | 2,468 | 16 | 0.648298 |
| undated_train | 582 | 2 | 0.343643 |
| test | 1,183,748 | N/A | N/A |

## Mốc chia

- Fit/Validation: 991.42
- Validation/Holdout: 1356.56
- Purge margin: 0.0 (Date units ẩn danh)

## Quy ước dùng ở bước sau

- Chỉ dùng ids/fit.csv để fit imputation, vocabulary, scaler, selection, resampling và mô hình.
- Dùng ids/validation.csv để đánh giá/chọn cấu hình, giữ ids/holdout.csv để đánh giá cuối quy trình nội bộ.
- Dùng Id làm khóa join, không dùng Id/split/Response làm đặc trưng.
- Không đọc nhãn holdout để tối ưu; không dùng purged hoặc undated trong pipeline mặc định.
- Trước khi dùng manifest, kiểm tra 00_summary.json status DONE và hash các file ở 06_output_manifest.csv.
- Dùng nguồn dữ liệu gốc để fit biến đổi trên fit; cache EDA có thể chứa vocabulary/encoding toàn Train/Test nên không tái sử dụng giá trị đặc trưng.
- Không khẳng định an toàn leakage nghiệp vụ dựa riêng trên purging.
