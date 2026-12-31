# Giai đoạn 5 · Đối chiếu các nghiên cứu Bosch

Đối chiếu ngày 31/12/2026. MCC nằm trong [−1,1]. AP là trung bình Precision theo các bước tăng Recall. Không đồng nhất AP với tích phân hình thang của đường Precision–Recall.

| Nguồn | Phương pháp và đặc trưng | Tỷ lệ lớp, cách chia | Kết quả và giới hạn |
|---|---|---|---|
| Bosch trên Kaggle [1] | Numeric, categorical và Date ẩn danh theo dây chuyền, trạm và phép đo | Kiểm kê nội bộ 6.879/1.183.747 lỗi (0,581%). 1.183.748 sản phẩm Test Kaggle không có nhãn công khai trong CSV | Kaggle dùng MCC. Chưa biết tỷ lệ lỗi Test. Không gửi dự đoán |
| Ferraro và cộng sự [2] | ExpLusion dùng độ tương tự của giải thích SHAP cục bộ để chọn mô hình và hợp nhất dự đoán theo mẫu. Dự án dùng SHAP để phân tích sau dự đoán | Nghiên cứu sản xuất Bosch. PARTIAL về danh sách đầu vào, tỷ lệ sau lấy mẫu và ranh giới tập do chỉ xác minh được nội dung công khai | MCC 0,521 so với 0,504 của hợp nhất truyền thống trong bài. P lớp lỗi 0,881 và R 0,572. Không lấy các số này làm mốc cùng giao thức |
| Mangal & Kumar [3] | XGBoost với 200 biến, dữ liệu số, thời gian và khoảng thời gian, xác suất từ biến phân loại qua hai fold | Lỗi dưới 1%. CV ngẫu nhiên 3 fold, điểm ngoài fold. Public leaderboard trên khoảng 30% Test Kaggle | AUC 0,718 ± 0,001 và MCC 0,227 tại 0,11. Public MCC 0,21514. Mục 4.3 nhắc 0,40681 sau bổ sung biến thời gian ngoài phạm vi phương pháp trình bày |
| Pavlyshenko [4] | XGBoost, mô hình tuyến tính và hồi quy logistic Bayes trong phát hiện lỗi | PARTIAL về biến cụ thể, tỷ lệ lớp và cách chia | Chưa xác minh bảng điểm từ toàn văn. Không gán điểm của [3] cho [4] |
| Culligan [5] | SortFeatures, StationPath, StationTime, DateRolling, 6 XGBoost và tầng tổng hợp XGBoost | CV 5 fold và private leaderboard. Chưa xác minh tỷ lệ thực dùng mỗi fold | Tác giả tự báo MCC 0,47767 ± 0,00698 và private 0,48726, hạng 38/1.373. Chưa chạy lại |
| Đội Data Property Avengers [6] | Chuỗi phép đo giống nhau, lag/lead và cửa sổ nhãn ngoài fold, giữ 45 mô hình gồm XGBoost và LightGBM, kết hợp dự đoán tầng hai | 5 fold. Tỷ lệ sau lấy mẫu chưa xác minh. Ngữ cảnh kế tiếp và nhãn hàng xóm cần điều kiện sẵn có riêng | Hạng 3 theo phỏng vấn. Không suy MCC từ thứ hạng |
| Nội bộ [7] | LightGBM Final 30 dùng cả lô và Past-only 17 dùng quá khứ theo Date | Fit RUS 1:1. Holdout theo Date từ train có nhãn, 964/1.928 hoặc 964/236.634 | MCC Final 0,6961 và 0,1602 tại 0,5. Past-only 0,2133 và 0,0930 trung bình 5 seed tại ngưỡng Validation |

**Diễn giải.** Giảm mẫu âm làm thay đổi Precision, F1 và MCC. Trộn thời gian giữa các fold cũng làm thay đổi thông tin lân cận có sẵn. Cùng dùng MCC chưa đủ để xếp hạng các nghiên cứu. Không có bằng chứng vượt paper hay dự báo cho lô độc lập. Kết quả đối chiếu PASS về phân biệt giao thức, PARTIAL ở các ô thiếu dữ liệu.

## Tài liệu

1. Bosch & Kaggle (2016), *Bosch Production Line Performance*, [dữ liệu](https://www.kaggle.com/competitions/bosch-production-line-performance/data) và [quy tắc đánh giá](https://www.kaggle.com/competitions/bosch-production-line-performance/overview/evaluation).
2. A. Ferraro, A. Galli, M. Gallo, V. La Gatta, M. Postiglione & V. Moscato (2026), [ExpLusion: Explanation-driven Late Fusion for enhanced production process monitoring](https://www.sciencedirect.com/science/article/pii/S0360835226003025), Computers & Industrial Engineering 217, 112101. [DOI](https://doi.org/10.1016/j.cie.2026.112101).
3. A. Mangal & N. Kumar (2016), [Using Big Data to Enhance the Bosch Production Line Performance: A Kaggle Challenge](https://doi.org/10.1109/BigData.2016.7840826), IEEE International Conference on Big Data, [bản tác giả, §§3–4, bảng 1 và hình 10](https://arxiv.org/pdf/1701.00705).
4. B. M. Pavlyshenko (2016), [Machine learning, linear and Bayesian models for logistic regression in failure detection problems](https://ieeexplore.ieee.org/abstract/document/7840828), IEEE Big Data, tr. 2046–2050. [DOI](https://doi.org/10.1109/BigData.2016.7840828).
5. L. Culligan, [Bosch Production Line Performance, README và mã lời giải](https://github.com/liamculligan/bosch-production-line-performance).
6. D. Hanley, M. Michailidis, M. Müller & S. Semenov, [Bosch Production Line Performance Competition Winners’ Interview, 3rd Place, Team Data Property Avengers](https://medium.com/kaggle-blog/bosch-production-line-performance-competition-winners-interview-3rd-place-team-data-property-8b24c3747321), Kaggle Blog.
7. [Bảng điểm nội bộ](../stage4/metrics_summary.csv) và [giao thức khóa](../stage4/lock.json).
