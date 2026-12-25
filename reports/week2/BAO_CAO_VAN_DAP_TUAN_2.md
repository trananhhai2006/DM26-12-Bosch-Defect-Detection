# Tuần 2 · Hướng dẫn vấn đáp và kịch bản 5 phút

[Tiến độ và phạm vi thí nghiệm](../../PROGRESS.md#tuan-2) · [Bộ câu hỏi cuối kỳ](../final/VAN_DAP.md)

## 1. Sáu bước cần giải thích

| Notebook | Luận điểm khi trình bày |
| --- | --- |
| [02 · Tiền xử lý](../../notebooks/02_preprocessing.ipynb) | So ô trống và giá trị đo thật trước và sau điền. Với dãy 1, 2, 900, trung vị bằng 2 còn trung bình bằng 301. |
| [03 · Tạo đặc trưng](../../notebooks/03_feature_engineering.ipynb) | Tạo cờ trạm trước khi điền. Hai sản phẩm có cùng số trạm vẫn có thể khác tập trạm. |
| [04 · Mốc ngẫu nhiên](../../notebooks/04_baseline.ipynb) | Kỳ vọng bằng 2.367 × 1.376 / 236.749 ≈ 13,76 lỗi. Số đếm ở một lần rút có thể khác kỳ vọng. |
| [05 · Rừng cô lập](../../notebooks/05_isolation_forest.ipynb) | Mẫu bị tách sớm có đường đi ngắn. Khi đường đi bằng nửa chuẩn, điểm lý thuyết bằng $2^{-1/2} \approx 0{,}707$. |
| [06 · Hệ số ngoại lệ cục bộ](../../notebooks/06_lof.ipynb) | Nếu mật độ trung bình quanh láng giềng là 4 và tại sản phẩm là 2 thì LOF bằng 2. Chuẩn hóa tránh để cột có thang lớn lấn át khoảng cách. |
| [07 · Đánh giá](../../notebooks/07_evaluation.ipynb) | Bảng 4 đối chiếu hai phiên bản. Số lỗi thu hồi ở 1% trả lời trực tiếp câu hỏi công suất. |

## 2. Bằng chứng lựa chọn trên tập xác thực

Mỗi cấu hình được so trong 2.367 lượt. Ưu tiên số lỗi tìm được, phá hòa bằng AP (độ chính xác trung bình qua các ngưỡng).

| Cấu hình | Tuần 2 · Lỗi | Tuần 2 · AP | Cuối kỳ · Lỗi | Cuối kỳ · AP |
| --- | ---: | ---: | ---: | ---: |
| Ngẫu nhiên, hạt giống 42 | 14 | 0,006065 | 14 | 0,006065 |
| IF 128 mẫu/cây | 14 | 0,006404 | 14 | 0,006166 |
| **IF 512 mẫu/cây** | 14 | 0,006873 | 14 | 0,006224 |
| LOF 15 láng giềng | 11 | 0,007801 | 13 | 0,008113 |
| **LOF 35 láng giềng** | 18 | 0,007418 | 16 | 0,007562 |

IF hòa số lỗi nên chọn cấu hình có AP lớn hơn. LOF 35 thắng theo mục tiêu chính dù AP thấp hơn. So sánh này có dùng nhãn xác thực. Không dùng Test để chọn lại cấu hình.

[Mốc ngẫu nhiên](../../results/metrics/Random.json) · [IF ban đầu](../../results/tables/IF_validation.csv) · [LOF ban đầu](../../results/tables/LOF_validation.csv) · [Các lần thử cuối kỳ](../../results/study/models/trials.csv) · [Xác thực cuối kỳ](../../results/study/models/validation.csv)

## 3. Đọc đúng hai đợt đánh giá Test

### 3.1. Tuần 2 ban đầu, 532 biến

| Phương án | Lỗi bắt được | Tỷ lệ đúng | Độ bao phủ | AP | MCC | Học / chấm (giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ngẫu nhiên | 15 | 0,634% | 1,090% | 0,005982 | 0,000694 | 0 / 0,002 |
| IF | 12 | 0,507% | 0,872% | 0,007228 | −0,000981 | 0,130 / 3,181 |
| LOF | 11 | 0,465% | 0,799% | 0,007535 | −0,001540 | 0,104 / 14,971 |

### 3.2. Cuối kỳ, 536 biến

| Phương án | Lỗi bắt được | Tỷ lệ đúng | Độ bao phủ | AP | MCC | Học / chấm (giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ngẫu nhiên | 15 | 0,634% | 1,090% | 0,005982 | 0,000694 | 0 / 0,002 |
| IF | 20 | 0,845% | 1,453% | 0,006451 | 0,003487 | 0,171 / 3,735 |
| LOF | 12 | 0,507% | 0,872% | 0,007815 | −0,000981 | 0,120 / 7,409 |

Trong đợt đầu, LOF gọi kiểm 2.356 hàng đạt và bỏ sót 1.365 lỗi. IF chấm nhanh hơn và bắt thêm một lỗi. Thời gian chấm chỉ tính trên ma trận đã tạo. Tạo ma trận Test ban đầu mất riêng 14,245 giây. Thời gian học LOF gồm chuẩn hóa và PCA.

[Bộ xử lý ban đầu](../../results/metrics/preprocessing.json) · [Thời gian biến đổi](../../results/metrics/test.json) · [Test ban đầu](../../results/tables/test.csv) · [Test cuối kỳ](../../results/study/final/budgets.csv)

**Năm hình của đợt đầu.** [Đường chính xác – bao phủ](../../results/figures/pr_curve.png) · [Phân phối điểm](../../results/figures/scores.png) · [Tỷ lệ đúng](../../results/figures/precision.png) · [Độ bao phủ](../../results/figures/recall.png) · [AP và MCC](../../results/figures/overall.png)

Precision (tỷ lệ đúng) của IF bằng $20/2367$, Recall (độ bao phủ lỗi) bằng $20/1376$. Ma trận có 20 lỗi được gọi kiểm, 2.347 hàng đạt bị gọi kiểm, 1.356 lỗi bỏ sót và 233.026 hàng đạt bỏ qua. Trung bình cần 118,35 lượt để tìm một lỗi. Độ nâng 1,454 lần lấy mốc kỳ vọng 13,76, khác tỷ số 20/15 so với lần chạy thực tế.

MCC (hệ số tương quan Matthews) gần 0 cho thấy liên hệ yếu ở mức kiểm này. Diện tích đường chính xác – bao phủ tính bằng hình thang của LOF là 0,007797 và IF là 0,006434. AP dùng tổng mức tăng độ bao phủ nhân tỷ lệ đúng tại từng bậc. Cả hai xét nhiều ngưỡng nên thứ tự có thể khác số lỗi trong 1% đầu. Diện tích dưới đường tỷ lệ dương thật theo tỷ lệ dương giả (ROC-AUC) lần lượt là 0,5850 và 0,5387. Mốc ngẫu nhiên lý thuyết của chỉ số này là 0,5.

## 4. Hạn chế và hướng phát triển

1. Một tuyến ít gặp nhưng hợp lệ có thể tạo báo giả. Kiểm chứng bằng cách ghép hồ sơ báo giả với hàng đạt cùng loại, cùng tuyến và cùng lô. Đo tỷ lệ báo giả theo tuyến trước khi thay đổi cách lấy mẫu tham chiếu.
2. Tám trục PCA giữ khoảng 17,96% phương sai trên mẫu tham chiếu cuối kỳ. Đây là tỷ lệ biến thiên, không phải tỷ lệ lỗi giữ được. Thử tăng số trục trên xác thực trong khi cố định mẫu, rồi thay cỡ mẫu khi giữ số trục.
3. Cùng lúc thay quần thể học, cách điền và cờ dây chuyền nên chưa thể quy 8 lỗi IF tăng thêm cho riêng một yếu tố. Hai phiên bản cùng dùng một tập cuối, không phải hai lần xác nhận độc lập. Thí nghiệm tiếp theo cần thay từng yếu tố và xác nhận trên lô mới.
4. Duy trì một phần kiểm tra ngẫu nhiên ngoài hàng chờ để ước lượng lỗi lọt. Ghi thời gian xác minh, mức độ nghiêm trọng và số lỗi trên giờ công trước khi đề xuất tăng nhân lực.

## 5. Kịch bản trình bày 5 phút

**0:00–0:40 · Câu hỏi.** “Nếu bàn kiểm chỉ có thể kiểm 1% sản phẩm, chúng ta nên gửi những sản phẩm nào? Trong dữ liệu Bosch, tỷ lệ lỗi thấp hơn 1%. Chỉ dự đoán mọi sản phẩm đều đạt sẽ cho tỷ lệ đúng rất cao nhưng không tìm được lỗi. Vì vậy em cố định số lượt rồi so số lỗi thực sự phát hiện, đồng thời báo số lỗi còn lọt.”

**0:40–1:30 · Dữ liệu.** “Em chia theo từng lớp trước khi giảm số hàng đạt. Em giữ tất cả lỗi của tập huấn luyện và khoảng một phần mười hàng đạt. Hai tập đánh giá giữ tỷ lệ tự nhiên. Em chỉ vào bảng chia dữ liệu để giải thích vì sao không được dùng tỷ lệ lỗi trong mẫu học để dự toán ở nhà máy. Mã sản phẩm giúp tra cứu, nhãn dùng để đánh giá. Cả hai đều nằm ngoài đầu vào.”

**1:30–2:15 · Biến đầu vào.** “Ô trống có thể cho biết nơi thiếu dấu vết đo. Em tạo cờ trạm trước khi điền. Nếu làm ngược, một trạm vắng toàn bộ số đo cũng có thể bị coi là có mặt. Em loại cột thiếu hơn 95%. Bản tuần 2 có 532 biến và điền trung bình. Bản cuối có 536 biến vì thêm bốn cờ chuyền, dùng trung vị học trên hàng đạt. Em tách riêng hai kết quả khi báo cáo.”

**2:15–3:15 · Mô hình.** “Rừng cô lập hỏi sản phẩm có dễ được tách khỏi mẫu đạt hay không. LOF hỏi mật độ quanh sản phẩm có thấp hơn quanh hàng xóm hay không. Với LOF, em chuẩn hóa, giảm chiều rồi tìm láng giềng để giới hạn thời gian và bộ nhớ. Hai bộ phát hiện chỉ học trên hàng đạt. Khi chọn tham số em có dùng nhãn xác thực. Hai cỡ mẫu của rừng hòa về số lỗi nên dùng AP phá hòa. LOF chọn 35 láng giềng vì ở mức 1% bắt nhiều lỗi hơn dù AP thấp hơn.”

**3:15–4:20 · Bằng chứng.** “Em mở bảng 4 của notebook 07. Cùng 2.367 lượt, kỳ vọng ngẫu nhiên là 13,76 lỗi và lần này được 15. Ở tuần 2, IF tìm 12 và LOF tìm 11. Ở bản cuối, IF tìm 20, LOF tìm 12. Chuyển sang ma trận IF, chỉ 20 trong 2.367 lượt là lỗi và 1.356 lỗi vẫn ở ngoài hàng chờ. Như vậy IF có thêm 5 lỗi so với mốc thực nghiệm, nhưng độ bao phủ chỉ khoảng 1,45%. Chênh lệch đó chưa đủ để kết luận có lợi ở mọi lô.”

**4:20–5:00 · Khuyến nghị.** “Sản phẩm lạ có thể vẫn đạt và lỗi thật có thể trông bình thường. Em đề nghị dùng danh sách như gợi ý điều tra, giữ kiểm tra ngẫu nhiên để đo bỏ lọt. Tiếp theo em sẽ kiểm tra báo giả theo tuyến, đo riêng tác động của từng thay đổi và xác nhận trên lô mới. Khi có chi phí thực tế, em sẽ báo số lỗi nghiêm trọng ngăn được trên mỗi giờ kiểm.”

## 6. Ba câu dễ nhầm

- **IF tìm 12 hay 20 lỗi?** Cả hai đúng theo phiên bản. Chỉ rõ 532 hay 536 biến và dùng đúng bảng của lần đó.
- **Vì sao 1% ngân sách không tương ứng 1% độ bao phủ?** Ngân sách chia cho mọi sản phẩm. Độ bao phủ chia cho số sản phẩm lỗi.
- **Có nên chọn lại LOF 15 sau khi thấy Test?** Không. Việc đó biến tập kiểm tra thành tập chọn tham số. Mọi giả thuyết mới cần một quy trình xác nhận độc lập.
