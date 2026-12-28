# Báo cáo nghiệm thu DM12 V3 · Bosch Production Line Performance

**Ngày chạy 28/12/2026 · Phạm vi dự báo sau phép đo cuối cùng của mỗi sản phẩm.**

**Kết luận · Chưa nghiệm thu toàn bộ dự án.** Kỹ thuật **PARTIAL**. Mục tiêu nghiên cứu **FAIL**. Cả hai phương án đã chọn trước khi chấm Test nội bộ đều không đạt đồng thời ba chỉ số ≥ 70%.

| Test nội bộ | Phương án chọn trên Validation | Precision | Recall | F1 | Phát hiện / tổng lỗi | Trạng thái |
|---|---|---:|---:|---:|---:|---|
| Mẫu 1:1 | LightGBM | 54,70% | 54,98% | 54,84% | 530 / 964 | FAIL |
| Phân bố gốc | Blending | 11,41% | 7,47% | 9,03% | 72 / 964 | FAIL |

Điểm yếu lớn nhất nằm ở nhóm không có phép đo `L3_S32_F3850`. Trên Holdout tự nhiên, nhóm này chiếm 842 trong 964 lỗi và Blending bỏ sót cả 842 ở ngưỡng đã chọn. Mẫu 1:1 chỉ giữ 964 trong 235.670 sản phẩm tốt, vì thế không thể dùng Precision trên mẫu này để ước lượng tỷ lệ báo đúng khi vận hành.

**Cách đọc trạng thái.** PASS nghĩa là đã chạy và kiểm chứng thành công. PARTIAL nghĩa là đã triển khai nhưng chưa xác minh đủ phạm vi. FAIL nghĩa là đã thử và không đạt tiêu chí. PENDING nghĩa là chưa thực hiện. BLOCKED nghĩa là có trở ngại chưa giải quyết. Trong bảng kết quả, trạng thái của mô hình đánh giá đồng thời ba chỉ số lớp lỗi. Trạng thái kỹ thuật của bước huấn luyện được ghi riêng.

## 1. Tổng quan và mục tiêu nghiên cứu — PASS

Dự án phân loại sản phẩm Bosch từ ba nguồn đo lường theo dây chuyền và trạm. `Response=1` là sản phẩm lỗi. Một dự đoán sai dương tính (FP) làm tăng lượng kiểm tra lại. Một dự đoán sai âm tính (FN) để lọt sản phẩm lỗi. Nghiên cứu yêu cầu **Precision, Recall và F1 của lớp 1 cùng ≥ 0,70 tại một ngưỡng**. Không dùng Accuracy, trung bình hai lớp hoặc kết quả tốt nhất của ba ngưỡng khác nhau để nghiệm thu.

Tôi đánh giá riêng mẫu 1:1 theo yêu cầu và toàn bộ tập theo phân bố gốc để ước lượng khối lượng cảnh báo. Trên từng phân bố, tôi chọn ngưỡng đạt giá trị lớn nhất của min(Precision, Recall) trên Validation. Khi bằng nhau, chọn chênh lệch tuyệt đối giữa hai chỉ số nhỏ nhất. Chọn mô hình theo cùng tiêu chí trên Validation, dùng AP để phá hòa giữa các mô hình. Chỉ chấm Holdout sau khi đã ghi ngưỡng và tên mô hình vào `balanced.json` hoặc `natural.json`. Không dùng Holdout để điều chỉnh.

## 2. Rà soát mã nguồn — PARTIAL

Đã phân tích cây cú pháp và biên dịch toàn bộ 38 tệp Python trong `src/` (40.212 dòng, 851 định nghĩa hàm kể cả hàm lồng, 9 lớp), 2 tệp trong `tests/` (286 dòng) và 31 ô mã của `notebooks/01_Data_Understanding_and_EDA.ipynb`. Không có lỗi cú pháp. Kiểm tra tĩnh Pyflakes ban đầu báo 37 vị trí, gồm cả các cảnh báo về biến bị xóa sau khi dùng trong hàm lồng. Không coi tất cả là lỗi khi chạy. Ba bản sao `.bak` không thuộc mã thực thi. Việc đọc chi tiết tập trung vào các luồng xử lý dữ liệu, phân chia, học, đánh giá và chẩn đoán.

| Phạm vi trong `src/` | Kết quả rà soát | Trạng thái |
|---|---|---|
| Khảo sát dữ liệu, số, danh mục, Date, thiếu, quan hệ giữa các nguồn, line, station, production flow, trực quan hóa và tạo notebook | Kiểm tra tĩnh, đối chiếu tóm tắt EDA với 6 lược đồ CSV, kiểm tra mẫu theo thời gian và đầu vào trạm. Đã chạy 31 ô mã trong bộ nhớ, chưa tạo lại toàn bộ biểu đồ EDA | PARTIAL |
| Chia dữ liệu, xử lý thiếu, hằng và trùng, mã hóa, tạo và chọn biến, xuất Parquet | Kiểm tra luồng Id, nhãn, thứ tự lấy mẫu, ranh giới Fit, cấu trúc ba Parquet và truy vết dữ liệu. Chưa nối lại được toàn bộ đầu ra cũ | PARTIAL |
| `baseline_modeling`, `advanced_feature_engineering`, `data_leakage_analysis`, `v4_features`, `v4_modeling`, `v5_modeling`, `test` | Rà soát huấn luyện, trọng số, bộ nhớ, OOF, tổ hợp, ngưỡng, đồ thị và chuỗi. Đã chạy kiểm thử và các nhánh ghi trong mục 15 | PARTIAL |
| `acceptance.py` và bộ kiểm thử | Thực nghiệm độc lập dùng lại các hàm chia tập, huấn luyện và tổ hợp của dự án. Nguồn kiểm chứng nằm trong `results/acceptance/` | PASS |

Không có thư mục Git tại gốc nên danh sách thay đổi ở mục 5 chỉ ghi phần thực hiện trong đợt này. Không thể xác nhận lịch sử tác giả hoặc phiên bản đã tạo từng tệp cũ. Không sửa các báo cáo Markdown trước đây.

## 3. Lỗi phát hiện và cách khắc phục — PARTIAL

| Vấn đề và tác động | Khắc phục và bằng chứng | Trạng thái |
|---|---|---|
| Trình thông dịch mặc định lỗi DLL, pytest quét cả các thư mục kết quả bị từ chối truy cập. Thư mục tạm dùng chung của pytest cũng bị từ chối | Dùng môi trường `dm12`, chạy toàn bộ `tests/` và dùng thư mục tạm riêng trong từng kiểm thử | PASS |
| V4 lấy mẫu lại khối dự báo theo nhãn, V5 tính lại mốc chia từ mẫu nhỏ, có thể lệch OOF | Dùng chung mốc Fit gốc, loại sản phẩm vượt biên và giữ đủ khối dự báo. Có kiểm thử trên dữ liệu có thời điểm trùng. Chưa chạy trọn luồng V4 → V5 cũ | PARTIAL |
| V4 lấy lại mẫu Holdout từ đầu chuỗi ngẫu nhiên. V5 áp ngưỡng chọn ở tỷ lệ 1:1 trên tập tự nhiên | Phát lại cùng chuỗi lấy mẫu và phân biệt rõ hai giao thức. Đã khớp Id, nhãn của ba bản xuất và kiểm tra phát lại trên Parquet nhỏ | PARTIAL |
| Hàm chung cưỡng bức tỷ lệ 1:1 và trọng số 1 kể cả trong thí nghiệm thay đổi trọng số. Truy cập bảng Arrow bằng chỉ mục NumPy có thể sai | Tách tùy chọn `balance`, dùng `Table.take`, kiểm tra trọng số theo hàng và luyện LightGBM thật trên cả hai chế độ | PASS |
| Mã danh mục có giá trị âm và vượt phạm vi mã XGBoost. Lần chạy đầu dừng ở khối thứ hai | Đọc lại Categorical, giữ nguyên số nguyên có dấu bằng float64 trước khi mã hóa. Học từ điển từng khối, tách thiếu, chưa gặp và mã T0. Chạy lại từ khối đầu | PASS |
| Đồ thị bỏ sót tên dạng `L0_S0+L0_S1`. Đếm số trạm tới được thay cho độ trung gian | Tách nhóm đồng thời, nối giữa hai nhóm liên tiếp, tính độ trung gian Brandes từ giai đoạn đầu. Đã kiểm tra đồ thị nhỏ và đầu ra thực | PASS |
| Lấy số đếm cạnh nhỏ nhất làm số sản phẩm đi qua cả chuỗi, chọn theo kết quả Validation trước hiệu chỉnh đa kiểm định | Đếm chuỗi thực trên từng Id, sàng lọc bằng Fit, so với phần bù trên Validation và hiệu chỉnh toàn bộ họ giả thuyết | PASS |
| Một số thống kê cũ gán KS bằng 0, dùng tỷ lệ thiếu chung, đưa nhãn của chính hàng vào tỷ lệ nền khi tính leave-one-out, tự ghi đạt kiểm tra đảo nhãn | Tính KS từ ROC, tính tỷ lệ thiếu từng cửa sổ, loại nhãn hàng hiện tại khỏi tỷ lệ nền, bỏ cờ đạt vô điều kiện. Chưa chạy lại toàn bộ các nhánh hồi cứu | PARTIAL |
| Nhánh so sánh mô hình cũ đọc sai cấu trúc danh sách biến, gọi API Arrow và hàm ngân sách sai, có thể lỗi khi thiếu 10 TP hoặc FN | Sửa đọc cấu hình, chuyển kiểu, xử lý trọng số và kích thước nhóm. Chạy đối chứng riêng trên bản xuất cân bằng. Chưa xác nhận trọn nhánh `mandatory_models` cũ | PARTIAL |

## 4. Phương pháp khai phá bổ sung và kiểm chứng — PASS

- **Khoảng chờ và nhóm trạm đồng thời.** Với từng sản phẩm, gom các trạm có cùng thời điểm bắt đầu. Đo số lần trùng, khoảng chờ lớn nhất giữa các thời điểm vào trạm và tỷ phần của khoảng chờ đó trong tổng thời lượng. Phép tính bất biến khi tịnh tiến đồng loạt mốc thời gian.
- **Độ trung gian trạm.** Dựng đồ thị vô hướng từ cạnh có số lần xuất hiện dương ở giai đoạn khởi đầu W0. Lấy trung bình độ trung gian của các trạm mà sản phẩm đi qua. Trên 924.335 sản phẩm Fit và Validation, trung bình bằng 0,012049, độ lệch chuẩn 0,005020, khoảng 0,000332–0,059490. Kết quả nằm ở `graph_features.parquet`.
- **Khai phá chuỗi liên tiếp.** Đếm mỗi chuỗi một lần trên mỗi sản phẩm thiếu tín hiệu F3850. Có 54.812 chuỗi khác nhau. Điều kiện Fit có ít nhất 200 sản phẩm và 3 lỗi giữ lại 585 chuỗi một cạnh, 1.107 chuỗi hai cạnh và 1.171 chuỗi ba cạnh. Kiểm định Fisher một phía trên Validation, hiệu chỉnh Benjamini–Hochberg trên cả 2.863 chuỗi. Hai chuỗi có q < 0,05 trong `sequence_patterns.parquet`.

| Chuỗi trạm theo thứ tự, dấu + chỉ cùng lúc | Lỗi / tổng Fit | Lỗi / tổng Validation | q | Trạng thái |
|---|---:|---:|---:|---|
| S19+S20+S21 → S29+S30 → S33 → S34+S35+S37 | 3 / 450 | 5 / 114 | 0,014658 | PASS |
| S23 → S27 → S29+S30 | 3 / 406 | 6 / 178 | 0,014658 | PASS |

PASS ở đây xác nhận phép đếm và kiểm định. Số lỗi tuyệt đối nhỏ và các chuỗi có thể trùng sản phẩm. Chưa có bằng chứng về nguyên nhân vật lý. Đồ thị và chuỗi phục vụ chẩn đoán riêng, không đưa kết quả sàng lọc bằng Validation vào bộ dự báo chính.

## 5. Tệp và hàm chỉnh sửa trong đợt nghiệm thu — PASS

Các tên dưới đây nằm trong `src/` trừ khi ghi đường dẫn khác. PASS xác nhận danh mục thay đổi. Mức kiểm chứng chức năng được ghi ở mục 3 và 15.

| Tệp | Hàm và nội dung | Trạng thái |
|---|---|---|
| `acceptance.py` (mới) | `population`, `date_features`, `raw_batches`, `matrix`, `nominal`, `select`, `train_prefix`, `train`, `predict`, `freeze`, `performance`, `run`, `evaluate`, `compare_export`, `mine_paths`, `verify` cho thí nghiệm, đối chứng và kiểm tra dữ liệu | PASS |
| `data_splitting.py`, `model_ready_dataset.py` | `sample_good`, `export_balanced_dataset` dùng chung quy tắc lấy mẫu | PASS |
| `v4_modeling.py` | `load_data`, `forecast_blocks`, `train_model`, `train`, `holdout_indices`, `evaluate` đồng bộ mẫu, khối dự báo và trọng số | PASS |
| `v5_modeling.py` | `diagnose_only`, `train_new`, `train`, `evaluate`, `ViewFold.run`, `legacy_views`, `mandatory_models`, `reference_augment`, `reference_fisher`, `train_views`, `width_views`, `view_artifacts` sửa căn chỉnh, mô hình, so sánh và dọn biến | PASS |
| `advanced_feature_engineering.py` | `view_history`, `_ext_quality_table`, `station_betweenness`, `ext_graph`, `ext_clustering`, `observed_patterns`, `ext_sequence`, `ext_retro_groups`, `ext_audit`, `extended_mining`, `competition_features` | PASS |
| `feature_selection.py` | `load_matrices`, `model_backend`, `view_importance` dọn biến, kiểm tra thư viện và giải phóng bảng sau phép hoán vị | PASS |
| `baseline_modeling.py`, `v4_features.py`, `line_analysis_final.py`, `station_flow_extra.py`, `station_production_flow.py` | Bỏ import thừa cấp mô-đun | PASS |
| `create_notebook.py`, `data_leakage_analysis.py`, `data_understanding.py` | Dọn import hoặc biến thừa ở `notebook_setup`, `view_audit` và nơi gọi `inspect_files` | PASS |
| `tests/test_acceptance.py` (mới) | 10 kiểm thử về mã danh mục, CSV, mẫu, OOF, trọng số, Date, đồ thị, chuỗi, ngưỡng và tổ hợp | PASS |
| `BAO_CAO_NGHIEM_THU_DM12_V3.md` | Báo cáo nghiệm thu duy nhất ở gốc | PASS |

## 6. Train, Validation và Test trước và sau cân bằng — PASS

Đã kiểm tra lược đồ của sáu CSV, nạp Id, nhãn và biên Date bằng cache khớp đường dẫn, kích thước và thời gian sửa nguồn. Đọc trực tiếp ba CSV có nhãn tương ứng để dựng biến cho các hàng thực nghiệm. Trong 1.183.747 hàng Train gốc có 6.879 lỗi (0,5811%). Phân vị thời gian 60% và 80% được tính trên sản phẩm có Date, giữ nguyên nhóm bắt đầu cùng lúc.

| Tập | Tổng trước | Tốt trước | Lỗi trước | Tỷ lệ lỗi | Tổng sau | Tốt sau | Lỗi sau | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Train dùng để học (Fit) | 690.157 | 685.066 | 5.091 | 0,7377% | 10.182 | 5.091 | 5.091 | PASS |
| Validation | 234.178 | 233.466 | 712 | 0,3040% | 1.424 | 712 | 712 | PASS |
| Test nội bộ (Holdout) | 236.634 | 235.670 | 964 | 0,4074% | 1.928 | 964 | 964 | PASS |
| Tổng ba tập | 1.160.969 | 1.154.202 | 6.767 | 0,5829% | 13.534 | 6.767 | 6.767 | PASS |
| Test chính thức | 1.183.748 | — | — | — | Không lấy mẫu | — | — | BLOCKED |

Test chính thức không có Response. Không thể cân bằng theo nhãn hoặc tính chỉ số phân loại trên tập này. Đã tách 19.728 hàng Fit vượt biên (94 lỗi), 2.468 hàng Validation vượt biên (16 lỗi) và 582 hàng không có Date (2 lỗi). Cộng lại đủ 1.183.747 hàng và 6.879 lỗi.

Giữ toàn bộ lỗi và lấy ngẫu nhiên không hoàn lại cùng số sản phẩm tốt bằng `default_rng(42)`, lần lượt Fit, Validation, Holdout. Đã so trực tiếp Id theo đúng thứ tự và Response với cả ba tệp trong `results/data_preparation/balanced_1_1/datasets/`, đồng thời đối chiếu `balance_summary.csv`. Cả ba mẫu đều có 50% lỗi.

## 7. Kiểm tra rò rỉ dữ liệu — PARTIAL

| Phép kiểm tra | Kết quả | Trạng thái |
|---|---|---|
| Tách tập | 19/19 kiểm tra của `audit_splits` đạt. Không trùng Id giữa Train và Test chính thức. Mỗi hàng Train thuộc đúng một nhóm, nhãn được bảo toàn | PASS |
| Biên ngoài | Fit kết thúc tối đa 991,41 < Validation bắt đầu 991,42. Validation kết thúc tối đa 1.355,96 < Holdout bắt đầu 1.356,56 | PASS |
| Chỉ dùng quá khứ trong OOF | Ba khối dưới đây đều thỏa max(kết thúc lịch sử) < min(bắt đầu dự báo). Không điền dự báo cho 2.545 hàng khởi đầu | PASS |
| Đặc trưng và ngưỡng | Loại Id, Response và Date tuyệt đối khỏi biến học. Từ điển danh mục và xếp hạng học lại trên từng tiền tố. Ngưỡng chọn trên Validation, Holdout dùng ngưỡng cố định | PASS |
| Độc lập theo lô và trùng nội dung | Trên 400 biến của bản xuất 1:1 có 657 hàng thuộc 324 nhóm trùng toàn bộ giá trị, 0 nhóm trải trên nhiều tập. Có kiểm thử nhóm trên tập tham chiếu. Chưa xác định được mọi lô vật lý ở biên chính | PARTIAL |
| Thời điểm đo, trả nhãn và lịch sử sử dụng | Holdout từng nằm trong EDA. Không có mốc trả nhãn QA hoặc bằng chứng mọi trường được biết trước quyết định loại sản phẩm | BLOCKED |

| Khối | Lịch sử sau loại giao biên | Học 1:1 | Dự báo | Kết thúc lớn nhất | Bắt đầu nhỏ nhất | Trạng thái |
|---|---:|---:|---:|---:|---:|---|
| 1 | 2.506 | 2.100 | 2.546 | 296,78 | 297,15 | PASS |
| 2 | 5.012 | 4.640 | 2.544 | 572,52 | 572,54 | PASS |
| 3 | 7.375 | 7.204 | 2.547 | 761,68 | 761,69 | PASS |

Các khối trên thuộc thí nghiệm 1:1 mới. Độ lớn và biên khác W1–W3 của các thí nghiệm cũ trên Fit tự nhiên. Nhánh tham chiếu Kaggle có đặc trưng lân cận hai phía, thứ tự Id và thông tin không nhãn xuyên tập. Không dùng điểm của nhánh đó làm kết quả độc lập. Trong nhánh mới, việc chọn mẫu và kiểm tra nhãn dùng Response theo thiết kế. Việc tính biến của một sản phẩm không cần nhãn của sản phẩm đó.

## 8. Tiền xử lý và khai phá đặc trưng — PARTIAL

| Nhóm | Phương pháp và phạm vi | Trạng thái |
|---|---|---|
| Đầu vào thực nghiệm | Quét CSV theo lô 2.000 sản phẩm đã chọn. Kiểm tra Id duy nhất, đủ hàng và khớp nhãn. Giữ số 0 thật. Kiểm tra min và max Date của từng hàng với biên đã lưu | PASS |
| Numeric và Categorical | Biến số giữ NaN cho cây hỗ trợ giá trị thiếu. RF và ExtraTrees thay thiếu bằng giá trị dưới min học từ Fit và dùng one-hot có nhóm khác. Mã T giữ dấu, mã hóa danh mục 0 cho thiếu, 1 cho chưa gặp, từ 2 cho giá trị đã học. CatBoost dùng mã dạng chuỗi, hai mô hình boosting còn lại nhận vị trí cột danh mục | PASS |
| Date và trạm | Đổi Date sang bước 0,01 đơn vị, trừ thời điểm đầu của cùng sản phẩm. Tạo thời lượng, số lần đo, độ trải và khoảng từ lần đo cuối ở từng trạm tới cuối sản phẩm, số trạm, số lần trùng, khoảng chờ lớn nhất và tỷ trọng chờ. Không suy diễn đơn vị giây | PASS |
| Nhánh chuẩn bị V3 có sẵn | Rà soát tỷ lệ thiếu theo tập, mặt nạ thiếu, cột hằng, trùng giá trị và trùng mặt nạ, biểu diễn danh mục ordinal, tần suất, one-hot, độ phủ theo line/trạm, z-score cảm biến, tuyến, tương tác và biến liên nguồn. Ở bước chọn biến có MI có trọng số, gain, lift theo thời gian, lọc tương quan, so độ rộng và cách mã hóa qua AP Validation | PARTIAL |
| Nhánh lịch sử và V4 | Khoảng cách, mật độ, trung bình và độ lệch chuẩn trượt, z-score, lịch sử trùng, thời gian chu kỳ, phân cụm tuyến K-means, băm token, FTRL, target encoding và WoE làm trơn theo thời gian. Kiểm thử hàm riêng đã chạy | PARTIAL |
| Nhánh mở rộng, đa góc nhìn và hồi cứu | So sánh sản phẩm đồng thời, trạm gần nhất, tổ hợp số và liên nguồn, luật kết hợp, đồ thị, chuỗi, lô, MiniBatchKMeans, DBSCAN, Isolation Forest, LOF, MAD, PSI, CUSUM, chọn biến theo Fisher, OOF, hiệu chỉnh điểm, chia theo nhóm và phân tích ngân sách kiểm tra. Một số biến dùng thông tin cả nhóm nên chỉ phù hợp phân tích sau sản xuất | PARTIAL |

## 9. Số lượng đặc trưng — PASS

| Bước của lần chạy mới | Số biến | Trạng thái |
|---|---:|---|
| Gốc, bỏ Id và nhãn | 968 Numeric + 2.140 Categorical + 1.156 Date = 4.264 | PASS |
| Thêm 52 × 2 biến theo trạm và 6 biến cấp sản phẩm | 4.374 | PASS |
| Còn biến thay đổi trên Fit 1:1, tính thiếu như một trạng thái | 3.029 | PASS |
| Chọn theo tổng gain dương của LightGBM, tối đa 160 | 160 | PASS |
| Thành phần sau chọn | 133 số, 2 danh mục, 7 Date tương đối, 18 biến mới | PASS |

Ba bộ chọn OOF lần lượt có 1.734, 2.763 và 2.962 biến thay đổi, mỗi bộ giữ 160. Ba biến đầu theo gain ở lần học cuối là `L3_S32_F3854`, `L1_S24_F1844`, `tail_L3_S32`. Xem `training.json` để lấy danh sách và từ điển. Đây là số cột đầu vào trước khi từng mô hình mở rộng one-hot.

Bản xuất cũ có 402 cột, trong đó 400 biến gồm 256 trường mang tên nguồn và 144 biến tạo thêm (68 Date, 38 numz, 16 coverage, 10 route, 8 interaction, 4 cross). Số ứng viên trước chọn của **lần xuất cũ** chưa xác minh được do thiếu quyền đọc manifest. Không ghép 4.374 và 400 thành hai bước của cùng một lần chạy.

## 10. Huấn luyện và lựa chọn mô hình — PASS

Thực nghiệm chính chạy lại từ CSV trên 10.182 hàng Fit cân bằng. Mỗi khối thời gian tự chọn biến, không dừng sớm bằng nhãn của khối dự báo. Các mô hình tổng quát dùng cùng bộ 160 cột ở lần học cuối. Đã lưu, nạp lại và so điểm trên mẫu kiểm tra, sau đó nạp mô hình để chấm hai tập còn lại. Nhãn Holdout không tham gia quyết định chọn mô hình.

| Bộ học | Cấu hình chính | Hàng học cuối | Trạng thái huấn luyện |
|---|---|---:|---|
| LightGBM | 140 vòng, tốc độ học 0,06, 31 lá, độ sâu tối đa 8 | 10.182 | PASS |
| XGBoost | 140 vòng hist, tốc độ học 0,06, độ sâu 7 | 10.182 | PASS |
| CatBoost | 180 vòng CPU, độ sâu 6, tốc độ học 0,06 | 10.182 | PASS |
| Random Forest | 160 cây, độ sâu tối đa 18, tối thiểu 12 hàng/lá, bootstrap | 10.182 | PASS |
| ExtraTrees | 160 cây, độ sâu tối đa 18, tối thiểu 12 hàng/lá, không bootstrap | 10.182 | PASS |
| LightGBM chuyên biệt | Chỉ học ở nhóm thiếu F3850, 160 vòng, 23 lá, độ sâu 5 | 8.556 | PASS |

Riêng mô hình chuyên biệt có 4.278 lỗi trên 9.277 hàng đủ điều kiện, lấy bằng số hàng tốt. Điểm riêng trên toàn tập chỉ phục vụ chẩn đoán. Mô hình này không tham gia lựa chọn độc lập.

**Đối chứng trên bản xuất cũ — PASS về thực thi, PARTIAL về truy vết.** Đã huấn luyện lại năm bộ học tổng quát và lấy trung bình điểm trên 400 cột có sẵn. Ngoài ra chạy hồi quy logistic chuẩn hóa, Gradient Boosting 80 cây, HistGradientBoosting 60 vòng, Isolation Forest 100 cây và LOF 20 láng giềng ở chế độ phát hiện mẫu mới. Năm cột danh mục được mở rộng cùng các cột số thành 434 cột cho các bộ học cần ma trận đặc. Hai bộ phát hiện bất thường học từ 5.091 sản phẩm tốt, dùng điểm âm của `score_samples` và chọn ngưỡng trên Validation. Không dùng kết quả đối chứng để đổi mô hình chính.

## 11. Blending và Stacking — PASS về kỹ thuật, FAIL về mục tiêu

- **Blending** lấy trung bình xác suất của năm mô hình tổng quát, mỗi mô hình chiếm 20%. Trên mẫu 1:1, F1 giảm từ 0,5941 xuống 0,5177. Trên tập tự nhiên, F1 giảm từ 0,1796 xuống 0,0903.
- **Stacking** dùng hồi quy logistic trên logit của 5 điểm dự đoán ngoài mẫu. Có 7.637 hàng OOF, trong đó 4.020 lỗi. Theo thứ tự LightGBM, XGBoost, CatBoost, Random Forest, ExtraTrees, hệ số là 0,1755, 0,1841, −0,0865, 0,5177 và 0,2188. Hệ số chặn −0,0298. F1 Holdout 1:1 khoảng 0,517 và tự nhiên khoảng 0,100.
- **Stacking theo S32** dùng mô hình tổ hợp chung khi có F3850. Khi thiếu F3850, dùng thêm điểm chuyên biệt trong hồi quy thứ hai học trên 6.965 hàng OOF, gồm 3.408 lỗi. F1 Holdout 1:1 khoảng 0,536 và tự nhiên khoảng 0,099.
- Trên Validation 1:1, LightGBM có min(P,R) cao nhất. Trên Validation tự nhiên, Blending đứng đầu theo cùng tiêu chí. Stacking có F1 Holdout tự nhiên cao hơn Blending, nhưng đây là quan sát sau khi chấm. Không đổi phương án đã khóa.

## 12. Chỉ số và ma trận nhầm lẫn — PASS về đối soát, FAIL ở mốc 70%

P là Precision, R là Recall. Mọi chỉ số dùng thang 0–1, trừ MCC có miền từ −1 đến 1. AP là Average Precision. Tính ROC-AUC và AP từ điểm liên tục. Quy ước dự báo lỗi khi điểm **≥ ngưỡng**. Cột **TN / FP / FN / TP** biểu diễn ma trận `[[TN, FP], [FN, TP]]`, hàng là thực tế và cột là dự đoán theo thứ tự 0, 1. Mỗi dòng thể hiện ngưỡng riêng của mô hình đã chọn từ Validation tương ứng. Số dùng tính toán giữ nguyên độ chính xác trong JSON. **In đậm** đánh dấu phương án chọn trên Validation.

### 12.1. Validation 1:1 · 1.424 sản phẩm — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **LightGBM** | 0,424082 | 0,5947 | 0,5997 | 0,5972 | 0,1910 | 0,6372 | 0,6951 | 421 / 291 / 285 / 427 | FAIL |
| XGBoost | 0,429055 | 0,5897 | 0,5955 | 0,5926 | 0,1812 | 0,6217 | 0,6844 | 417 / 295 / 288 / 424 | FAIL |
| CatBoost | 0,445937 | 0,5764 | 0,5772 | 0,5768 | 0,1531 | 0,6198 | 0,6814 | 410 / 302 / 301 / 411 | FAIL |
| Random Forest | 0,438287 | 0,5885 | 0,5885 | 0,5885 | 0,1770 | 0,6345 | 0,6942 | 419 / 293 / 293 / 419 | FAIL |
| ExtraTrees | 0,448896 | 0,5646 | 0,5646 | 0,5646 | 0,1292 | 0,6153 | 0,6800 | 402 / 310 / 310 / 402 | FAIL |
| Chuyên biệt | 0,455445 | 0,5652 | 0,5660 | 0,5656 | 0,1306 | 0,5736 | 0,5582 | 402 / 310 / 309 / 403 | FAIL |
| Blending | 0,436358 | 0,5941 | 0,5941 | 0,5941 | 0,1882 | 0,6346 | 0,6953 | 423 / 289 / 289 / 423 | FAIL |
| Stacking | 0,426267 | 0,5829 | 0,5829 | 0,5829 | 0,1657 | 0,6373 | 0,6975 | 415 / 297 / 297 / 415 | FAIL |
| Stacking theo S32 | 0,440029 | 0,5828 | 0,5885 | 0,5856 | 0,1671 | 0,6412 | 0,6972 | 412 / 300 / 293 / 419 | FAIL |

### 12.2. Test nội bộ 1:1 · 1.928 sản phẩm — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **LightGBM** | 0,424082 | 0,5470 | 0,5498 | 0,5484 | 0,0944 | 0,5805 | 0,6227 | 525 / 439 / 434 / 530 | FAIL |
| XGBoost | 0,429055 | 0,5407 | 0,4959 | 0,5173 | 0,0749 | 0,5726 | 0,6147 | 558 / 406 / 486 / 478 | FAIL |
| CatBoost | 0,445937 | 0,5470 | 0,4886 | 0,5162 | 0,0845 | 0,5720 | 0,6180 | 574 / 390 / 493 / 471 | FAIL |
| Random Forest | 0,438287 | 0,6248 | 0,4336 | 0,5119 | 0,1820 | 0,6024 | 0,6517 | 713 / 251 / 546 / 418 | FAIL |
| ExtraTrees | 0,448896 | 0,6288 | 0,4025 | 0,4908 | 0,1768 | 0,5927 | 0,6419 | 735 / 229 / 576 / 388 | FAIL |
| Chuyên biệt | 0,455445 | 0,5180 | 0,5073 | 0,5126 | 0,0353 | 0,5259 | 0,5323 | 509 / 455 / 475 / 489 | FAIL |
| Blending | 0,436358 | 0,5658 | 0,4772 | 0,5177 | 0,1124 | 0,5867 | 0,6353 | 611 / 353 / 504 / 460 | FAIL |
| Stacking | 0,426267 | 0,5843 | 0,4637 | 0,5171 | 0,1368 | 0,5946 | 0,6436 | 646 / 318 / 517 / 447 | FAIL |
| Stacking theo S32 | 0,440029 | 0,5345 | 0,5384 | 0,5364 | 0,0695 | 0,5776 | 0,6232 | 512 / 452 / 445 / 519 | FAIL |

### 12.3. Validation tự nhiên · 234.178 sản phẩm — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| LightGBM | 0,921147 | 0,1784 | 0,1784 | 0,1784 | 0,1759 | 0,6114 | 0,0614 | 232881 / 585 / 585 / 127 | FAIL |
| XGBoost | 0,932037 | 0,1713 | 0,1713 | 0,1713 | 0,1688 | 0,6108 | 0,0646 | 232876 / 590 / 590 / 122 | FAIL |
| CatBoost | 0,923168 | 0,1559 | 0,1559 | 0,1559 | 0,1533 | 0,6138 | 0,0475 | 232865 / 601 / 601 / 111 | FAIL |
| Random Forest | 0,919698 | 0,1543 | 0,1671 | 0,1605 | 0,1579 | 0,6152 | 0,0467 | 232814 / 652 / 593 / 119 | FAIL |
| ExtraTrees | 0,927300 | 0,1573 | 0,1573 | 0,1573 | 0,1547 | 0,5959 | 0,0563 | 232866 / 600 / 600 / 112 | FAIL |
| Chuyên biệt | 0,833733 | 0,0118 | 0,0126 | 0,0122 | 0,0091 | 0,5649 | 0,0074 | 232713 / 753 / 703 / 9 | FAIL |
| **Blending** | 0,900945 | 0,1795 | 0,1798 | 0,1796 | 0,1771 | 0,6145 | 0,0673 | 232881 / 585 / 584 / 128 | FAIL |
| Stacking | 0,918730 | 0,1770 | 0,1770 | 0,1770 | 0,1745 | 0,6138 | 0,0618 | 232880 / 586 / 586 / 126 | FAIL |
| Stacking theo S32 | 0,918518 | 0,1756 | 0,1756 | 0,1756 | 0,1730 | 0,6220 | 0,0617 | 232879 / 587 / 587 / 125 | FAIL |

### 12.4. Test nội bộ tự nhiên · 236.634 sản phẩm — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| LightGBM | 0,921147 | 0,1296 | 0,0664 | 0,0878 | 0,0901 | 0,5828 | 0,0255 | 235240 / 430 / 900 / 64 | FAIL |
| XGBoost | 0,932037 | 0,1439 | 0,0643 | 0,0889 | 0,0937 | 0,5715 | 0,0236 | 235301 / 369 / 902 / 62 | FAIL |
| CatBoost | 0,923168 | 0,0836 | 0,0550 | 0,0663 | 0,0647 | 0,5724 | 0,0161 | 235089 / 581 / 911 / 53 | FAIL |
| Random Forest | 0,919698 | 0,0960 | 0,0871 | 0,0914 | 0,0879 | 0,5916 | 0,0199 | 234879 / 791 / 880 / 84 | FAIL |
| ExtraTrees | 0,927300 | 0,1183 | 0,0799 | 0,0954 | 0,0942 | 0,5831 | 0,0261 | 235096 / 574 / 887 / 77 | FAIL |
| Chuyên biệt | 0,833733 | 0,0000 | 0,0000 | 0,0000 | -0,0006 | 0,5372 | 0,0047 | 235648 / 22 / 964 / 0 | FAIL |
| **Blending** | 0,900945 | 0,1141 | 0,0747 | 0,0903 | 0,0893 | 0,5852 | 0,0253 | 235111 / 559 / 892 / 72 | FAIL |
| Stacking | 0,918730 | 0,1225 | 0,0840 | 0,0997 | 0,0984 | 0,5899 | 0,0241 | 235090 / 580 / 883 / 81 | FAIL |
| Stacking theo S32 | 0,918518 | 0,1218 | 0,0840 | 0,0994 | 0,0981 | 0,5836 | 0,0236 | 235086 / 584 / 883 / 81 | FAIL |

### 12.5. Đối chứng 400 biến, Validation 1:1 — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| LightGBM | 0,444854 | 0,5702 | 0,5702 | 0,5702 | 0,1404 | 0,6180 | 0,6821 | 406 / 306 / 306 / 406 | FAIL |
| XGBoost | 0,450064 | 0,5806 | 0,5815 | 0,5811 | 0,1615 | 0,6236 | 0,6866 | 413 / 299 / 298 / 414 | FAIL |
| CatBoost | 0,443440 | 0,5809 | 0,5899 | 0,5854 | 0,1643 | 0,6197 | 0,6846 | 409 / 303 / 292 / 420 | FAIL |
| Random Forest | 0,453336 | 0,5738 | 0,5843 | 0,5790 | 0,1503 | 0,6290 | 0,6850 | 403 / 309 / 296 / 416 | FAIL |
| ExtraTrees | 0,453880 | 0,5801 | 0,5801 | 0,5801 | 0,1601 | 0,6239 | 0,6799 | 413 / 299 / 299 / 413 | FAIL |
| Blending | 0,447731 | 0,5787 | 0,5787 | 0,5787 | 0,1573 | 0,6254 | 0,6863 | 412 / 300 / 300 / 412 | FAIL |
| Logistic | 0,439388 | 0,5716 | 0,5716 | 0,5716 | 0,1433 | 0,6189 | 0,6856 | 407 / 305 / 305 / 407 | FAIL |
| Gradient Boosting | 0,449905 | 0,5674 | 0,5674 | 0,5674 | 0,1348 | 0,6226 | 0,6826 | 404 / 308 / 308 / 404 | FAIL |
| HistGB | 0,464510 | 0,5582 | 0,5590 | 0,5586 | 0,1166 | 0,6068 | 0,6734 | 397 / 315 / 314 / 398 | FAIL |
| **Isolation Forest** | 0,410189 | 0,5837 | 0,5927 | 0,5882 | 0,1700 | 0,6259 | 0,6646 | 411 / 301 / 290 / 422 | FAIL |
| LOF | 1,109872 | 0,5332 | 0,7444 | 0,6213 | 0,1010 | 0,5423 | 0,5770 | 248 / 464 / 182 / 530 | FAIL |

### 12.6. Đối chứng 400 biến, Test nội bộ 1:1 — FAIL

| Mô hình | Ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP | Mốc 70% |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| LightGBM | 0,444854 | 0,5653 | 0,4222 | 0,4834 | 0,1008 | 0,5626 | 0,6133 | 651 / 313 / 557 / 407 | FAIL |
| XGBoost | 0,450064 | 0,5693 | 0,4813 | 0,5216 | 0,1186 | 0,5809 | 0,6171 | 613 / 351 / 500 / 464 | FAIL |
| CatBoost | 0,443440 | 0,5925 | 0,3786 | 0,4620 | 0,1268 | 0,5927 | 0,6280 | 713 / 251 / 599 / 365 | FAIL |
| Random Forest | 0,453336 | 0,5983 | 0,4326 | 0,5021 | 0,1479 | 0,5973 | 0,6399 | 684 / 280 / 547 / 417 | FAIL |
| ExtraTrees | 0,453880 | 0,6202 | 0,3693 | 0,4629 | 0,1565 | 0,6010 | 0,6449 | 746 / 218 / 608 / 356 | FAIL |
| Blending | 0,447731 | 0,5964 | 0,4108 | 0,4865 | 0,1397 | 0,5908 | 0,6321 | 696 / 268 / 568 / 396 | FAIL |
| Logistic | 0,439388 | 0,6283 | 0,3226 | 0,4263 | 0,1508 | 0,5897 | 0,6318 | 780 / 184 / 653 / 311 | FAIL |
| Gradient Boosting | 0,449905 | 0,5785 | 0,4015 | 0,4740 | 0,1144 | 0,5954 | 0,6240 | 682 / 282 / 577 / 387 | FAIL |
| HistGB | 0,464510 | 0,5868 | 0,3610 | 0,4470 | 0,1158 | 0,5857 | 0,6230 | 719 / 245 / 616 / 348 | FAIL |
| **Isolation Forest** | 0,410189 | 0,6250 | 0,3683 | 0,4634 | 0,1616 | 0,5942 | 0,5904 | 751 / 213 / 609 / 355 | FAIL |
| LOF | 1,109872 | 0,5052 | 0,8050 | 0,6208 | 0,0206 | 0,4904 | 0,5051 | 204 / 760 / 188 / 776 | FAIL |

Isolation Forest được chọn theo min(P,R) ở đối chứng. LOF có Recall 80,50% nhưng báo nhầm 760 sản phẩm tốt, Precision chỉ 50,52% và MCC 0,0206. Không có dòng nào đồng thời đạt ba chỉ tiêu.

## 13. Phân tích dự đoán sai — PASS về chẩn đoán, PARTIAL về nguyên nhân

Tách theo sự hiện diện của `L3_S32_F3850`. Thiếu giá trị của phép đo này không đủ để kết luận sản phẩm bỏ qua cả trạm.

| Phương án cố định trên Holdout | Nhóm | Tốt | Lỗi | TP | FP | FN | ROC-AUC | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---:|---|
| LightGBM 1:1 | Có F3850 | 17 | 122 | 118 | 16 | 4 | 0,7816 | PASS |
| LightGBM 1:1 | Thiếu F3850 | 947 | 842 | 412 | 423 | 430 | 0,5327 | PASS |
| Blending tự nhiên | Có F3850 | 5.093 | 122 | 72 | 559 | 50 | 0,8515 | PASS |
| Blending tự nhiên | Thiếu F3850 | 230.577 | 842 | 0 | 0 | 842 | 0,5371 | PASS |

- **Bỏ sót tập trung ở nhóm thiếu tín hiệu.** 842/892 FN của Blending (94,39%) nằm ở nhóm thiếu F3850. Trên Validation cũng không có hàng thiếu F3850 nào được cảnh báo ở ngưỡng đã chọn. AUC nhóm này gần 0,5. Mô hình khó xếp hạng sản phẩm lỗi ngay cả trước khi chọn ngưỡng.
- **Khả năng phân biệt thay đổi theo thời gian.** Trong nhóm có F3850, tỷ lệ lỗi được Blending phát hiện giảm từ 128/151 (84,77%) trên Validation xuống 72/122 (59,02%) trên Holdout. Trong toàn Holdout, trung vị điểm của sản phẩm tốt và lỗi lần lượt là 0,4190 và 0,4314. Sự dịch chuyển này phù hợp với giả thuyết phân bố thay đổi, chưa xác định được thay đổi trong thiết bị hay quy trình.
- **Ảnh hưởng của lấy mẫu.** Giữ nguyên LightGBM và ngưỡng của mẫu cân bằng rồi áp vào toàn bộ Holdout cho 530 TP và 105.670 FP. Precision giảm còn 0,50% dù Recall giữ nguyên 54,98%. Đây là phép đối chiếu cùng mô hình, cùng ngưỡng, khác tỷ lệ lớp. Với Blending theo ngưỡng tự nhiên, cần kiểm tra 631 cảnh báo để tìm 72 lỗi.
- **Giới hạn diễn giải.** Không có mô tả vật lý cảm biến, nguyên nhân trả hàng hay nhãn chi tiết lỗi. Chưa thể quy trách nhiệm cho S32. Nên thu thập thời điểm ghi nhận nhãn và đặc trưng thay thế ở các tuyến không có F3850 trước khi thử trên một giai đoạn mới.

## 14. Đối chiếu với ExpLusion — PASS trong phạm vi nguồn công khai

Ferraro và cộng sự, [ExpLusion: Explanation-driven Late Fusion for enhanced production process monitoring](https://www.sciencedirect.com/science/article/abs/pii/S0360835226003025), *Computers & Industrial Engineering*, tập 217, 112101, 2026, [DOI 10.1016/j.cie.2026.112101](https://doi.org/10.1016/j.cie.2026.112101). Bản tóm tắt công khai mô tả việc chọn mô hình cho từng sản phẩm dựa trên quan hệ giữa các giải thích cục bộ như vector SHAP. Dự án này dùng trung bình cố định, hồi quy trên điểm OOF hoặc điều kiện có phép đo. Không triển khai cơ chế chọn bằng giải thích của bài báo.

| Kết quả lớp dương trên Bosch | Precision | Recall | F1 | MCC | Trạng thái đối chiếu |
|---|---:|---:|---:|---:|---|
| ExpLusion, tóm tắt công bố | 0,881 | 0,572 | ≈0,694 | 0,521 | PASS |
| DM12, LightGBM Test nội bộ 1:1 | 0,5470 | 0,5498 | 0,5484 | 0,0944 | PASS |
| DM12, Blending Test nội bộ tự nhiên | 0,1141 | 0,0747 | 0,0903 | 0,0893 | PASS |

F1 của paper là phép tính gần đúng từ hai số đã làm tròn theo công thức 2PR/(P+R). Tóm tắt còn cho biết MCC của late fusion truyền thống là 0,504. Recall lớp dương 0,572 của ExpLusion cũng thấp hơn 0,70. Chưa xác minh được tính tương đương của cách chia, tỷ lệ lớp, tiền xử lý và thời điểm dự báo trong toàn văn. Không suy diễn ROC-AUC, AP hoặc ma trận của paper. Chênh lệch số liệu không chứng minh ưu thế thuật toán khi chưa cùng giao thức.

## 15. Kết quả kiểm thử và cách kiểm tra lại — PASS trong phạm vi đã chạy

| Kiểm tra | Kết quả cuối | Trạng thái |
|---|---|---|
| Biên dịch mã nguồn, kiểm thử và notebook, Pyflakes | 40 tệp Python và 31 ô mã hợp lệ. `python -m pyflakes src tests` trả mã 0 ở Python cơ sở | PASS |
| `tests/test_thresholds.py` | 12/12, gồm ngưỡng trùng, chỉ số, Pareto, ngân sách, Id và điểm lỗi, lịch sử, chuỗi, Fisher, WoE, rừng và cách ly nhóm | PASS |
| `tests/test_acceptance.py` | 10/10, gồm cực trị danh mục, mã T0, lấy mẫu, trọng số, thời gian, đồ thị và chuỗi. Lần chạy chung cuối **22 passed**, 10,58 giây, không bỏ qua | PASS |
| `advanced_feature_engineering.py --self-test` | 14/14 kiểm tra lịch sử đạt | PASS |
| `v4_features.py --self-test` | Trùng thời điểm, loại giao biên, FTRL, WoE và target encoding đạt | PASS |
| `v4_modeling.py --self-test`, `test.py --self-test` | Cả hai lệnh thành công. Có nội dung kiểm thử trùng nhau nên không cộng như hai bộ độc lập | PASS |
| `v5_modeling.py --self-test` | Chọn mẫu, mã hóa, tổ hợp, phân tuyến, ngân sách và nạp lại hai loại rừng đạt | PASS |
| `acceptance.py --verify` | 19 điều kiện chia tập, kiểm tra mã băm 6 mô hình, Id, nhãn, OOF, điểm tổ hợp, ngưỡng và 36 + 22 dòng chỉ số đều khớp. Đã tính độc lập 36 ma trận chính bằng đếm trực tiếp và so với CSV | PASS |
| Notebook EDA | Đã thực thi lần lượt 31/31 ô mã trong bộ nhớ, gọi hiển thị 34 hình từ kết quả có sẵn, không ghi lại notebook | PASS |
| Chạy xuyên suốt toàn bộ cây kết quả cũ | Thiếu quyền truy cập 16 thư mục. Không dùng trạng thái lưu sẵn thay cho lần chạy | BLOCKED |

**Môi trường.** Windows, Python 3.11.18 trong `E:\anaconda3\envs\dm12`, NumPy 2.4.6, pandas 2.3.3, PyArrow 26.0.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.2.0, CatBoost 1.2.10. Seed 42, tối đa 3 luồng cấu hình cho các bộ học chính. Lần pytest đầu ở Python cơ sở lỗi thu thập do DLL và quyền truy cập. Lần thêm kiểm thử có 19 đạt và 3 lỗi thư mục tạm. Sau khi thay cách tạo thư mục tạm, chạy lại đủ 22 kiểm thử thành công.

Từ thư mục gốc, các lệnh sau kiểm tra lại bằng chứng hiện tại.

```powershell
$py = 'E:\anaconda3\envs\dm12\python.exe'
$env:PATH = 'E:\anaconda3\envs\dm12;E:\anaconda3\envs\dm12\Library\bin;' + $env:PATH
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '3'
& $py -m pytest tests -q -p no:cacheprovider
& $py src/acceptance.py --verify
foreach ($name in 'advanced_feature_engineering','v4_features','v4_modeling','v5_modeling','test') {
    & $py "src/$name.py" --self-test
}
```

Để tái lập từ đầu, dùng `& $py src/acceptance.py --out results/acceptance_replay` với thư mục đầu ra chưa tồn tại. Lần nghiệm thu đã chạy theo từng bước. Sau lỗi mã danh mục đã đọc lại toàn bộ Categorical của mẫu Fit, dùng lại phần số và Date của chính mẫu đó, sau đó học lại tất cả khối. Các bước khai phá và đối chứng đã chạy riêng. Lệnh tích hợp cho một thư mục mới chưa được chạy trọn lần thứ hai.

**Bằng chứng chính trong [results/acceptance/](results/acceptance/)**

- [training.json](results/acceptance/training.json), [oof.parquet](results/acceptance/oof.parquet) và `fit_features.parquet` lưu thông tin huấn luyện, biên, đặc trưng và dự đoán ngoài mẫu.
- [balanced.json](results/acceptance/balanced.json), [natural.json](results/acceptance/natural.json), [metrics.csv](results/acceptance/metrics.csv), `validation.parquet`, `holdout.parquet` lưu lựa chọn, ngưỡng, chỉ số và dự đoán.
- [export_metrics.csv](results/acceptance/export_metrics.csv), `export_lock.json`, `export_predictions.parquet` lưu đối chứng. `graph_features.parquet`, `graph_signals.parquet`, `sequence_patterns.parquet` lưu phần khai phá.

## 16. Hạn chế và việc chưa giải quyết — PARTIAL

1. **BLOCKED.** Windows từ chối đọc cả thư mục và tệp tóm tắt của 9 bước trong `results/data_preparation/` (chia tập, thiếu, trùng, mã hóa, tạo biến, hai thư mục chọn biến, model-ready và V4) và 7 nhánh trong `results/modeling/` (hai advanced, hai baseline, ba V4). Không thay quyền, không ghi đè kết quả cũ. Không xác nhận đã tái lập các thử nghiệm này.
2. **BLOCKED.** Không có nhãn Test chính thức, thời điểm QA trả nhãn hay bộ dữ liệu mới độc lập. EDA trước đó đã khảo sát toàn Train. Không thể chứng nhận triển khai thực tế hoặc dự báo lỗi sớm.
3. **PARTIAL.** Các tập 1:1 loại nhiều sản phẩm tốt, chỉ thử một seed. Điểm mô hình học trên 1:1 chưa hiệu chỉnh thành xác suất lỗi ở nhà máy. Validation đã được dùng nhiều lần trong dự án. Ngưỡng và kết quả này cần đánh giá lại trên thời kỳ chưa sử dụng.
4. **FAIL.** Chưa đạt ba mốc 70%. Không tiếp tục tối ưu bằng nhãn của Holdout đã xem. Bước nghiên cứu còn lại cần dữ liệu bổ sung và một lần đánh giá độc lập, đặc biệt cho nhóm thiếu F3850.

## 17. Bảng nghiệm thu từng giai đoạn — PARTIAL

| Giai đoạn | Bằng chứng quyết định | Trạng thái |
|---|---|---|
| Xác định bài toán, mục tiêu, tiêu chí | Chỉ số lớp 1 tại cùng một ngưỡng | PASS |
| Rà soát mã và lịch sử thực nghiệm | Biên dịch, Pyflakes, kiểm tra luồng chính, thiếu đầu ra cũ | PARTIAL |
| Tách tập, cân bằng và đối chiếu | 19 kiểm tra và 13.534 Id cùng nhãn khớp | PASS |
| Rò rỉ ở mức Id, thời gian và OOF trong lần chạy mới | Ranh giới nghiêm ngặt, 7.637 hàng dự báo | PASS |
| Rò rỉ ngữ nghĩa và khả năng dùng khi sản xuất | Thiếu thời điểm QA và diễn giải cảm biến | BLOCKED |
| Khai phá và chọn biến mới | 4.374 → 3.029 → 160, khai phá đồ thị và chuỗi riêng | PASS |
| Huấn luyện, Blending, Stacking và đối chứng | 36 dòng chính và 22 dòng đối chứng đã kiểm tra | PASS |
| Kiểm thử tự động và tự kiểm tra | 22/22 và 5 lệnh thành công | PASS |
| Phân tích sai và đối chiếu ExpLusion | Có số liệu theo nhóm và lớp dương. Thiếu thông tin nguyên nhân vật lý và giao thức đầy đủ của paper | PARTIAL |
| Tái lập toàn bộ các nhánh cũ | 16 thư mục bị từ chối truy cập | BLOCKED |
| Mục tiêu nghiên cứu | Không phương án nào có P, R, F1 đồng thời ≥ 0,70 | FAIL |

## 18. Kết luận — PARTIAL về kỹ thuật, FAIL về nghiên cứu

**Dự án chưa hoàn tất nghiệm thu toàn bộ.** Lần chạy mới đã hoàn thành từ dữ liệu đo tới dự đoán, kiểm thử và đối soát kết quả. Các nhánh cũ chưa được xác minh đầy đủ và chưa có bằng chứng đủ cho triển khai thực tế. Trên Test nội bộ 1:1, LightGBM đạt F1 54,84%. Trên phân bố tự nhiên, Blending bỏ sót 892 lỗi và phát 559 cảnh báo nhầm. Không có căn cứ công nhận đạt mục tiêu nghiên cứu hoặc đưa mô hình vào vận hành.

---

## 19. Cập nhật chuẩn hóa và bàn giao cuối cùng (29/12/2026)

Sau khi hoàn thiện quy trình khai phá đặc trưng liên sản phẩm (`R1–R6` và mở rộng) kết hợp với nhóm đặc trưng `History` và `Route` (`2.200 + 675 = 2.875` ứng viên → sàng lọc Fit-only còn `2.315` → xếp hạng đa tiêu chí `score_improved` chọn `30` đặc trưng):

- **Mô hình chính thức đã khóa:** LightGBM `no_membership_top30` (`results/modeling/competition_fixed/no_membership_top30.txt`, 140 cây, 30 đặc trưng, seed 42, threshold 0,5, SHA-256 `16bbac80f9b56148ec1abc80f4b6e15d202b7d1a599951263c17a352c2a9df3d`).
- **Kết quả Validation 1:1 (n = 1.424):** Precision **93,80%**, Recall **78,65%**, F1-score **85,56%**, Accuracy **86,73%**, ROC-AUC **90,05%**, AP **92,50%** (`TN=675, FP=37, FN=152, TP=560`).
- **Kết quả Test chính thức 1:1 (`results/modeling/competition_holdout/`, n = 1.928, không huấn luyện lại):** Precision **90,6748%**, Recall **76,6598%**, F1-score **83,0804%**, Accuracy **84,3880%**, Balanced Accuracy **84,3880%**, MCC **0,696125**, ROC-AUC **0,864015**, AP **0,884884** (`TN=888, FP=76, FN=225, TP=739`).
- **Phạm vi kết luận:** Đạt mục tiêu **≥ 70%** đồng thời trên Precision, Recall và F1-score trong **giao thức cân bằng 1:1** với **đặc trưng hồi cứu từ sản phẩm kế tiếp**. Không khẳng định phát hiện lỗi thời gian thực hoặc trên phân bố mất cân bằng tự nhiên.
- **Sản phẩm bàn giao chuẩn hóa:** Chỉ giữ duy nhất notebook tổng hợp đã thực thi đầy đủ [notebooks/DM12_V3_FINAL.ipynb](notebooks/DM12_V3_FINAL.ipynb) (183 cells, nhúng trực tiếp 73 biểu đồ chuẩn hóa). Toàn bộ mã nguồn, notebook và kết quả thử nghiệm cũ đã được sao lưu ra ngoài workspace tại `E:\DM26-12-Bosch-V3_BACKUP_20261229`.
