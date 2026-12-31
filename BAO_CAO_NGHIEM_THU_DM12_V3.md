# Báo cáo nghiệm thu DM12 V3 · Bosch Production Line Performance

> **Nhiệm vụ 04 · 31/12/2026.** Xem [§25](#task04) để đọc kết luận hiện hành. Các mục 1–24 dưới đây lưu trạng thái từng đợt nghiệm thu.

> **Cập nhật 31/12/2026.** [§§22–24](#stage-04) là kết luận trước Nhiệm vụ 04. Đối chứng nội bộ PASS về thực hiện, Past-only FAIL mục tiêu 70%, hồ sơ PARTIAL, kiểm định độc lập BLOCKED. [§20](#audit-01-02) và [§21](#stage-03) lưu kiểm toán trước. Các mốc và trạng thái bên dưới thuộc lịch sử đến hết §21.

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

<a id="audit-01-02"></a>

## 20. Kiểm toán Giai đoạn 1–2 theo PLAN.MD · 30/12/2026

### 20.1. Kết luận điều hành

**Dừng ở Giai đoạn 2. Chưa đủ điều kiện nghiệm thu để chuyển sang Giai đoạn 3.** Mục này đánh giá mô hình 30 biến ở §19. Các kết luận về 160 biến ở §1–18 thuộc thí nghiệm trước. Không có lần huấn luyện hay chọn ngưỡng mới trong đợt kiểm toán.

- **Có bằng chứng sử dụng dữ liệu tương lai nếu mục tiêu là dự đoán khi sản phẩm vừa hoàn tất.** 24 biến lấy hàng kế tiếp, một biến lấy toàn bộ chuỗi. Ngay cả khi phân tách Id đúng, đặc trưng Fit vẫn đọc được thuộc tính Holdout. Không tìm thấy bằng chứng đưa nhãn Holdout vào 30 công thức.
- **Theo đồng hồ Date**, 5 công thức đạt điều kiện tại cuối bản ghi (4 History, 1 Route), 25 không bảo đảm chỉ dùng quá khứ, 0 chưa truy vết được công thức. **Theo thời điểm thực tế tại nhà máy**, 0 đã xác nhận, 25 không đạt yêu cầu nhân quả và 5 chưa xác minh độ trễ. Cả 30 dùng được để mô tả hồi cứu nếu chấp nhận quan sát toàn lô và công khai phạm vi đó. Chưa tái tạo từng giá trị trên dữ liệu thật.
- **Rủi ro lớn nhất là `R3__start_next`**, chiếm 69,20% tổng gain của mô hình khóa. Nhóm liên sản phẩm chiếm 91,69%. Gain đo mức sử dụng trong cây, không đo phần F1 do leakage gây ra.
- **F1 83,08% nhất quán về số học** trên Test 1:1. Chưa xác minh độc lập dự đoán, AUC hay hiệu năng tự nhiên. Holdout đã xuất hiện trong phân tích cũ và cung cấp thuộc tính cho hàng Fit. Không dùng lại làm kiểm định độc lập. Chưa có bằng chứng rằng tác giả đã tối ưu tham số hoặc ngưỡng bằng nhãn Test.

### 20.2. Từ Bosch đến Final

Đường dẫn tương đối từ gốc repo. Các tên hàm bên dưới thuộc `src/`. Notebook duy nhất `notebooks/DM12_V3_FINAL.ipynb` có 183 ô, đánh số từ 1 kể cả Markdown. Ô 109–132 trình bày chuẩn bị dữ liệu, 133–154 mô tả đặc trưng và lựa chọn, 156–182 đọc mô hình và đánh giá. Đầu ra nhúng là bằng chứng lịch sử. Notebook không thay thế được các bước tạo dữ liệu còn thiếu.

1. `data/raw/{train,test}_{numeric,date,categorical}.csv` → các script `*_analysis.py`, `production_flow.py`, `station_production_flow.py`, `data_leakage_analysis.py` và `eda_final_conclusion.py` → `results/data_understanding/`. EDA có dùng nhãn toàn tập để mô tả. Chưa xác định mức ảnh hưởng thủ công đến thiết kế Final.
2. `data_splitting.py:272–291 make_splits` lấy phân vị 60%, 80% theo Date đầu của Train có ngày, phương pháp higher. Các hàng đồng thời đi cùng phía. Loại khỏi tập trước nếu Date cuối ≥ mốc tiếp theo. `results/data_preparation/data_splitting/{02_split_summary,03_boundaries,04_validation_checks}.csv` ghi 582 hàng thiếu ngày, purge 19.728 và 2.468 hàng. Còn 991,41 < 991,42 và 1.355,96 < 1.356,56 ở hai biên. Đúng theo bảng lưu, thiếu Date từng hàng để dựng lại.
3. `missing_value_handling.py`, `duplicate_constant_handling.py:full_fit_scan`, `categorical_encoding.py:fit_vocab`, `feature_engineering.py:date_transform`, `feature_selection.py`, `model_ready_dataset.py` tạo nhánh nền. `feature_selection/07_selected_configuration.json` và `08_validation_checks.csv` ghi chọn top 400 ordinal bằng AP Validation tự nhiên. Đây là đầu vào cho nhánh mở rộng. `acceptance.py`, `baseline_modeling.py`, `v5_modeling.py` và `results/acceptance/` chứa các đối chứng, không lấy chỉ số của chúng gán cho Final.
4. `model_ready_dataset.py:580 export_balanced_dataset` gọi `data_splitting.py:263 sample_good` sau chia tập. Dùng cùng luồng RNG seed 42 theo thứ tự Fit → Validation → Holdout, lấy toàn bộ lỗi và bốc số tốt bằng số lỗi, không hoàn lại, giữ thứ tự nguồn. `v4_features.py:fixed_manifest` kiểm tra Id, `fixed_history` tính trên luồng rộng rồi lấy các hàng đích.

| Tập | Tự nhiên | Lỗi | Sau RUS | Vai trò |
|---|---:|---:|---:|---|
| Fit | 690.157 | 5.091 | 10.182 | Học và xếp hạng |
| Validation | 234.178 | 712 | 1.424 | So sánh cấu hình |
| Holdout nội bộ | 236.634 | 964 | 1.928 | Test 1:1 của §19 |
| Test Bosch | 1.183.748 | Không nhãn | Không áp dụng | Tham gia xây ngữ cảnh |

5. `v4_modeling.py:763 fixed_inputs` ghép inventory, history_online, mining. `advanced_feature_engineering.py` bổ sung liên sản phẩm. Ô 143 ghi 2.200 + 675 = 2.875. `v4_history_1_1/competition_fixed/feature_quality_audit.csv` loại 11 toàn NaN, 121 hằng và 428 trùng **cột**. Không tìm được đoạn xuất `clean_candidates.parquet` và bảng lọc này trong src. Chưa xác nhận lọc chỉ trên Fit.
6. `feature_selection.py:rank_competition_fixed` lấy 10.182 hàng Fit trước khi factorize, học gain và chia W0–W3 ở 1/2, 2/3, 5/6. W0 phải kết thúc trước mốc đầu. Điểm là tổng hạng phân vị MI, gain, lift, AUC thời gian và AUC ngoài S32 với trọng số 20/30/20/10/20%. Lift thiếu thay 1, AUC thiếu thay 0,5. Phá hòa theo gain giảm rồi chỉ số cột tăng. `v4_modeling.py:fixed_competition_comparison` loại SeriesTrainLen và SeriesTestLen sau xếp hạng, lấy 30 biến đầu. 22 cấu hình được so sánh trên Validation theo min(P,R), tiếp đến F1 và AUC. Đây là chọn theo Validation, không phải cực đại F1.
7. `v4_modeling.py:798 fixed_lgb` đưa x[h], y[h] vào train_model, q chỉ để dự đoán, balance=False, tắt bagging, 140 vòng, seed 42. `fixed_metrics` mặc định 0,5. `evaluate_competition_holdout:883–1200` nạp mô hình, kiểm tra Validation, dự đoán với ≥ 0,5 rồi mới đọc Response Holdout để chấm. `results/modeling/competition_fixed/` lưu model, bộ biến, gain, so sánh. `competition_holdout/` lưu CSV, JSON và hình. Không thấy quét ngưỡng trên Test trong đường chạy Final.

### 20.3. Bằng chứng leakage

**Thời gian và giao thoa tập.** `competition_fixed_1_1:2671–2792` ghép train_order và test_order trước khi lấy vị trí đích. `competition_holdout_features:2511–2668` chỉ mở rộng danh sách đích lên 13.534 Id, dùng lại thứ tự toàn quần thể. Khớp lại Fit/Validation khi thêm đích không chứng minh độc lập vì hàng Holdout đã có trong train_order. `competition_neighbors` và `reference_sort_views` dùng chỉ số hạng +1, tương đương shift âm theo khóa. Không thấy rolling hai phía trong 30 biến. `competition_cache:2461` bfill first_col theo hàng sau trong từng tệp khi thiếu toàn bộ Date, cuối chuỗi điền −1. first_time vẫn thiếu. Cơ chế có thể đổi thứ tự R2, chưa định lượng tác động. Bfill ở dòng 3505 thuộc CSR ngoài Final.

**Kiểm chứng trên manifest.** Trong `01_split_manifest.csv`, sau khi giới hạn ba tập hoạt động và sắp Id, có 317.122 cặp kề nhau đi ngược thứ tự Fit → Validation → Holdout. Trên toàn bộ 2.367.495 Id, hàng kế s5 của 64.749 Id Fit thuộc Validation và 63.851 thuộc Holdout. Với mẫu tái dựng, lần lượt là 571 và 587 trong 10.182, thêm 5.064 có hàng sau thuộc Test Bosch. Đây là số quan hệ theo khóa, không phải số giá trị cảm biến hữu hạn hay số lỗi dự đoán. Purge thời gian không chặn được phép nối này. Không đồng nhất “kế tiếp theo Id” với “luôn muộn hơn theo giờ”.

**Nhãn.** `competition_cache:2417–2443` bóc Response trước khi băm dữ liệu số. `reference_sort_views` chỉ đọc Id và cảm biến. `sensor_history` không nhận y. History dùng cả sản phẩm đã hoàn tất trước đó trong tập đang chấm, phù hợp khi có dòng đo trực tuyến đầy đủ. Không dùng nhãn lỗi quá khứ. `categorical_encoding/00_summary.json` ghi TE tắt. Nếu bật, `categorical_encoding.py:359 fit_te` dùng lịch sử Fit có last + margin < đầu fold, không dùng chính hàng được mã hóa trong fold. `competition_remaining_fixed_1_1:3074–3183` tính R6 WoE từ Fit kết thúc trước khối đích, khối đầu thiếu lịch sử không tự mã hóa. Không có TE hoặc R6 trong top 30. Chưa biết lúc QA trả nhãn, do đó không suy từ Date cuối ra giờ có nhãn.

**Tiền xử lý và chọn biến.** `fit_vocab:249` lọc mã Fit, `fixed_competition_comparison:1320–1331` học mức danh mục từ h. Ngoại lệ đáng chú ý là `competition_cache:2402–2410` chọn cột đại diện R5 theo độ phủ 10.000 dòng đầu train_date, không lọc Fit. Đây là quyết định dựa trên phân bố đầu vào, chưa chứng minh có dùng nhãn. Các biến liên sản phẩm đã có thông tin ngoài Fit trước khi xếp hạng. Kiểm tra chỉ số hàng của bộ xếp hạng không loại trừ vấn đề đó.

**Lấy mẫu và Holdout.** RUS chọn các hàng cần xuất, không định nghĩa lại hàng xóm trong mã Final. `active_telemetry` dùng 924.335 hàng Fit + Validation, nhánh Test bổ sung các hàng có start > max(end cũ) từ Train gốc, không chỉ 1.928 hàng. Cần kiểm tra riêng phạm vi purged_validation trong phần bổ sung. Thiếu cache để xác nhận con số 237.348 ở ô 163. `results/acceptance/metrics.csv` đã có kết quả Holdout cân bằng và tự nhiên, §13 và ô 182 phân tích sai. Có bằng chứng đã quan sát Holdout nhiều lần qua các nhánh, chưa chứng minh phản hồi đó quyết định Final. Tỷ lệ lỗi tự nhiên 964/236.634 ≈ 0,407%, Test 1:1 là 50%. Không chuyển Precision 90,67% sang sản xuất.

### 20.4. Bảng kiểm chứng 30 đặc trưng

Thứ tự theo `feature_names` và `sets.json`. I là Inter-product, H là History, R là Route. i là hàng hiện tại, j là hàng ngay sau theo khóa ghi trong bảng. S, E, D lần lượt là Date nhỏ nhất, lớn nhất và E−S, T là cắt phần thập phân về 0 bằng np.trunc. Nguồn Dte là train_date + test_date và Id, Num là train_numeric + test_numeric ghép theo cùng thứ tự, Tel là telemetry train_numeric kèm end, Own là Date riêng sản phẩm. s0 là thứ tự tệp Train rồi Test, s1 = (S,Id), s2 = (S,E,Id), s5 = Id. Id phá hòa không chứng minh thứ tự vật lý.

Vị trí trong `src/advanced_feature_engineering.py` gồm A = 2487–2510 và 2671–2792, B = 3427–3456, C = 3457–3479, D5 = 3020–3065 và 2582–2611, H = 244–277 và 394–401 cùng `src/v4_modeling.py:1059–1099`. F = `src/feature_engineering.py:385–462 date_block`. B và C trả NaN nếu thiếu hàng sau. A dùng biên 9.999.999 cho R3, 0 cho R2, NaN cho R4. D5 dùng 0. R4 thực tế dùng Id, khác mô tả (StartDate,Id) ở ô 141.

H(w) là trung bình cảm biến hữu hạn trong [Eᵢ−w,Eᵢ), w theo đơn vị Date nhân 100 khi dùng tick. Cần ≥5 quan sát và chính hàng i có E cùng cảm biến hữu hạn, nếu thiếu trả NaN. Loại toàn bộ hàng cùng E. “Có thể” chỉ phụ thuộc cấu trúc, không khẳng định mọi hàng đọc tương lai. “Không” ở RUS nói về giá trị với cùng Id và nguồn cố định. “Có” ở hồi cứu giả định đủ dữ liệu toàn lô. Triển khai xét tại cuối sản phẩm, PARTIAL cần xác nhận giờ nhận dữ liệu. Mã K1–K6 trỏ tới kiểm thử ở §20.5.

| STT | Tên đặc trưng | Nhóm | Công thức thực tế | Nguồn | Mã | Khả dụng | Tương lai | Response | RUS | Hồi cứu | Triển khai | Rủi ro | Xử lý | Bằng chứng |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `R3__start_next` | I | Idᵢ−Idⱼ, s1 | Dte | A | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Rất cao | Bỏ hoặc đổi sang khoảng cách với lần hoàn tất trước | K1,K2,K4 |
| 2 | `R2__station_next` | I | Idᵢ−Idⱼ, (first_col, round(first_time,2), Id) | Dte | A | Chốt lô sau bfill | Có thể | Không | Không | Có | FAIL | Cao | Bỏ bfill, dùng trạm trước đã xác nhận | K1,K2,K4 |
| 3 | `R4__stop1_next` | I | Eⱼ−Eᵢ, s5 | Dte | A | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Dùng Eᵢ−E trước | K1,K2,K4 |
| 4 | `R1__SeriesLen` | I | Độ dài chuỗi Id liên tiếp cùng S hữu hạn chứa i, thiếu S đứng riêng | Dte | A | Đóng chuỗi | Có thể | Không | Không | Có | FAIL | Cao | Chỉ đếm tiền tố đã nhận | K1,K2,K4 |
| 5 | `R3sort2__s5_next_EndDiff` | I | T(Eᵢ−Eⱼ), s5 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Thay j bằng lần hoàn tất trước | K1,K2,K4 |
| 6 | `R3neighbor5__s5_next_L3_S33_F3857_diff` | I | F3857ᵢ−F3857ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 7 | `R4__start1_next` | I | Sⱼ−Sᵢ, s5 | Dte | A | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Dùng Sᵢ−S hàng đã hoàn tất trước | K1,K2,K4 |
| 8 | `R3neighbor5__s5_next_L3_S38_F3952` | I | F3952ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 9 | `R3neighbor1__s1_next_L3_S38_F3952` | I | F3952ⱼ, s1 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 10 | `R3neighbor5__s5_next_L3_S30_F3494_diff` | I | F3494ᵢ−F3494ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 11 | `R3sort2__s5_next_StartDiff` | I | T(Sᵢ−Sⱼ), s5 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Thay j bằng lần hoàn tất trước | K1,K2,K4 |
| 12 | `R3neighbor5__s5_next_L3_S30_F3754_diff` | I | F3754ᵢ−F3754ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 13 | `R3__end_next` | I | Idᵢ−Idⱼ, (E,Id) | Dte | A | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ hoặc dùng lần hoàn tất trước | K1,K2,K4 |
| 14 | `R3sort2__s5_next_Duration` | I | T(Dⱼ), s5 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Thay j bằng lần hoàn tất trước | K1,K2,K4 |
| 15 | `R3neighbor5__s5_next_L3_S30_F3744_diff` | I | F3744ᵢ−F3744ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 16 | `R3__total_next` | I | Idᵢ−Idⱼ, (D,Id) | Dte | A | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ | K1,K2,K4 |
| 17 | `hist__L3_S33_F3857__mean_w1` | H | H(1) của L3_S33_F3857 | Tel | H | Eᵢ và luồng đo đủ | Không | Không | Không | Có | PARTIAL | Vừa | Giữ nếu kiểm soát độ trễ | K3,K4 |
| 18 | `R5__min_Id_next` | I | Idᵢ−Idⱼ, (min 52 Date đại diện,Id) | Dte | D5 | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ, nếu thay thì chọn cột trên Fit | K1,K2,K4 |
| 19 | `R3sort2__s1_next_EndDiff` | I | T(Eᵢ−Eⱼ), s1 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Thay j bằng lần hoàn tất trước | K1,K2,K4 |
| 20 | `hist__L3_S33_F3865__mean_w1` | H | H(1) của L3_S33_F3865 | Tel | H | Eᵢ và luồng đo đủ | Không | Không | Không | Có | PARTIAL | Vừa | Giữ nếu kiểm soát độ trễ | K3,K4 |
| 21 | `hist__L3_S33_F3855__mean_w1` | H | H(1) của L3_S33_F3855 | Tel | H | Eᵢ và luồng đo đủ | Không | Không | Không | Có | PARTIAL | Vừa | Giữ nếu kiểm soát độ trễ | K3,K4 |
| 22 | `hist__L3_S33_F3865__mean_w5` | H | H(5) của L3_S33_F3865 | Tel | H | Eᵢ và luồng đo đủ | Không | Không | Không | Có | PARTIAL | Vừa | Giữ nếu kiểm soát độ trễ | K3,K4 |
| 23 | `R3neighbor5__s5_next_L3_S33_F3859_diff` | I | F3859ᵢ−F3859ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 24 | `R3sort2__s5_next_DurationDiff` | I | T(Dᵢ−Dⱼ), s5 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Thay j bằng lần hoàn tất trước | K1,K2,K4 |
| 25 | `fe__date__L3_S33__start_since_product_first` | R | min Date L3_S33ᵢ − Sᵢ, thiếu trạm → NaN | Own | F | Chốt Date i | Không | Không | Không | Có | PARTIAL | Vừa | Giữ khi đã chốt trạm | K3,K4 |
| 26 | `R3neighbor5__s5_next_L3_S33_F3865_diff` | I | F3865ᵢ−F3865ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 27 | `R3neighbor5__s5_next_L3_S33_F3855_diff` | I | F3855ᵢ−F3855ⱼ, s5 | Num + Dte | C | Có số đo j và chốt thứ tự | Có thể | Không | Không | Có | FAIL | Cao | Dùng lần đo trước đã nhận cùng cảm biến | K1,K2,K4 |
| 28 | `R3sort2__s2_next_IdDiff` | I | T(Idᵢ−Idⱼ), s2 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ | K1,K2,K4 |
| 29 | `R3sort2__s0_next_StartDiff` | I | T(Sᵢ−Sⱼ), s0 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ | K1,K2,K4 |
| 30 | `R3sort2__s5_next_Start` | I | T(Sⱼ), s5 | Dte | B | Chốt thứ tự lô | Có thể | Không | Không | Có | FAIL | Cao | Bỏ | K1,K2,K4 |

R2 dùng cột Date hữu hạn đầu theo thứ tự cột tệp, không nhất thiết là mốc sớm nhất. Với C, mã F trong công thức là cảm biến L3 tương ứng đúng trạm ghi trong tên cột. Bằng chứng K1–K4 gồm kiểm tra cấu trúc và phép thử đại diện, không phải 30 lần replay trên Bosch.

### 20.5. Kiểm thử và đối soát

Chạy `python tests/audit_stage_01_02.py` tại thư mục gốc, Python 3.11.9, NumPy 2.4.6, pandas 2.3.3. Script trích hàm từ AST của src để tránh nạp phụ thuộc huấn luyện. Dữ liệu tổng hợp chỉ kiểm tra cơ chế. Các số lượng và chỉ số thực nghiệm bên dưới lấy từ tệp thật. Lệnh hoàn thành với mã 0, có thông báo BLOCKED riêng cho phần thiếu tệp.

| Mã | Thao tác | Kết quả thực chạy | Giới hạn |
|---|---|---|---|
| K1 | `population` đối chiếu manifest, ids/*.csv và `results/data_understanding/20261226_211436/missing_per_product.csv`, chạy sample_good, đo s5 | 2.367.495 Id duy nhất, khớp 1.183.747 nhãn nguồn. 13.534 Id tái dựng không giao nhau, số lớp khớp `balance_summary.csv`. Quan hệ chéo tập như §20.3 | Chưa đối chiếu danh sách RUS với Parquet gốc. Không dùng hash số lượng missing làm đại diện vector |
| K2 | `probes` gọi bosch_series, competition_neighbors và reference_sort_views với I/O mô phỏng | Đổi start hàng 2 từ 2 lên 4 làm R3 của Id 1 đổi −1 → −2. Tách start đồng thời làm độ dài 2 → 1. Đổi F3857 hàng sau 3 → 9 làm hiệu 7 → 1. EndDiff −3,5 → −3. Đảo nhãn hàng sau không đổi các bảng sort/neighbor. Đổi tập đích [0,2] → [0] vẫn giữ −1 | Chỉ kiểm tra phép chiếu khi giữ nguyên nguồn. Không ước lượng độ tăng chỉ số |
| K3 | `probes` gọi sensor_history, date_block, fit_te | Với 5 giá trị 1…5 trước tick 100, cả hai mean bằng 3 dù đổi hàng cùng tick và tương lai. Bỏ giá trị đầu còn 4 thì NaN. Route cho [3, NaN]. Đảo hai nhãn fold đích không đổi ánh xạ fold đó | TE là thí nghiệm hàm tùy chọn. `woe_fixed_audit.csv` ghi 4 khối có khoảng cách 38, 2, 1, 11 tick và 0 nhãn Validation |
| K4 | `selection_probe` đặt 99 vào X và y Validation rồi chặn ngay trước rank_univariate. `artifacts` tính lại điểm từ CSV và cộng split_gain theo cây | Đầu vào xếp hạng chỉ có 10.182 × 2.315 giá trị Fit và đúng y. Sai lệch điểm tối đa 0, top 30 đúng thứ tự, 140 cây, gain khớp trong dung sai tương đối 10⁻⁵ | Chưa tính lại MI, gain sàng lọc và AUC từng cửa sổ từ dữ liệu thô |
| K5 | `artifacts` so `model_comparison.csv` (cohort all), `test_metrics.csv` và `00_summary.json` | Bảng dưới khớp ở dung sai tuyệt đối 10⁻¹² cho P, R, F1, MCC, Accuracy. 22 cấu hình cùng ngưỡng 0,5, Final đứng đầu min(P,R) | Không xác nhận được số lần đã chấm Holdout |
| K6 | `artifacts` kiểm tra SHA-256 và đầu vào để hash hàng, chạy Booster.predict | Khôi phục đúng digest khi đổi kiểu xuống dòng trong bộ nhớ. Hash hàng và replay **BLOCKED** | Thiếu ma trận, nhãn đích Parquet và dự đoán |

| Tập | TN / FP / FN / TP | Precision | Recall | F1 | MCC | Accuracy | AUC / AP chỉ đọc |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation 1:1 | 675 / 37 / 152 / 560 | 93,8023% | 78,6517% | 85,5615% | 0,744324 | 86,7275% | 0,900545 / 0,925001 |
| Test 1:1 | 888 / 76 / 225 / 739 | 90,6748% | 76,6598% | 83,0804% | 0,696125 | 84,3880% | 0,864015 / 0,884884 |

Ví dụ F1 Test = 2×739 / (2×739 + 76 + 225). Kiểm tra này xác nhận sự nhất quán nội bộ của báo cáo, chưa xác nhận từng dự đoán. Ô 164 chứa lệnh replay và kết quả lưu từ lần trước.

**Định danh tệp.** `Get-FileHash results/modeling/competition_fixed/no_membership_top30.txt` trả `67bcd0882dff56cdc2f0cae9e654c2bd125f3b3165d30752fbfb4a593cc5cb93`. Git HEAD dạng LF cho `6ecc17360097b24a525ce774a9cca033e7f787438a8d4a4be6f2bdb18cfa06d4`. Giữ thân LF và dùng CRLF ở hai ngắt dòng cuối quanh `pandas_categorical:null` cho đúng `16bbac80f9b56148ec1abc80f4b6e15d202b7d1a599951263c17a352c2a9df3d` ở ô 156 và JSON. Chênh lệch byte giải thích được hoàn toàn bằng xuống dòng. Không ghi lại model.

**Lỗi và điều kiện tái lập.** `python -c "import lightgbm"` báo ModuleNotFoundError. Trong lúc xây kiểm thử, thiếu biến FOCUS trong môi trường trích hàm và đọc nhầm cả hai cohort gây NameError và TypeError. Đã bổ sung FOCUS, lọc cohort all và chạy lại. Kiểm tra hash chỉ với LF ban đầu thất bại, đã kiểm tra thêm dạng hỗn hợp như trên. Không thấy `data/raw/` hay đường dẫn backup ở §19 trên máy. Không có cơ sở xác minh độ trễ QA, nguồn phát tín hiệu vật lý hoặc khẳng định không còn rò rỉ.

Để chạy lại phần hiện có, dùng lệnh trên với scikit-learn cho kiểm thử xếp hạng, không cần chạy notebook. Để mở phần K6, cần khôi phục đúng bản gốc của `results/data_preparation/v4_history_1_1/competition_fixed/clean_candidates.parquet`, `results/modeling/competition_holdout/{test_features30,test_predictions}.parquet` và `results/data_preparation/balanced_1_1/datasets/holdout.parquet`, cùng LightGBM và PyArrow. Script có nhánh băm 30 cột float32 theo thứ tự model, không gồm Id/Response, so giao từng cặp, rồi dự đoán Test và tính AUC/AP. Nếu có hash chung cần so trực tiếp vector với NaN cùng vị trí trước khi kết luận. Để xác nhận toàn bộ nguồn cần thêm sáu CSV Bosch, membership, cache thời gian, mã hợp nhất/lọc ứng viên và bản ghi thời gian nhận dữ liệu. Không chạy tác vụ tái tạo ghi đè vào results.

### 20.6. Thiết kế Past-only đề xuất, chưa triển khai

1. Chốt giờ quyết định sau khi nhận đủ bản ghi của i. Mỗi sự kiện cần có giờ xảy ra và giờ nhận. Chỉ dùng sản phẩm j có Eⱼ < Eᵢ và dữ liệu đã nhận trước quyết định. Xử lý đồng thời theo lô, dự đoán xong cả nhóm mới cập nhật trạng thái. Nếu không đáp ứng được, lùi mốc chấm hoặc loại biến.
2. Tạm loại toàn bộ 25 công thức liên sản phẩm hiện tại. Bảng §20.4 nêu cách thay từng vị trí nếu có ý nghĩa vận hành. Dùng lần hoàn tất trước trong cùng trạm hoặc luồng đã định trước, bỏ khóa thứ tự tệp và khoảng cách Id thiếu căn cứ. Không bfill qua sản phẩm. Đếm chuỗi đã quan sát thay cho tổng cuối lô. Không tăng quá 30 biến, không thay thuật toán.
3. Giữ có điều kiện Route và 4 History. Xác minh dấu thời gian, trạng thái thiếu, độ trễ từng cảm biến và tính đầy đủ của dòng đo. Duy trì cửa sổ trên luồng tự nhiên trước RUS. Không cần nhãn QA cho các mean này. Nếu dùng TE/WoE ở nhánh khác, phải có giờ nhãn khả dụng và mã hóa ngoài fold theo thời gian.
4. Tách theo thời gian trước, fit mọi tham số tiền xử lý và xếp hạng trong Fit của từng lần kiểm định cuốn chiếu. Chỉ RUS phần huấn luyện. Chọn cấu hình và ngưỡng trên Validation phù hợp tỷ lệ vận hành. Khóa phiên bản, mã, cột, ngưỡng và lịch sử cho phép trước khi mở một lô mới có nhãn thu thập sau giai đoạn phát triển, chưa từng tham gia bất kỳ bảng ngữ cảnh nào. Báo cáo tự nhiên chính, 1:1 phụ. Nếu chưa có lô mới, chỉ báo cáo kiểm định nội bộ và giữ trạng thái độc lập BLOCKED.

### 20.7. Bảng nghiệm thu và phạm vi thay đổi

Trạng thái trước phản ánh bằng chứng cho Final 30 biến khi bắt đầu đợt này.

| Nội dung | Trạng thái trước | Công việc thực hiện | Bằng chứng | Trạng thái sau |
|---|---|---|---|---|
| Mã và tên 30 biến | PARTIAL | Truy vết công thức, sửa cách hiểu R4 | §20.4, K4 | PASS |
| Tách Id và lấy mẫu | PARTIAL | Tái dựng từ nhãn và manifest | K1, thiếu membership gốc | PARTIAL |
| Độc lập theo thời gian khi triển khai | PENDING | Thử thay tương lai, đo hàng xóm chéo tập | K1–K2 | FAIL |
| Nhãn, TE, WoE và History | PARTIAL | Kiểm tra luồng, fold và tie | K2–K3, thiếu giờ nhận | PARTIAL |
| Lọc, xếp hạng và huấn luyện | PARTIAL | Kiểm tra phạm vi Fit, công thức điểm và gain | K4, thiếu bước tạo ma trận sạch | PARTIAL |
| Vector trùng và dự đoán từng hàng | PENDING | Kiểm kê đầu vào, chuẩn bị phép so | K6 | BLOCKED |
| Số học chỉ số tại ngưỡng | PARTIAL | Tính lại từ hai ma trận | K5 | PASS |
| AUC, AP và hiệu năng tự nhiên Final | PENDING | Đối chiếu bằng chứng hiện có | K5–K6 | BLOCKED |
| Holdout độc lập cho lần nghiệm thu mới | PENDING | Truy vết lần sử dụng trước và nối chéo | §20.3 | FAIL |
| Đề xuất Past-only | PENDING | Phân loại từng biến và thiết kế kiểm định | §20.4–20.6 | PASS |
| Chuyển Giai đoạn 3 | PENDING | Chờ phê duyệt | §20.1 | PENDING |

**Tệp thay đổi** gồm `BAO_CAO_NGHIEM_THU_DM12_V3.md` (chỉ dẫn đầu trang và §20) và `tests/audit_stage_01_02.py` (mới). `PLAN.MD` đã có ở trạng thái chưa theo dõi trước khi làm việc, được giữ nguyên. Không sửa src, notebook, results, không commit hoặc push.

<a id="stage-03"></a>

## 21. Nhiệm vụ 02 · Khôi phục, khai phá và xây dựng Past-only · 31/12/2026

**Đề nghị nghiệm thu có điều kiện cho thực nghiệm nội bộ.** Đã dựng lại đầu vào Final từ CSV Bosch và tái lập đầy đủ các chỉ số Test 1:1 của §19. F1 83,08% vẫn chỉ là mốc hồi cứu. Bộ **17 biến Past-only** đã được tính trên luồng tự nhiên, kiểm thử và khóa trước khi phân tích sai số Holdout. Chưa đánh giá hiệu năng của bộ mới. Chưa có bằng chứng về giờ tiếp nhận thật hoặc lô kiểm định độc lập. Dừng trước Giai đoạn 4.

### 21.1. Khôi phục và hoàn tất từng phần K6

Không có `data/raw/` trong repo, ổ E và `E:\DM26-12-Bosch-V3_BACKUP_20261229` không truy cập được. Tìm được đủ sáu CSV đã giải nén trong OneDrive cục bộ. Tất cả được mở chỉ đọc. Không sao chép 15,42 GB CSV vào repo. Python hoạt động là 3.11.9, khác Python 3.13.5 trong environment.yml. Đã dùng PyArrow 26.0.1 và cài riêng LightGBM 4.7.0 vào `data/audit_deps/`. Môi trường hệ thống không bị thay đổi.

| Nguồn | Hàng Train / Test | Cột đặc trưng | Byte Train / Test | Kiểm tra |
|---|---:|---:|---:|---|
| Numeric | 1.183.747 / 1.183.748 | 968 | 2.139.901.506 / 2.137.286.201 | Response chỉ ở Train, nhãn khớp missing_per_product.csv |
| Date | 1.183.747 / 1.183.748 | 1.156 | 2.893.367.134 / 2.893.227.216 | Đọc toàn bộ Date, dựng lại ranh giới và purge |
| Categorical | 1.183.747 / 1.183.748 | 2.140 | 2.678.343.036 / 2.678.272.381 | Đối chiếu ID và schema, đọc giá trị cho kiểm tra mặt nạ |

`src/stage3_source.py` kiểm tra kích thước, số dòng, số cột theo `05_source_manifest.csv`, thứ tự trường giữa Train và Test, toàn bộ Id theo `01_split_manifest.csv` và phân vùng Train theo `make_splits`. [Danh mục CSV](results/stage3/sources.csv) ghi SHA-256 tệp và tiêu đề. Đây là dấu kiểm mới vì manifest nguồn cũ chỉ có kích thước và thời gian sửa. [Danh mục Parquet](results/stage3/cache_manifest.csv) ghi số hàng, cột, schema tên trường, byte và SHA-256 của 10 tệp dựng lại, mỗi tệp đều có Id duy nhất. `train.parquet` và `test.parquet` chỉ giữ các cột cần dùng.

**K6.1–2 · Id và trùng vector.** Sau chia theo §20.2, dùng sample_good với seed 42. `data/stage3/membership.parquet` có 13.534 Id, lần lượt 10.182, 1.424 và 1.928. SHA-256 `d5d9c8ed9b621730b372abf0da7e4771fb8bbfd63c9adac09e7de660aeb53b5f` trùng bản ghi `v4_history_1_1/source.json`. [Cả ba cặp tập](results/stage3/duplicates.csv) có 0 hash chung sau chuẩn hóa số 0 và NaN trên 30 cột float32, loại Id và nhãn. Phép thử không loại trừ các vector gần giống hoặc việc dùng hàng xóm xuyên tập.

**K6.3–4 · Replay.** Lần mở trực tiếp tệp Git bằng LightGBM báo `Model format error` do kiểu xuống dòng. `src/stage3_replay.py:locked` khôi phục byte trong bộ nhớ theo §20.5, bắt buộc khớp SHA-256 đã khóa trước khi nạp 140 cây. `reconstruct` chỉ dùng Train + Test Bosch cho 25 biến hồi cứu, áp dụng đúng dấu, cách cắt phần thập phân, khóa và biên ở §20.4. History cũ dùng 924.335 hàng rồi bổ sung 237.348 hàng, gồm 236.634 Holdout và 714 purged_validation. Route lấy từ Date của từng sản phẩm. Số quan sát và phương sai Fit khớp cả 30 cột với bảng xếp hạng. Không có Parquet dự đoán gốc để so từng xác suất cũ.

| Tập 1:1, ngưỡng 0,5 | TN / FP / FN / TP | Precision | Recall | F1 | Accuracy / Balanced Accuracy | MCC | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 675 / 37 / 152 / 560 | 93,8023% | 78,6517% | 85,5615% | 86,7275% | 0,744324 | 0,900545 | 0,925001 |
| Test nội bộ | 888 / 76 / 225 / 739 | 90,6748% | 76,6598% | 83,0804% | 84,3880% | 0,696125 | 0,864015 | 0,884884 |

[Tính lại từ xác suất từng hàng](results/stage3/replay.csv), sai lệch tuyệt đối so với các trường tương ứng đã lưu ≤ 10⁻¹². Hai tập cân bằng nên Accuracy bằng Balanced Accuracy. Việc tái lập xác nhận số học và đường chấm điểm hồi cứu. Thuộc tính Holdout từng tham gia tạo biến Fit, vì vậy không khôi phục được tính độc lập của Holdout.

**K6.5–6 · Nguồn ứng viên và lọc.** `v4_features.py:review_inventory, fixed_history, fixed_mining` và `v4_modeling.py:fixed_inputs` ghép 1.771 biến nền, 318 History, 111 mining. `advanced_feature_engineering.py:competition_fixed_1_1, competition_extended_fixed_1_1, competition_remaining_fixed_1_1` sinh các họ R. Đối chiếu tên trong feature_quality_audit.csv với competition_ranking.csv cho 1.744/2.200 cột nội bộ và 571/675 cột R được giữ. Tất cả 428 tham chiếu trùng trỏ tới cột KEEP. Cả 2.315 số quan sát khớp fit_coverage × 10.182.

`src/stage3_filter.py` đọc lại 908 cột số và 272 mặt nạ từ CSV chỉ cho Id Fit và Validation. [Kiểm tra trực tiếp 1.180 cột](results/stage3/filter_probe.csv) xác nhận độ phủ, 6 cột toàn thiếu, 63 hằng, 113 trùng với cột được chỉ định và 998 cột KEEP có biến thiên trên Fit. Với KEEP, phép thử này không chứng minh duy nhất trong toàn bộ 2.875 cột. Sáu cột toàn thiếu có giá trị ở Validation, bốn mặt nạ hằng thay đổi, `L2_S28_F3263` trùng `L2_S28_F3241` trên Fit nhưng khác ở Validation. Như vậy, 11 quyết định loại này phù hợp với lọc Fit riêng và không phù hợp với lọc trên Fit + Validation. **PARTIAL** cho toàn bộ bộ lọc vì còn 1.695 cột chưa kiểm tra trực tiếp bằng phép thử này và thiếu mã hợp nhất gốc.

**Đầu vào còn cần để đóng phần lịch sử** nằm dưới `results/`, không cần gửi lại CSV Bosch.

- `data_preparation/v4_history_1_1/competition_fixed/{all_candidates,clean_candidates}.parquet` cùng script hoặc notebook gốc xuất hai tệp và `feature_quality_audit.csv`, có chỉ số hàng Fit, quy tắc NaN và thứ tự ưu tiên cột trùng. Tên script không xuất hiện trong repo.
- `modeling/competition_holdout/{test_features30,test_predictions}.parquet` để so từng hàng với bản cũ. Nếu cần kiểm toán nguồn trung gian, bổ sung `data_preparation/balanced_1_1/datasets/{fit,validation,holdout}.parquet`, `data_understanding/eda_final_conclusion/{v3_reassessment,reviewed_fields}.parquet` và các Parquet theo danh mục [00_summary.json](results/data_preparation/v4_history_1_1/00_summary.json), gồm active, inventory, inventory_values, history_online và mining.
- Để chạy lại các kiểm thử V4/V5 nguyên bản cần bộ artifact đúng checksum theo các `00_summary.json` ở `data_preparation/v4_history_1_1/` và `modeling/{v4_history_1_1,v5_history_1_1}/`, cùng `modeling/kaggle_reproduction/population.parquet` cho kiểm thử chia thời gian cũ. Các tệp mới trong `data/stage3/` được giữ riêng.

### 21.2. Khai phá 30 biến trên Fit và Validation

[Phân bố theo lớp và theo thời gian](results/stage3/final_profile.csv) có 60 dòng gồm Q25, trung vị, Q75 trên giá trị hữu hạn, tỷ lệ thiếu mỗi lớp, tỷ lệ hàng kế có E muộn hơn, đồng thời hoặc không xác định. [Tương quan Spearman](results/stage3/correlation.csv) gồm 435 cặp mỗi tập, tính trên cặp cùng quan sát với tối thiểu 30 hàng. Chỉ dùng mẫu 1:1 Fit và Validation ở phần này.

Để đo quan hệ phi tuyến, chia Fit theo E tại 300,63, 575,22 và 784,20. W0 có 2.546 hàng. Mỗi biến dùng các phân vị 10% đến 90% của W0, gộp mốc lặp, thêm nhóm thiếu. Điểm mỗi nhóm bằng (số lỗi + 20 × tỷ lệ lỗi W0) / (số hàng + 20), nhóm chưa gặp dùng tỷ lệ W0. Cố định điểm để đo AUC W1, W2, W3 và Validation. AUC Fit trong CSV là trung bình ba cửa sổ sau. Đây là chẩn đoán đơn biến, không dùng làm đầu vào Past-only hoặc thay đổi xếp hạng Final.

![Độ phân biệt, tỷ lệ thiếu và mức phụ thuộc hàng hoàn tất sau](results/stage3/profile.png)

- **Liên sản phẩm.** Trung vị AUC của 25 biến là 0,766 trên Fit và 0,774 trên Validation. Ở Validation, trung vị `R3__start_next` là −5.899 ở sản phẩm tốt và −1 ở sản phẩm lỗi. AUC theo W1–W3 giảm 0,869 → 0,844 → 0,816, sau đó đạt 0,852. Biến này tương quan 0,985 với `R2__station_next`. Đây có thể là dấu vết thứ tự ghi nhận và cấu trúc lô. Không có cơ sở xem khoảng cách Id là thời gian vật lý.
- **Phụ thuộc tương lai.** Với R3 start, 31,46% hàng kế trên Validation kết thúc muộn hơn và 52,88% đồng thời. Với R3 end hai tỷ lệ là 3,23% và 96,77%. Nhóm s5 có 36,17% muộn hơn và 24,79% đồng thời. Riêng SeriesLen, 22,40% chuỗi của hàng đích có ít nhất một E muộn hơn. Các tỷ lệ đo mối nối, không đo lúc một giá trị cụ thể đến máy chủ. Kể cả khi E hàng kế nhỏ hơn, chưa chắc có thể xác nhận đó là hàng kế trong thứ tự toàn lô. Hai biến lấy F3952 thiếu 85,74% và tương quan 1 trên 202 cặp quan sát, nên không coi tương quan này là bằng chứng tương đương trên mọi hàng.
- **History.** Bốn biến mô tả mức cảm biến S33 gần đây. Trung vị AUC 0,549 trên Fit và 0,578 trên Validation. F3857 w1 thiếu 3,79% ở lớp tốt và 21,49% ở lớp lỗi trên Validation. F3855 w1 và F3857 w1 có ρ = 0,999914 trên 1.244 cặp. F3865 w1 và w5 có ρ = 0,864. Độ phủ cũng mang tín hiệu, chưa tách được ảnh hưởng của tuyến khỏi tác động vật lý của cảm biến.
- **Route.** Thời gian từ Date đầu đến S33 có trung vị tốt/lỗi 3,64/4,965 trên Fit và 6,21/8,83 trên Validation. Tỷ lệ thiếu Validation tương ứng 3,51%/20,93%. AUC W1–W3 là 0,492/0,594/0,550, Validation 0,576. Tương quan với F3865 w5 là −0,408. Đây là thời gian giữa các mốc ghi nhận, chưa có bằng chứng là thời gian chờ máy.

### 21.3. Đặc tả Past-only đã khóa

[Danh sách và checksum mã nguồn](results/stage3/past_lock.json) được ghi trước phân tích lỗi. Chỉ đọc Id để định danh, S, E, Date đầu tại S33 và tám cảm biến từ Train. Không đọc cột first_col đã bfill, khóa R5, Response hoặc Test Bosch trong `past_only.transform`. Nguồn dùng chung có cột phục vụ replay cũ, `INPUT` giới hạn rõ các cột đi vào phép biến đổi. Không học từ điển, scaler, ngưỡng hay phép điền khuyết. Giữ NaN. Không có đặc trưng số thứ tự Id.

Gọi t = round(100E), s = round(100S), d = t − s. Với cửa sổ w, tập tham chiếu gồm mọi j có tᵢ − 100w ≤ tⱼ < tᵢ và giá trị hữu hạn. M(c,w) là trung bình c trên tập này, cần ít nhất 5 giá trị và cᵢ hiện hữu. Cảm biến dùng round(10⁶c) khi cộng dồn rồi trả lại đơn vị gốc. Với d, đơn vị nội bộ là tick. `src/past_only.py:prior_mean` dùng hai biên trái searchsorted. `transform` tính hạng nhỏ nhất trong nhóm cùng s và tìm E trạm trước theo biên trái. Không phép nào đọc giá trị của hàng khác cùng t. Giả định nhà máy đã tiếp nhận trọn bản ghi lúc E, chưa xác minh ngoài đồng hồ Date.

| STT Final ở §20.4 | Quyết định và cột Past-only | Công thức, nguồn và lý do |
|---|---|---|
| 3 | Thay bằng `past__S33_completion_gap` | Nếu i qua S33, lấy (tᵢ − max tⱼ)/100 với j qua S33 và tⱼ < tᵢ. Thiếu mốc trả NaN. Đo nhịp hoàn tất của các sản phẩm có S33 |
| 4 | Thay bằng `past__completed_same_start` | Đếm j cùng s đã kết thúc trước tᵢ từ train_date. Phản ánh phần nhóm đã quan sát, không suy ra độ dài cuối lô |
| 6 | `past__L3_S33_F3857__delta_w1` | F3857ᵢ − M(F3857,1), mức lệch tại S33 |
| 8 | `past__L3_S38_F3952__delta_w1` | F3952ᵢ − M(F3952,1), mức lệch tại S38 |
| 10 | `past__L3_S30_F3494__delta_w1` | F3494ᵢ − M(F3494,1), mức lệch tại S30 |
| 12 | `past__L3_S30_F3754__delta_w1` | F3754ᵢ − M(F3754,1), mức lệch tại S30 |
| 14 | `past__duration_mean_w1` | M(d,1)/100 từ train_date, thời lượng tham chiếu gần đây |
| 15 | `past__L3_S30_F3744__delta_w1` | F3744ᵢ − M(F3744,1), mức lệch tại S30 |
| 23 | `past__L3_S33_F3859__delta_w1` | F3859ᵢ − M(F3859,1), mức lệch tại S33 |
| 24 | `past__duration_delta_w1` | (dᵢ − M(d,1))/100, độ lệch của thời lượng hiện tại so với lịch sử |
| 26 | `past__L3_S33_F3865__delta_w1` | F3865ᵢ − M(F3865,1), mức lệch tại S33 |
| 27 | `past__L3_S33_F3855__delta_w1` | F3855ᵢ − M(F3855,1), mức lệch tại S33 |
| 17, 20, 21, 22 | Giữ công thức và tên 4 History | M(F3857,1), M(F3865,1), M(F3855,1), M(F3865,5) theo đúng thứ tự. Đo mức nền ngắn và dài của cảm biến |
| 25 | Giữ `fe__date__L3_S33__start_since_product_first` | min Date S33ᵢ − Sᵢ chỉ từ sản phẩm i. Thiếu trạm trả NaN |
| 1, 2, 13, 16, 18, 28 | Loại 6 biến | Khoảng cách Id theo khóa toàn lô không có đơn vị thời gian đáng tin cậy |
| 5, 7, 11, 19, 29, 30 | Loại 6 biến | Mốc/hiệu thời gian hàng kế theo Id, tệp hoặc thời điểm bắt đầu chưa được bảo đảm sẵn có |
| 9 | Loại 1 biến | Không tạo thêm một phiên bản F3952 theo thứ tự bắt đầu toàn lô |

Tám delta và bốn History dùng train_numeric cùng E từ train_date. Tất cả delta cần giá trị hiện tại và đủ lịch sử. Các số 3, 4, 14, 24 là thay đổi ý nghĩa thống kê, không phải phép đảo chiều hàng xóm. [Độ phủ tự nhiên](results/stage3/past_quality.csv) cho thấy delta F3952 thiếu 97,60% Fit và 98,73% Validation. Giữ trong thiết kế khóa để kiểm định nhóm theo kế hoạch, chưa có căn cứ về giá trị dự đoán của biến này.

`src/past_only.py:main` tính trên **1.183.165** sản phẩm Train có Date kể cả hàng purge khi chúng đã kết thúc, rồi mới lấy các đích Fit, Validation, Holdout. Hàng purge chỉ cung cấp ngữ cảnh không nhãn. 582 hàng thiếu Date không tham gia. RUS chỉ chọn hàng sau biến đổi. [Đối chiếu 5 công thức giữ lại](results/stage3/retained.csv) cho thấy Route trùng tuyệt đối trên Fit và Validation. Trên Fit, History chỉ lệch một giá trị khoảng 4×10⁻¹⁶. Trên Validation, ba cửa sổ w1 có 165 hàng mỗi biến khác quá 10⁻⁷ và w5 có 250 hàng. Phạm vi lịch sử tự nhiên đã bao gồm sản phẩm purge hoàn tất trước đó, khác nguồn lịch sử giới hạn của Final. Phép đối chứng `test_legacy_stream_explains_history_difference` giới hạn lại ngữ cảnh còn Fit + Validation. Cả năm cột trên 11.606 hàng khi đó khớp trong dung sai tuyệt đối 10⁻⁷ kể cả vị trí NaN.

### 21.4. Kiểm thử Past-only

`python -m pytest tests/test_past_only.py -q --tb=short` cho **21 passed trong 9,42 giây**. Chín ca dưới đây chạy hai lần, trên dữ liệu tổng hợp và trên 23.960 hàng Bosch lấy trọn các khoảng E ≤ 10, [1040,1050], [1400,1410]. Có 9.071 Fit, 6.858 Validation, 7.983 Holdout và 48 hàng purge. Các đoạn có khoảng trống chỉ dùng để kiểm chứng cơ chế, không dùng để ước lượng hiệu năng.

| Yêu cầu | Phép thử thực tế | Tổng hợp / Bosch |
|---|---|---|
| 1. Thay đổi tương lai | Thay Id, ngày, toàn bộ cảm biến và đảo nhãn nửa sau, so 17 cột phần trước | PASS / PASS |
| 2. Nối thêm tương lai | So đầu ra tiền tố với cùng Id sau khi nối | PASS / PASS |
| 3. Nhãn đánh giá | Đảo toàn bộ Response Validation và Holdout | PASS / PASS |
| 4. Phạm vi Fit | Đặt dữ liệu sau Fit thành thiếu, so cả với tiền tố. Không có tham số preprocessing học từ dữ liệu | PASS / PASS |
| 5. Seed RUS | Hai mẫu 42 và 73 khác thành viên, đặc trưng Id chung giống hệt | PASS / PASS |
| 6. Sản phẩm chưa hoàn tất | Loại sản phẩm đã bắt đầu nhưng chưa kết thúc ở mốc truy vấn | PASS / PASS |
| 7. Đồng thời | Thay thông tin các hàng khác cùng E và đảo trật tự đầu vào | PASS / PASS |
| 8. Batch và replay | So chính xác với thuật toán độc lập dùng hàng đợi, tính cả nhóm rồi mới cập nhật | PASS / PASS |
| 9. Thiếu và khởi đầu | Kiểm tra nhóm đầu, không đủ lịch sử, thiếu cảm biến hay trạm | PASS / PASS |

Ba kiểm tra bổ sung gồm biên trái và ngưỡng năm quan sát trên mẫu tổng hợp, kiểm tra toàn bộ Bosch và đối chứng luồng cũ ở §21.3. Trên 1.183.165 hàng, đối chiếu đủ Id và bốn History với rolling độc lập đóng trái, xác nhận 13.534 hàng xuất sau RUS đúng bằng phép chiếu, tính lại 17 cột tiền tố 690.157 hàng không cần phần sau. Các kiểm tra này chỉ xác nhận logic theo Date. Chưa phát lại đủ 1.183.165 hàng bằng thuật toán hàng đợi.

**Sự cố khi chạy bộ kiểm thử chung.** Lần chạy `python -m pytest -q` trước hai kiểm tra bổ sung có 43 ca qua, 1 bỏ qua vì thiếu population.parquet và 8 lỗi thiết lập tại `tests/test_acceptance.py:fixed_run` vì thiếu `active.parquet`. Lệnh chung cũng đã vô tình chạy `test_real_weighted_and_balanced_arrow_training`. Test này gọi LightGBM ba lần, mỗi lần ba vòng trên dữ liệu tổng hợp 200 dòng đầu vào, có lấy mẫu ở lần thứ ba, trong TemporaryDirectory tự dọn. Việc này trái yêu cầu không huấn luyện LightGBM mới. Không huấn luyện trên Bosch, không tạo mô hình đối chứng, không đưa kết quả test tổng hợp vào số liệu nghiên cứu. Các lần kiểm tra sau chỉ chạy tệp Past-only. SHA-256 bản Final trên đĩa sau kiểm tra vẫn là `67bcd0882dff56cdc2f0cae9e654c2bd125f3b3165d30752fbfb4a593cc5cb93`.

### 21.5. Phân tích lỗi hồi cứu sau khóa thiết kế

Chỉ xét `no_membership_top30` tại 0,5. Dùng `src/stage3_analysis.py:errors` với `pred_contrib=True` của LightGBM trên ma trận thật đã tái tạo. Tổng TreeSHAP và giá trị nền khớp log-odds từ xác suất cho cả 1.928 hàng với sai số tuyệt đối ≤ 10⁻¹⁰. Bảng [errors.csv](results/stage3/errors.csv) ghi trung bình có dấu và trung bình trị tuyệt đối của tổng đóng góp từng nhóm. Không dùng kết quả này để sửa thiết kế, tham số hoặc threshold.

![Đóng góp TreeSHAP của ba nhóm biến theo kết quả dự đoán](results/stage3/errors.png)

| Nhóm | Số hàng | Trung vị xác suất | Liên sản phẩm | History | Route | Riêng R3 start, nằm trong liên sản phẩm |
|---|---:|---:|---:|---:|---:|---:|
| FN | 225 | 0,205 | −1,607 | −0,050 | −0,032 | −1,181 |
| TP | 739 | 0,901 | +1,781 | +0,113 | +0,012 | +1,615 |
| FP | 76 | 0,840 | +1,134 | +0,120 | +0,002 | +1,150 |
| TN | 888 | 0,188 | −1,734 | −0,012 | −0,033 | −1,218 |

Mức nền là +0,370 log-odds. Các ca FN có đóng góp liên sản phẩm trung bình gần TN. Trong 222 sản phẩm lỗi có SeriesLen = 1, bỏ sót 198 (89,19%). Trong 742 sản phẩm lỗi còn lại, bỏ sót 27 (3,64%). 63/76 FP thuộc chuỗi dài hơn một. Ở 13 FP chuỗi đơn, đóng góp trung bình liên sản phẩm là −0,705, History +0,649 và Route +0,197. Trung bình toàn bộ FP che khuất nhóm nhỏ này.

| F3850 hiện tại | TN | FP | FN | TP | Tỷ lệ bỏ sót trong lớp lỗi | Tỷ lệ báo nhầm trong lớp tốt |
|---|---:|---:|---:|---:|---:|---:|
| Thiếu | 879 | 68 | 218 | 624 | 218/842 = 25,89% | 68/947 = 7,18% |
| Có | 9 | 8 | 7 | 115 | 7/122 = 5,74% | 8/17 = 47,06% |

Thiếu F3850 tập trung 218/225 FN. Nhóm có F3850 chỉ gồm 17 sản phẩm tốt nên tỷ lệ báo nhầm rất bất định. F3850 là tiêu chí phân nhóm bên ngoài 30 biến. Không suy ra nguyên nhân vật lý từ SHAP hoặc tình trạng thiếu. Các số trên không thuộc nhánh 160 biến hay Blending.

### 21.6. Giao thức Giai đoạn 4 đề xuất, chưa thực hiện

| Hạng mục | Quy tắc định trước | Khả thi |
|---|---|---|
| So sánh | Giữ Final 30 hồi cứu, seed 42, 140 cây, 0,5 làm mốc cố định. Với Past-only giữ thuật toán, tham số và số vòng của Final. Báo cáo cả 0,5 và ngưỡng Validation. Ghép cặp theo cùng Id, nêu rõ Final có lợi thế nhìn toàn lô | Có dữ liệu nội bộ. Không so như hai mô hình đều triển khai được |
| RUS | Năm seed 42, 73, 101, 137, 211 cho Fit. Giữ cố định Validation tự nhiên và hai Test. Không lấy seed tốt nhất. Báo cáo từng seed, trung bình, độ lệch chuẩn, độ nhạy với mẫu âm Test bằng phân tích riêng | Làm được với Past-only. Không gọi replay một mô hình Final là năm lần huấn luyện |
| Ablation | Past-only đầy đủ 17, bỏ 12 biến liên sản phẩm thay thế, bỏ 4 History, bỏ Route, chỉ 12 biến mới. Nếu chạy Final theo nhóm thì dùng 25/4/1, cần huấn luyện riêng sau duyệt. Giữ Id, seed và quy tắc ngưỡng chung. Bỏ nhóm phải loại cột trước huấn luyện | Có ma trận 1:1. Không dùng SHAP thay cho ablation |
| Ngưỡng | Chọn trên Validation tự nhiên theo MCC lớn nhất, hòa chọn Recall cao rồi ngưỡng cao. Đóng băng trước chấm cả hai Test. Công bố P, R, F1, MCC, AUC, AP, Accuracy, Balanced Accuracy và bốn ô nhầm lẫn. Không tối ưu theo Test | Past-only đã có đầu vào. Final lịch sử giữ 0,5 |
| Test | Chấm cùng mẫu 1.928 và toàn bộ 236.634 Holdout. Phân biệt hiệu năng mẫu cân bằng với tỷ lệ lỗi 0,407% tự nhiên. Mọi cấu hình được định trước và báo cáo cùng đợt, không lặp lựa chọn bằng Holdout | Past-only đã có đủ. Muốn chấm Final tự nhiên cần mở rộng phép chiếu 30 biến cho toàn Holdout từ CSV. Chưa chạy |
| Ngân sách | Trên phân bố tự nhiên, xếp điểm giảm trong lô đánh giá, hòa dùng thứ tự bốc cố định độc lập nhãn. Lấy floor(n × b) với b bằng 0,5%, 1%, 2%, tương ứng 1.183, 2.366, 4.732 lượt trên Holdout. Báo cáo lỗi bắt được, Precision@k, Recall@k, lift. Tách đánh giá xếp hạng cả lô khỏi ngưỡng trực tuyến | Có thể tính sau dự đoán |
| Bất định | Bootstrap ghép cặp 2.000 lần theo khối thời gian E liên tiếp, cùng khối cho hai phương án và không tách tie. Chọn độ dài khối dựa trên phụ thuộc ở Fit trước khi mở kết quả. Báo khoảng phân vị 95% cho chỉ số và chênh lệch, ghi số lần thiếu lớp. Tách dao động seed khỏi biến thiên theo lô | Làm được nếu có đủ khối chứa lỗi |
| Chi phí | Cố định CPU, 3 luồng, phiên bản và kích thước batch. Tách thời gian tạo biến, fit, predict bằng perf_counter, ghi RAM đỉnh RSS tiến trình và con bằng psutil, tách lần khởi động, báo median và p95 độ trễ | Thực hiện khi được duyệt |
| Độc lập và vận hành | Khóa mã, cửa sổ, tham số, seed, tiêu chí và ngưỡng trước khi nhận lô mới. Cấm dùng lô mới trong xây ngữ cảnh Fit. Chấm một lần, lưu nhật ký thời điểm tiếp nhận từng phép đo, kết thúc và giờ có nhãn QA. Không chia lại Holdout cũ để gọi là độc lập | BLOCKED đến khi có lô mới và nhật ký |

### 21.7. Tệp thay đổi và tái lập

Cập nhật báo cáo này, thêm `src/stage3_source.py`, `src/stage3_filter.py`, `src/stage3_replay.py`, `src/stage3_analysis.py`, `src/past_only.py` và `tests/test_past_only.py`. Thư mục `results/stage3/` chứa sources.csv, cache_manifest.csv, duplicates.csv, filter_probe.csv, replay.csv, final_profile.csv, correlation.csv, profile.png, past_lock.json, past_quality.csv, retained.csv, errors.csv và errors.png. Các Parquet cục bộ ở `data/stage3/` và thư viện ở `data/audit_deps/` được Git bỏ qua. `PLAN.MD` và `tests/audit_stage_01_02.py` có sẵn trước nhiệm vụ. Không sửa notebook hoặc kết quả cũ, không commit/push.

Chạy từ gốc repo trong PowerShell bằng Python 3.11.9 với NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.1, Matplotlib 3.11.2, PyArrow 26.0.1 và pytest 9.2.0. `stage3_source.py` nhận cả CSV phẳng và cấu trúc tên.csv/tên.csv như máy này. Lệnh chỉ ghi vào thư mục Giai đoạn 3. Checksum byte membership phụ thuộc phiên bản trình ghi Parquet. Nếu khác cần kiểm tra phiên bản và Id trước khi replay. Không chạy Python với tùy chọn -O vì một số đối chiếu dùng assert.

```powershell
$raw = "./data/raw"
if (-not (Test-Path data/audit_deps/lightgbm)) {
    python -m pip install --no-deps --target data/audit_deps lightgbm==4.7.0
}
$env:PYTHONPATH = "data/audit_deps;src"
python -u src/stage3_source.py "$raw"
python src/stage3_filter.py "$raw"
python src/past_only.py
python src/stage3_replay.py
python -m pytest tests/test_past_only.py -q --tb=short
python src/stage3_analysis.py
```

`past_lock.json` đi kèm báo cáo, ghi 17 tên cột theo thứ tự, cỡ cửa sổ và SHA-256 hai tệp nguồn sau chuyển LF và bỏ BOM. Phân tích lỗi kiểm tra khóa trước khi đọc dự đoán. Không chạy toàn bộ pytest khi yêu cầu cấm huấn luyện còn hiệu lực.

### 21.8. Bảng nghiệm thu và trả lời bàn giao

| Nội dung | Trạng thái trước | Công việc thực hiện | Bằng chứng | Trạng thái sau |
|---|---|---|---|---|
| CSV và môi trường | BLOCKED | Kiểm tra sáu nguồn, nạp mô hình khóa | sources.csv, §21.1 | PASS |
| K6 Id và vector | BLOCKED | Khớp membership, so ba cặp tập | duplicates.csv | PASS |
| K6 điểm và chỉ số | BLOCKED | Tái tạo ma trận, tính lại từ Booster | replay.csv | PASS |
| So từng hàng với dự đoán gốc | BLOCKED | Tạo bản replay, thiếu bản đối chiếu cũ | cache_manifest.csv | BLOCKED |
| Nguồn 2.315 và lọc Fit | PARTIAL | Đối chiếu danh sách, kiểm tra trực tiếp 1.180 cột | filter_probe.csv | PARTIAL |
| Khai phá 30 biến | PENDING | Phân bố, thời gian, tương quan, thông tin tương lai | §21.2 | PASS |
| Past-only theo Date | PENDING | Tạo 17 biến, khóa và kiểm thử | §21.3–4 | PASS |
| Phân tích FN/FP | BLOCKED | TreeSHAP và phân nhóm trên dự đoán tái tạo | §21.5 | PASS |
| Tuân thủ cấm huấn luyện mới | PENDING | Test cũ đã gọi LightGBM trên mẫu tổng hợp | §21.4 | FAIL |
| Kiểm thử V4/V5 cũ | BLOCKED | Xác định lỗi fixture và cache thiếu | §21.1, §21.4 | BLOCKED |
| Giao thức Giai đoạn 4 | PENDING | Đặc tả phương án và điều kiện | §21.6 | PASS |
| Độc lập và thời điểm nhận thật | BLOCKED | Chưa có lô mới hoặc nhật ký tiếp nhận | §21.6 | BLOCKED |
| Huấn luyện đối chứng | PENDING | Chờ nghiệm thu | Chưa có kết quả Past-only | PENDING |

1. **Đã khôi phục gì?** Đọc đủ sáu CSV, tái dựng split, membership đúng checksum, 30 cột trên 13.534 Id, xác suất Validation và Test 1:1 cùng đóng góp SHAP Test. Không khôi phục được toàn bộ cache nguyên bản.
2. **Past-only có bao nhiêu biến?** 17 biến trên 1.183.165 hàng có Date.
3. **Giữ, thay, loại bao nhiêu?** Giữ có điều kiện 5 công thức, thay 12 và loại 13. Không còn công thức lấy hàng kế tiếp.
4. **Đã kiểm tra Bosch thật?** Có. Đã kiểm tra trên đoạn thời gian thực và đối chiếu toàn luồng theo §21.4. Giả định nhận dữ liệu tại E.
5. **Thiếu bằng chứng gì?** Mã và ma trận lọc đầy đủ, xác suất lịch sử từng Id, các cache cũ, độ trễ thực, hiệu năng Past-only và lô độc lập.
6. **Có thể huấn luyện đối chứng chưa?** Đầu vào và kiểm tra thời gian đủ cho đối chứng nội bộ theo Date sau khi được phê duyệt. Chưa đủ căn cứ triển khai hoặc tuyên bố kiểm định độc lập. Dừng để nghiệm thu nhiệm vụ 02.


<a id="stage-04"></a>
## 22. Giai đoạn 4 · Đối chứng nội bộ đã phê duyệt ngày 31/12/2026

**Kết luận.** Final vượt đồng thời 70% Precision, Recall, F1 chỉ trên mẫu 1:1 hồi cứu. Past-only không đạt mục tiêu. Trên Holdout tự nhiên, ngưỡng MCC Validation giúp Past-only giảm cảnh báo giả so với 0,5 nhưng bỏ sót gần 9 trong 10 lỗi. Với năng lực kiểm tra 1%, Final tìm được nhiều lỗi hơn, đồng thời có lợi thế thông tin tương lai. Chưa đủ căn cứ triển khai cả hai.

### 22.1. Trình tự và phạm vi

Dùng lại §21, không sửa Final, không chọn lại 17 biến. Fit 690.157 Id, giữ 5.091 lỗi và lấy ngẫu nhiên 5.091 sản phẩm đạt mỗi seed. Validation tự nhiên 234.178 Id với 712 lỗi. Giữ mô hình LightGBM 140 cây, seed thuật toán 42, 3 luồng. Không tìm siêu tham số. Mỗi seed có 5 lần fit riêng gồm đầy đủ và 4 cấu hình loại cột trước fit. Cấu hình chính quy định trước là full. So sánh thêm ngưỡng cố định 0,5 với ngưỡng tối đa MCC Validation, hòa ưu tiên Recall rồi ngưỡng cao hơn. Final chỉ replay tại 0,5.

[Khóa](results/stage4/lock.json) lúc 17:54:49 UTC ngày 30/12/2026, trước [bắt đầu Test](results/stage4/test_start.json) 17:55:35 UTC và [kết thúc](results/stage4/test_end.json) 17:56:12 UTC. SHA-256 khóa `2f26de8717937198e0dd4188a4dfd12a8c37eb3bd9aa28bcbe032f685ac10e82`. Lưu mô hình và băm từng tệp. Replay 30 biến cho toàn Holdout đã đối chiếu lại phần giao 1.928 Id với ma trận và xác suất §21. Các nhánh cùng Id và nhãn. Holdout đã được xem trong quá khứ. Thứ tự khóa chỉ chứng minh trình tự của lượt này theo nhật ký cục bộ.

### 22.2. Kết quả

P, R và F1 tính theo %. Các cột sau ở thang tỷ lệ. Past-only là trung bình chỉ số 5 seed, không gộp xác suất. Mẫu 1:1 gồm 964 lỗi và 964 sản phẩm đạt. Mẫu tự nhiên có cùng 964 lỗi trong 236.634 sản phẩm (0,4074%).

| Test | Mô hình và ngưỡng | P | R | F1 | MCC | ROC-AUC | AP | Acc | BAcc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | Final 0,5 |90,67|76,66|83,08|0,6961|0,8640|0,8849|0,8439|0,8439|
| 1:1 | Past 0,5 |58,46|35,17|43,86|0,1114|0,5797|0,6125|0,5511|0,5511|
| 1:1 | Past Val |93,28|10,68|19,17|0,2133|0,5797|0,6125|0,5496|0,5496|
| Tự nhiên | Final 0,5 |3,84|76,66|7,31|0,1602|0,8669|0,0994|0,9208|0,8440|
| Tự nhiên | Past 0,5 |0,58|35,17|1,14|0,0157|0,5777|0,0162|0,7528|0,5531|
| Tự nhiên | Past Val |8,83|10,68|9,66|0,0930|0,5777|0,0162|0,9919|0,5512|

| Seed | Ngưỡng Val | MCC Val | TN tự nhiên | FP | FN | TP | F1 % | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Final |0,5| — |217142|18528|225|739|7,31|0,1602|
|42|0,855852|0,1546|234525|1145|857|107|9,66|0,0932|
|73|0,944888|0,1595|234626|1044|864|100|9,49|0,0912|
|101|0,891083|0,1542|234573|1097|857|107|9,87|0,0952|
|137|0,934042|0,1537|234690|980|859|105|10,25|0,0988|
|211|0,938586|0,1549|234608|1062|868|96|9,05|0,0868|

Độ lệch chuẩn mẫu F1 Past Val là 0,82 điểm % trên 1:1 và 0,45 điểm % tự nhiên. Kiểm tra độ nhạy riêng khi đổi mẫu âm 1:1 năm lần và giữ nguyên 964 lỗi cho F1 Final 83,25 ± 0,42%, Past seed 42 tại ngưỡng Val 19,92 ± 0,04%. Không dùng kết quả này để chọn mẫu. Tra [Validation](results/stage4/validation.csv), [102 hàng Test gồm bốn ô nhầm lẫn](results/stage4/metrics.csv), [trung bình và SD](results/stage4/metrics_summary.csv) và [độ nhạy](results/stage4/sensitivity_summary.csv).

### 22.3. Ablation và khoảng tin cậy

| Nhánh Past tại ngưỡng Val riêng | Số biến | F1 1:1 % | MCC 1:1 | F1 tự nhiên % | MCC tự nhiên |
|---|---:|---:|---:|---:|---:|
| Đủ |17|19,17|0,2133|9,66|0,0930|
| Bỏ Inter |5|35,73|0,1435|1,50|0,0222|
| Bỏ History |13|19,50|0,2154|9,77|0,0941|
| Bỏ Route |16|19,07|0,2132|9,70|0,0934|
| Chỉ Inter |12|18,53|0,2101|9,49|0,0912|

Bỏ Inter làm MCC tự nhiên giảm 0,0708 (CI 95% của chênh lệch −0,1078 đến −0,0284). Chênh lệch khi bỏ History (+0,0011) hoặc Route (+0,0004) có khoảng chứa 0. Việc F1 cân bằng tăng khi bỏ Inter đi kèm Recall tăng và Precision giảm. Không chọn lại nhánh. Không huấn luyện lại Final.

Ước lượng tự tương quan tỷ lệ lỗi theo đơn vị Date trên Fit, xét lag 1–30 để tìm ba lag liên tiếp có trị tuyệt đối dưới 0,1, tối thiểu 5, dự phòng 30. Kết quả 30 đơn vị Date mỗi khối. Lấy lại 12 khối có hoàn lại 2.000 lần, seed 26012, không tách cùng E, cùng trọng số cho các mô hình và seed. Không fit lại. [2.838 khoảng phân vị 2,5–97,5%](results/stage4/intervals.csv) gồm so sánh ghép cặp, P/R theo ngân sách và chỉ số tại ngưỡng, không có lượt bị loại. Số khối ít, khoảng chỉ mô tả biến thiên lô có điều kiện trên các mô hình đã fit, chưa hiệu chỉnh đa so sánh.

F1 tự nhiên Past Val 9,66% [5,54%, 13,16%], Final 7,31% [5,68%, 8,96%]. Chênh lệch +2,36 điểm % [−0,61, +5,14] chưa xác nhận cải thiện. Chênh lệch MCC −0,0672 [−0,0905, −0,0438]. Ngưỡng MCC không tối ưu F1. Accuracy cao trên phân bố lệch không đảm bảo bắt được nhiều lỗi.

![So sánh theo khối Date](results/stage6/paired.png)

### 22.4. Kiểm tra theo ngân sách và tài nguyên

Xếp điểm cả lô, hòa dùng hoán vị seed 2026 độc lập nhãn, làm tròn xuống. Số lỗi thập phân là trung bình 5 lần. Mỗi ô ghi số lỗi / Precision % / Recall % / lift so với tỷ lệ lỗi lô.

| Ngân sách | K | Final | Past-only |
|---|---:|---|---|
|0,5%|1.183|143 / 12,09 / 14,83 / 29,67|103,6 / 8,76 / 10,75 / 21,50|
|1%|2.366|213 / 9,00 / 22,10 / 22,10|111,4 / 4,71 / 11,56 / 11,56|
|2%|4.732|362 / 7,65 / 37,55 / 18,78|121,4 / 2,57 / 12,59 / 6,30|

[Chi tiết](results/stage4/budget.csv). Kiểm tra top-k cần đợi đủ lô. Ngưỡng cố định có thể tạo số cảnh báo khác ngân sách.

Đo CPU bằng perf_counter, psutil lấy mẫu RSS tiến trình và con mỗi 10 ms, có thể bỏ sót đỉnh ngắn. [Fit](results/stage4/fit_cost.csv) Past đủ 17 trung vị 0,169 s, RSS đỉnh trung vị 625 MiB. [Test](results/stage4/test_cost.csv) tách làm nóng, batch 4.096. Past khoảng 0,90 s và 903 MiB, trung vị độ trễ batch 15,62 ms và p95 18,61 ms qua 5 seed. Final 0,956 s và 866 MiB, 16,02 và 20,70 ms. Tạo Past 3,662 s, 1.255 MiB trên 1.183.747 đầu vào. Final 8,105 s, 1.790 MiB để dựng 236.634 hàng với ngữ cảnh toàn lô. Phạm vi tạo biến khác nhau, đã có cache, thiếu phép đo fit Final gốc. Không suy độ trễ vận hành.



## 23. Giai đoạn 5 · Đối chiếu công trình

Xem [ma trận phương pháp, biến, tỷ lệ lớp, cách chia, chỉ số và thư mục nguồn](results/stage5/comparison.md). [ExpLusion](https://doi.org/10.1016/j.cie.2026.112101) khai thác SHAP để hợp nhất mô hình, MCC 0,521. [Mangal và Kumar](https://arxiv.org/pdf/1701.00705) báo MCC 0,227 trên kiểm định chéo ngẫu nhiên và 0,21514 trên bảng công khai. [Pavlyshenko](https://doi.org/10.1109/BigData.2016.7840828) nghiên cứu thêm logistic Bayes. [Culligan](https://github.com/liamculligan/bosch-production-line-performance) tự báo private MCC 0,48726. [Đội hạng ba](https://medium.com/kaggle-blog/bosch-production-line-performance-competition-winners-interview-3rd-place-team-data-property-8b24c3747321) tận dụng cấu trúc chuỗi và mô hình xếp tầng. Các giao thức khác nhau về thời gian, ngữ cảnh, mẫu âm và tập chấm. Không xác lập thứ hạng so với Final hay Past-only. PARTIAL với các chi tiết không có trong nguồn truy cập được.

## 24. Giai đoạn 6 · Đề cương, kiểm thử và bàn giao

### 24.1. Đối chiếu giảng viên

Nguồn nội bộ *De_cuong_15_de_tai_Khai_pha_du_lieu_2026-2027.docx*, phần 3 DM26-12, mục A–K và phần 4. SHA-256 `6ABC6A17228A15D6BCA7FE764E54D9F4044B41CE4D71E4AF8B060B098B8C7166`. Thí nghiệm riêng đáp ứng yêu cầu cùng biểu diễn cho phát hiện bất thường và phân lớp. Không dùng để sửa hai mô hình §22. [Khóa trước chấm](results/course/lock.json) và [biên bản kết thúc](results/course/completed.json). Holdout vẫn là lô nội bộ đã quan sát.

- **M1–M2 PASS.** Đọc train_numeric theo khối 12.000. Giữ [428/968 cột](results/course/fields.csv) thiếu tối đa 95% trên Fit. Dùng 35 cờ trạm có số đo và số phép đo, trung bình, cực đại trị tuyệt đối trên mỗi dây chuyền. Khi trống, số đếm bằng 0 đi kèm giá trị thay thế 0. Tập trạm là đại diện lộ trình, không chỉ rõ thứ tự đi qua. Chuẩn hóa và PCA 10 chiều (71,23% phương sai) học trên 50.000 sản phẩm đạt Fit lấy ngẫu nhiên, seed 42.
- **M3–M4 PASS.** Isolation Forest (100 cây, 256 mẫu mỗi cây) và LOF novelty (20 láng giềng) chỉ fit trên nhóm đạt. LightGBM trọng số lớp cân bằng dùng cùng 50.000 mẫu đạt và các tập lỗi lồng nhau đến toàn bộ 5.091 lỗi Fit. Cùng đầu vào PCA. Ngưỡng MCC của cả ba phương pháp dùng nhãn Validation. Điểm top-k không cần ngưỡng này.
- **M5–M6 PASS về thực nghiệm.** [Ngân sách, P@k, R@k, lift](results/course/budget.csv) và [điểm đầy đủ](results/course/metrics.csv). Một seed, không nội suy điểm vượt. Số nhãn dưới đây chỉ tính lỗi dùng fit, chưa tính việc lọc sản phẩm đạt hoặc chọn ngưỡng bằng Validation.

| Phương pháp | Lỗi Fit | Bắt ở 0,5% / 1% / 2% | P@1% | R@1% | PR-AUC hình thang | MCC |
|---|---:|---|---:|---:|---:|---:|
| IF |0|2 / 5 / 17|0,21%|0,52%|0,00471|0,01395|
| LOF |0|17 / 30 / 52|1,27%|3,11%|0,00554|0,01507|
| GB 10% |509|58 / 93 / 117|3,93%|9,65%|0,01100|0,05234|
| GB 25% |1.273|63 / 103 / 112|4,35%|10,68%|0,01251|0,04669|
| GB 50% |2.546|81 / 106 / 117|4,48%|11,00%|0,01326|0,06395|
| GB 100% |5.091|74 / 107 / 119|4,52%|11,10%|0,01373|0,07039|

![Kiểm tra có giới hạn](results/stage6/budget.png)

**M7 PASS và câu hỏi đề cương.** Q1, IF tìm 5 và LOF tìm 30 trong 964 lỗi khi kiểm tra 2.366 sản phẩm. Q2, 509 nhãn đã vượt cả hai ở 1%. Mức tối thiểu thật chưa biết. Q3, trên Fit với ít nhất 1.000 sản phẩm, [cặp L0_S21 và L2_S26](results/course/rules.csv) có 21/1.658 lỗi (1,27%, lift 1,72). [Tập trạm L1_S24, L3_S29, S30, S33, S34, S35, S37](results/course/routes.csv) có 72/4.466 lỗi (1,61%, lift 2,19). Các S sau S29 đều thuộc L3. Đây là luật đồng xuất hiện thăm dò, có thể do cơ cấu sản phẩm hoặc kiểm tra lại, chưa xác nhận nguyên nhân.

Q4, [20 mẫu đã định trước](results/stage6/interpretation.csv) gồm 10 IF cao nhất rồi 10 LOF cao nhất chưa chọn, đều có Response 0. Có 11 tập trạm chưa gặp trong Fit và 9 tập hiếm. Ví dụ Id 1253637 có tổ hợp chỉ gặp 10 lần và trung bình L2 lệch +6,28 độ lệch chuẩn. Tuyến hiếm vẫn có thể hợp lệ. PCA và thống kê gộp có thể che sai lệch cục bộ. [Ví dụ đối chiếu hậu kiểm](results/stage6/positive_examples.csv) cho thấy LOF xếp lỗi 628130 ở hạng 71 nhưng lỗi 1028354 ở hạng 236.446. Chọn lỗi đứng đầu và cuối mỗi bảng chỉ để minh họa, không thay mẫu M7 hay chỉnh mô hình.

### 24.2. Nghiệm thu

| Nội dung | Trước | Công việc thực hiện | Bằng chứng | Sau |
|---|---|---|---|---|
| §21.6 nội bộ | PENDING | 25 fit, hai Test, replay, ngân sách, CI và chi phí | §22, results/stage4 | PASS |
| Past-only đồng thời P/R/F1 ≥70% | PENDING | Chấm hai quy tắc | metrics.csv | FAIL |
| Chi tiết nguồn bên ngoài | PENDING | So sánh, đánh dấu ô chưa xác minh | §23 | PARTIAL |
| DM26-12 M1–M7 | PARTIAL | Thí nghiệm chung PCA và luật trạm | §24.1 | PASS |
| Kiểm thử mới | PENDING | Ngưỡng hòa, thứ tự khóa và băm, điểm, trọng số, CI, học phần | [6/6 đạt](results/stage4/tests.log) và [2/2 kiểm tra bàn giao](results/stage6/delivery.log) gồm 108 ma trận, 96 dòng ngân sách, notebook và Id | PASS |
| Notebook | PARTIAL | Đọc bảng lưu, thay đường dẫn tuyệt đối và phụ thuộc Parquet cũ, chạy 91 ô mã | [Notebook](notebooks/DM12_V3_FINAL.ipynb) | PASS |
| Kiểm thử V4/V5 và lịch sử sàng lọc | BLOCKED | Kiểm tra lại điều kiện fixture. Thiếu active.parquet, population.parquet, ma trận 2.875 và 2.315 biến cùng mã xuất gốc. Chỉ kiểm tra trực tiếp 1.180 biến ở §21 | §21.4, tests/test_acceptance.py | BLOCKED |
| Kiểm định độc lập và triển khai | BLOCKED | Thiếu lô mới, giờ nhận từng đo và nhãn QA | §21.6 | BLOCKED |
| Hồ sơ học phần và đóng góp | PARTIAL | Đối chiếu README và lịch sử Git | §24.3 | PARTIAL |

Không chạy lại các kiểm thử cũ đã đạt, không bỏ qua fixture để tuyên bố toàn dự án đạt. [Hướng dẫn tái lập](RUNBOOK.md), [danh mục từng tệp](MANIFEST.md) và SHA256SUMS.txt trong ZIP. Các mục trước §22 phản ánh từng thời điểm, kể cả lệnh dừng cũ.

### 24.3. Phân công và điều kiện nộp

README §7 là đề xuất. Trần Anh Hải được đề xuất phụ trách tích hợp, đặc trưng và huấn luyện. Lê Trung Hiếu được đề xuất phụ trách EDA, tiền xử lý, hình và kiểm thử. Chưa có chứng cứ nối tài khoản Git với từng cá nhân hoặc xác nhận phần trăm, nên chưa quy công. Cần đối chiếu bản báo cáo học phần 7 chương, 15–25 trang Times New Roman 13, slide, nhật ký tuần, minh chứng rà soát chéo, lịch sử đóng góp cá nhân và chữ ký. Báo cáo kỹ thuật này chưa xác nhận đủ hồ sơ đó. AI Codex hỗ trợ viết và chạy mã đối chứng, kiểm thử, tổng hợp nguồn, cập nhật tài liệu và đóng gói. Chưa có xác nhận của hai sinh viên về nội dung và khai báo AI chính thức.

### 24.4. Bảy câu hỏi cuối PLAN.MD

1. **Leakage?** Có bằng chứng nhìn trước và dùng ngữ cảnh xuyên tập nếu dự báo ở cuối Date. Chưa thấy bằng chứng dùng trực tiếp Response của sản phẩm cần dự báo.
2. **Số lượng?** Theo công thức ở mốc E, 25 không hợp lệ (24 biến hàng kế và SeriesLen), 5 hợp lệ có điều kiện (4 History, 1 Route), 0 chưa truy vết. Về thời điểm nhận thực, chưa xác minh được 5 biến còn lại, 0 đã chứng minh sẵn có trong vận hành.
3. **Rủi ro lớn nhất?** `R3__start_next` chiếm 69,20% gain, cả nhóm Inter 91,69%. Gain không lượng hóa phần điểm do nhìn trước.
4. **Đáng tin đến đâu?** Tái lập được kết quả hồi cứu trên mẫu nội bộ. 76 FP trên 1:1 trở thành 18.528 FP trên tự nhiên. Không ngoại suy mức 83,08% F1.
5. **Holdout độc lập?** Không. Dùng lại và có ngữ cảnh toàn lô Final. Cần lô mới sau khóa.
6. **Past-only?** Giữ 5 công thức có điều kiện, thay 12 bằng lịch sử trước E, loại 13, xử lý đồng thời các hàng cùng E. Đã fit và chấm 17 cột khóa theo §22.
7. **Đủ sang Giai đoạn 3?** Đã được duyệt và hoàn thành phạm vi nội bộ. Phê duyệt đối chứng tiếp theo chỉ bao phủ kiểm định nội bộ. Dừng sau bàn giao.



<a id="task04"></a>
## 25. Nhiệm vụ 04 · Khắc phục và kiểm chứng bổ sung

**Kết luận ngày 31/12/2026.** Đã khôi phục quy trình sàng lọc cho 2.875 ứng viên, xếp hạng lại 2.315 biến hoàn toàn trên Fit và tái lập V3 từ sáu CSV. Nhánh mới 99 biến không đạt mục tiêu 70% và chưa chứng minh được lợi ích thay thế Past-only 17. Tám ca phụ thuộc kho cũ vẫn gặp lỗi thiết lập. Chưa có lô độc lập, nhật ký lúc nhận phép đo hoặc xác nhận đóng góp của sinh viên. Các mốc trước §25 là lịch sử.

### 25.1. Bảng xử lý sau nghiệm thu có điều kiện

| Nội dung chưa đạt | Nguyên nhân | Giải pháp | Kết quả trước | Kết quả sau | Minh chứng | Trạng thái |
|---|---|---|---|---|---|---|
| PLAN tổng thể | Bản hiện hành chỉ là nhiệm vụ 01 | Tìm trong Git, tài liệu, Downloads và ổ D | Chưa xác thực | Không có bản đủ căn cứ để thay thế | PLAN.MD giữ nguyên | BLOCKED |
| Ma trận ứng viên và sàng lọc | Thiếu bản xuất | Ghép cột gốc đã xử lý, History, mining và R1–R6 theo Id. Bảo toàn kiểu số | Trực tiếp 1.180 cột | 2.875 quyết định khớp, 2.315 cột còn lại đúng thứ tự | [Bảng kiểm](results/task04/precision_audit.csv) | PASS |
| Xếp hạng Fit | Thiếu bảng đầu vào | Dựng lại và gọi hàm xếp hạng với 10.182 hàng Fit | Chỉ đối chiếu công thức | 2.315/2.315 vị trí, 22 chỉ tiêu mỗi biến khớp | [Đối chiếu](results/task04/ranking_checks.csv) | PASS |
| Tiền xử lý và xuất lịch sử | Không đủ mã xuất nguyên bản và cache nguồn | Kiểm băm, kiểm quy trình mới, kiểm cửa sổ WoE | Thiếu chuỗi chứng cứ | Phục hồi có kiểm chứng từng phần. Không chứng minh toàn bộ quá trình gốc | [Danh mục](results/task04/verified_artifacts.csv) | PARTIAL |
| Dự đoán Validation lịch sử | Thiếu điểm từng Id | Nạp 22 mô hình, dựng từ vựng trên Fit | Chỉ Final được replay | Khớp 22/22 hàng tổng hợp. Thiếu file gốc để xác nhận từng xác suất | [Replay](results/task04/replay22.csv) | PARTIAL |
| Fixture cách ly | Thiếu population | Dựng quần thể và chạy lại ca đã bỏ qua | 1 skip | 1/1 đạt, bảng phân chia khớp | [Log](results/task04/isolation.log) | PASS |
| Fixture V4/V5 | Thiếu kho có băm | Chỉ dùng bản sao được xác minh trong cây biệt lập | 8 lỗi | 52/58 tệp khớp, còn 8 lỗi | [Log](results/task04/archive.log) | BLOCKED |
| Dựng lại V3 | Chưa chạy trình điều phối | Chạy rebuild_final.py từ gói đã nghiệm thu, đích mới | Chưa thử | 37/37 tệp kiểm tra giống byte | [Đối soát](results/task04/reproducibility.csv) | PASS |
| Mở rộng mô hình | Tín hiệu yếu ngoài S32 | 18 lượt cuốn chiếu, 5 seed sau chọn, hai Test, CI ghép cặp | 17 biến | 99 biến, báo cả kết quả xấu | [Bảng điểm](results/task04/metrics.csv) | PASS |
| P, R và F1 đồng thời ≥70% trên 1:1 | Recall thấp, dịch chuyển tỷ lệ và tín hiệu yếu | Cùng quy tắc ngưỡng Validation, giữ nguyên kết quả cũ | F1 50,10% với 17 biến ở phép đối chứng mới | F1 42,51% với 99 biến | [Cùng quy tắc](results/task04/matched.csv) | FAIL |
| Nguồn nghiên cứu | Thiếu chi tiết | Đọc hai bản tác giả IEEE, đối chiếu DOI, Kaggle và tài liệu phương pháp | Pavlyshenko mới có tóm tắt | Xác minh thêm AUC và phần chia. Còn thiếu toàn văn ExpLusion và một số tỷ lệ lớp | [Nguồn](results/task04/research.md) | PARTIAL |
| Hồ sơ kỹ thuật | Thiếu báo cáo học phần và slide | Tạo Word, PDF, slide, notebook riêng, hướng dẫn | Chưa đủ | 7 chương, 16 trang chính, 11 slide và 95 ô mã chạy đạt | [Đề cương](results/task04/course_check.md) | PASS |
| Hồ sơ cá nhân | Thiếu xác nhận | Tra tài liệu tuần 1–3, lịch sử Git, khai báo AI | Đề xuất | Có bảng minh chứng, chờ nhật ký thật, tỷ lệ, đánh giá chéo và ký | Phụ lục B | PARTIAL |
| Kiểm định độc lập | Chỉ có train có nhãn và Test Kaggle không nhãn | Kiểm tra nguồn khả dụng | Thiếu lô mới | Vẫn thiếu lô và giờ nhận | §25.6 | BLOCKED |

### 25.2. Tái dựng ma trận và kiểm tra Leakage

Chỉ dùng 11.606 Id thuộc Fit và Validation cân bằng làm hàng mục tiêu, không dùng nhãn Holdout. Các nhóm lân cận hồi cứu vẫn dùng toàn lô train và test để dựng ngữ cảnh như bản cũ. Đã tách mã và thư mục khỏi nhánh dự báo. [Hai ma trận dẫn xuất](results/task04/precision_matrices.csv) là bản dựng mới. Không có checksum ma trận lịch sử để kết luận giống từng byte.

1. Đọc lại phép đo trên các Id mục tiêu, dựng hỗ trợ, độ phủ, thống kê chuẩn hóa, cờ thiếu, danh mục, đường đi, lịch sử và biến tham khảo. Học từ vựng trên Fit. Dùng thang đo Fit tự nhiên đã lưu cho các thống kê chuẩn hóa. Bản thử đầu tính lại trên mẫu 1:1 làm một cột đếm L0 khác quyết định lịch sử. Độ lệch chuẩn của một số cảm biến bằng 0 trên mẫu nhỏ, dương trên Fit tự nhiên. Các tệp audit.csv và audit_extended.csv ghi hai mốc chẩn đoán.
2. Dựng lại các khối R trong t04_reference.py bằng các hàm lịch sử đã chuyển đầu vào. Kiểm tra [WoE](results/task04/woe_check.csv) trên các khối đi trước, không có nhãn Validation trong phần học. Đối chiếu [30 biến](results/task04/alignment30.csv) với §21 cho 0 giá trị khác trên ngưỡng sai số 10⁻⁷.
3. Khi ép sớm về float32, số cột giữ còn 2.313. R3__TotalTime trùng fe__date__product_span và R5__maxdate trùng R3__EndTime ở độ chính xác này. Giữ số thực độ chính xác kép của R3 cho phương sai 417,4572806566 và 76.451,780452874 đúng bảng lịch sử. So tất cả cột trên Fit theo thứ tự danh sách kiểm toán, chuẩn hóa NaN và số 0 có dấu, xác nhận bằng so sánh vector sau khi gom theo hash. Kết quả 11 cột toàn NaN, 121 hằng, 428 trùng và 2.315 giữ. Tất cả tên cột trùng, quyết định và độ phủ khớp. Không ép số lượng đầu ra theo danh sách KEEP.
4. Cột variance_ok trong precision_audit.csv là so sánh thô trước mã hóa. 31 biến danh mục và mã đường đi cần factorize trên Fit theo hàm feature_selection.rank_competition_fixed. Sau bước này cả 2.315 phương sai đều khớp. Adapter t04_rank thay nguồn đọc dữ liệu trong tiến trình kiểm toán, cung cấp đúng Fit, không thay test hoặc các phép chấm điểm. Cả 22 trường số và logic trong bảng xếp hạng khớp với sai số tương đối 10⁻⁷ và tuyệt đối 10⁻¹⁰. Không kiểm tra cột mô tả group bằng phép so số.
5. Chạy 22 mô hình đã lưu trên 1.424 Id Validation. Sai lệch cực đại ở các thước đo tính lại là 1,11 × 10⁻¹⁶. [Điểm theo Id](results/task04/retrospective_validation.parquet) là điểm dựng lại. Hai lịch sử 318 cột, nhóm khai phá 126 cột và các bảng Numeric, Categorical, Date, Date Route đã khớp hash. Bản active ban đầu chỉ có ba cột, sau đó phục hồi đủ trường với Id int64, thời gian int32 và Response int8, khớp SHA-256. Xem verified_artifacts.csv cho trạng thái sau cùng.

Lọc và xếp hạng chỉ học từ Fit trong bản tái lập. Điều này không làm cho dữ liệu hàng kế tiếp trở nên sẵn có ở thời điểm dự báo. Giữ nguyên nhận định §20 về 25 biến không phù hợp tại E và 5 biến phụ thuộc giả định vận hành. Không có bằng chứng mới về việc đọc trực tiếp nhãn Holdout để dự báo.

### 25.3. Thí nghiệm mở rộng có khóa

Giữ nguyên 17 biến, thêm 9 số đo hiện tại, 9 cờ thiếu, 1 thời lượng, 50 số đếm theo trạm và 16 thống kê dây chuyền. Tổng cộng 102 cột. Lọc riêng trên từng phần học. Ở Fit cuối, loại 4 cờ trùng. Điểm IF 50 cây, 256 mẫu mỗi cây, học từ mẫu đạt của phần học, nâng tổng lên 99. Không sử dụng Id làm đầu vào, nhãn lịch sử chưa có, thành viên tập Test hay phép đo của hàng kế tiếp. Biến hiện tại chỉ được coi là sẵn có khi toàn bộ sản phẩm đã hoàn tất theo Date.

[Cửa sổ](results/task04/rolling.csv) có cặp thời điểm kết thúc học tối đa và bắt đầu chấm tối thiểu lần lượt 549,99 và 550, 769,99 và 770, 991,41 và 991,42. Hai cửa sổ trong Fit và một Validation. Sáu cấu hình dùng seed 42, so sánh 36 cột đầu, nhóm mở rộng, tỷ lệ lấy âm, trọng số, 40 cột theo gain, 15/31 lá, 110/140 cây và điểm IF. [Điểm chọn](results/task04/selection.csv) trung bình của 0,5 AUC + 0,4 min(P,R) quy về 1:1 + 0,1 AP. Đây là tiêu chí nội bộ. Tối ưu ngưỡng trên chính từng cửa sổ có thể làm điểm chọn lạc quan.

Phương án thêm IF đạt 0,530506 so với 0,530089 của phương án giảm lá. Dùng 40.728 mẫu đạt, 5.091 lỗi, trọng số dương 8, 110 cây, 15 lá, tốc độ học 0,06. Năm seed như §22. Chọn ngưỡng riêng cho mỗi seed chỉ từ Validation. Ngưỡng equal tối đa hóa min(P,R) với P = TPR/(TPR + FPR) trên phân bố giả định 1:1, hòa ưu tiên F1, MCC rồi ngưỡng cao. Ngưỡng val_mcc dùng phân bố tự nhiên. Công bố thêm 0,5.

Ngày 31/12/2026 theo UTC, ngưỡng bổ sung cho 17 biến ghi lúc 05:06:20, [khóa nhánh 99](results/task04/lock.json) lúc 05:06:25, [mở Test](results/task04/test_start.json) lúc 05:06:36, [ghi điểm](results/task04/test_end.json) lúc 05:07:09. SHA-256 khóa b2ecf59e80ded559c1f9bda82804888ee9ee87d27f889500279feb2f9f7ef46a. Không chọn lại cấu hình sau chấm. Đồng hồ và tệp băm là bằng chứng cục bộ.

### 25.4. Hiệu năng và chi phí

| Phân bố và quy tắc | Nhánh | P % | R % | F1 % | MCC | AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| 1:1, 0,5 | Final |90,67|76,66|83,08|0,6961|0,8640|0,8849|
| 1:1, 0,5 | 17 |58,46|35,17|43,86|0,1114|0,5797|0,6125|
| 1:1, 0,5 | 99 |63,91|20,81|31,36|0,1218|0,5825|0,6115|
| 1:1, equal | 17 |56,64|44,96|50,10|0,1076|0,5797|0,6125|
| 1:1, equal | 99 |58,27|33,55|42,51|0,1044|0,5825|0,6115|
| 1:1, val_mcc | 17 |93,28|10,68|19,17|0,2133|0,5797|0,6125|
| 1:1, val_mcc | 99 |94,45|8,92|16,28|0,1977|0,5825|0,6115|
| Tự nhiên, 0,5 | Final |3,84|76,66|7,31|0,1602|0,8669|0,0994|
| Tự nhiên, val_mcc | 17 |8,83|10,68|9,66|0,0930|0,5777|0,0162|
| Tự nhiên, val_mcc | 99 |9,21|8,92|9,03|0,0868|0,5875|0,0159|

Trừ Final, số liệu là trung bình chỉ số của 5 seed. Mức 50,10% là mốc cao nhất trong các quy tắc đã công bố của hai nhánh Past-only, dùng thêm ngưỡng equal. Không sửa kết quả cũ. F1 của 99 biến trên 1:1 equal có SD 1,94 điểm %, CI 95% từ 37,37% đến 45,90%. So cùng quy tắc, F1 giảm 7,59 điểm % [−12,89, −2,79], Recall giảm 11,41 điểm %, Precision tăng 1,63 điểm %. [Chênh lệch ghép cặp](results/task04/matched_ci.csv). Ngưỡng chọn trên Validation không giữ được Recall khi chuyển sang lô sau.

Trên tự nhiên, F1 mới 9,03% với SD 0,64 điểm %, CI [5,19%, 12,73%]. Chênh lệch F1 −0,63 điểm % [−1,52, +0,16]. AUC tăng 0,00981 [−0,02117, +0,03832], AP giảm 0,00025. Chưa chứng minh cải thiện xếp hạng. Với seed 42 tại ngưỡng MCC, TN 234.642, FP 1.028, FN 858, TP 106. [192 hàng điểm và ma trận](results/task04/metrics.csv) gồm toàn tập, nhóm thiếu và có F3850, hai giao thức, cả đối chứng IF, LOF và GB. Hai nhánh Past-only cùng không tìm được lỗi nào trong 842 lỗi thiếu F3850 ở ngưỡng MCC. ROC-AUC nhóm thiếu của 99 biến chỉ 0,5404, so với 0,8310 ở nhóm có F3850.

| Ngân sách tự nhiên | K | Final | Past 17 | Mở rộng 99 | P@K mới | R@K mới | IF / LOF / GB đủ nhãn |
|---|---:|---:|---:|---:|---:|---:|---|
|0,5%|1.183|143|103,6|104,6|8,84%|10,85%|2 / 17 / 74|
|1%|2.366|213|111,4|112,0|4,73%|11,62%|5 / 30 / 107|
|2%|4.732|362|121,4|120,2|2,54%|12,47%|17 / 52 / 119|

[102 dòng ngân sách](results/task04/budget.csv), [1.288 khoảng](results/task04/intervals.csv) theo khối như §22, không có lượt thiếu lớp. CI chỉ áp dụng cho toàn bộ từng giao thức. Tại 1%, chênh lệch Recall 99 trừ 17 là +0,062 điểm % [−0,479, +0,432]. Phép đối chiếu 99 với 17 thay nhiều yếu tố đồng thời, không quy lợi ích riêng cho IF. Các phương án học phần vẫn dùng seed 42.

[Chi phí fit](results/task04/train_cost.csv) trung vị 10,31 giây, RSS đỉnh trung vị 1.640 MiB. Đọc và gộp Numeric tốn 283 giây, 831 MiB. [Khi chấm](results/task04/test_cost.csv), dựng bảng từ cache 3,04 giây, bổ sung điểm IF trung vị 2,63 giây, dự đoán 2,84 giây cho 236.634 sản phẩm. Batch 4.096 mất trung vị 45,03 ms và p95 trung vị 73,62 ms. Tách làm nóng. Các tiến trình chạy đồng thời nên không so tốc độ trực tiếp với §22.

![Hiệu quả theo mức nhãn](results/task04/labels.png)

### 25.5. Kiểm thử, nguồn và hồ sơ

- Chạy lại [bộ đầy đủ](results/task04/pytest_full.log) có 59 đạt, 1 bỏ qua, 8 lỗi. Giữ nguyên bài kiểm thử. 6 ca mới đạt gồm quyết định lọc, tái lập thứ hạng và điểm, ngưỡng, ma trận, ngân sách, CI và cấu trúc tài liệu. Trong cây riêng đã tái tạo 690.157 hàng Fit và đối chiếu 9 phần chia, [ca cách ly](results/task04/isolation.log) đạt. Tính theo từng ca duy nhất là 60 đạt và 8 bị chặn, không phải một lần chạy toàn bộ thành công.
- Tám lỗi ban đầu dừng ở active.parquet. Sau phục hồi active, [kiểm tra biệt lập](results/task04/archive.log) dừng ở inventory.parquet. Tệp prior160 và 29 bản mô hình có đuôi dòng CRLF được khôi phục trong bản sao theo SHA cũ. Vẫn thiếu inventory.parquet, inventory_values.parquet, top400.parquet, validation.parquet của V4 và oof.parquet, validation.parquet của V5. Chưa có fit và validation 400 cột nguyên bản để kiểm tiếp chữ ký của fixed_manifest. Không thay giá trị băm mong đợi.
- [Nghiên cứu](results/task04/research.md) bổ sung toàn văn [Pavlyshenko](https://arxiv.org/pdf/1612.05740) về 500 biến, Validation 25%, AUC 0,753 và 0,91 khi thêm tín hiệu Id. [Mangal và Kumar](https://arxiv.org/pdf/1701.00705) dùng CV ngẫu nhiên. [ExpLusion](https://www.sciencedirect.com/science/article/pii/S0360835226003025) báo MCC 0,521. Chưa có phép so cùng giao thức để tuyên bố vượt paper hoặc Kaggle.
- [Word](results/task04/Bao_cao_DM26_12.docx), [PDF](results/task04/Bao_cao_DM26_12.pdf), [slide](results/task04/Thuyet_trinh_DM26_12.pptx), [notebook 04](notebooks/DM12_V3_NV04.ipynb). Bản PDF kết xuất riêng từ nội dung Word có 19 trang gồm bìa, 16 trang chính và 2 phụ lục. Đã kiểm tra hình ảnh toàn bộ PDF và slide, mở lại DOCX, kiểm tra cấu trúc và xem trước một phần Word. Chưa xác nhận phân trang bằng Microsoft Word. Slide dùng ảnh biểu đồ và chữ chỉnh sửa được.
- [Bảng yêu cầu và phân công](results/task04/course_check.md) ghi nguồn nội bộ, tài liệu có tên Trần Anh Hải, phần đề xuất của Lê Trung Hiếu và các xác nhận còn thiếu. AI hỗ trợ mã, chạy thử, kiểm toán, tổng hợp nguồn, báo cáo và slide. Không xác nhận thay sinh viên. Chưa biết ngày tải gốc và quyền tái phân phối dữ liệu.
- [Tái lập](results/task04/REPRODUCE.md) ghi cách chạy, phiên bản và phạm vi. Đã chạy thực tế rebuild_final.py. Script t04_pipeline.py tập hợp các bước riêng, chưa chạy toàn chuỗi lần nữa. MANIFEST.md ở gốc ZIP liệt kê từng tệp. Không commit hoặc push.

### 25.6. Điều kiện tiếp tục

Giữ Final làm mốc hồi cứu và Past-only 17 làm baseline theo Date. Không chọn lại mô hình trên Holdout. Chỉ xem xét đánh giá độc lập khi có lô có nhãn chưa từng dùng làm ngữ cảnh hoặc phát triển, khóa trước khi nhận, lưu thời điểm phép đo đến, sản phẩm hoàn thành và có nhãn QA. Không suy giá trị triển khai từ việc tái lập đúng kết quả nội bộ. Dừng sau Nhiệm vụ 04.

