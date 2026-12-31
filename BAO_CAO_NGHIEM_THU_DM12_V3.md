# Nghiệm thu DM26-12 V3 · Phát hiện sản phẩm lỗi Bosch

**31/12/2026 · Nhóm 2 · Test nội bộ 1:1 · Trạng thái chung PARTIAL**

## 1. Kết luận và phạm vi

**Có rò rỉ thông tin tương lai nếu dùng Final để cảnh báo khi sản phẩm vừa hoàn tất.** Mô hình dùng 24 biến lấy hàng kế tiếp và một biến cần biết cả chuỗi. Cách ghép này còn cho phép đầu vào Fit phụ thuộc vào hàng Test. Không thấy `Response` của Test trong công thức 30 biến. Điểm Final chỉ mô tả phát hiện hồi cứu trên lô dữ liệu đã thu thập đầy đủ.

**Past-only** giữ bốn trung bình History và một khoảng thời gian Route. Trên cùng 1.928 sản phẩm, số lỗi phát hiện giảm từ 739 xuống 397. Mốc đồng thời 70% cho Precision, Recall và F1 là mục tiêu nội bộ. Final đạt mốc đó trong đánh giá hồi cứu. Past-only chưa đạt.

Mọi phép chấm dưới đây dùng mẫu 1:1. Nhóm phân tích con có thể có tỷ lệ lớp khác nhau. Không suy rộng Precision, số cảnh báo hay ngân sách sang nhà máy. Không thực hiện phép chấm theo tỷ lệ thật trong đợt này. Test nội bộ lấy từ train Kaggle có nhãn. Test Kaggle không nhãn chỉ cung cấp dữ liệu đo cho việc tái tạo Final.

Nguồn đối soát gồm [mô hình đã khóa](results/modeling/competition_fixed/no_membership_top30.txt), [kết quả gốc](results/modeling/competition_holdout/00_summary.json), [kiểm tra đầu vào](results/acceptance/v3_audit/balanced/checks.json), [kết quả đối chứng](results/acceptance/v3_audit/balanced/results.json) và [notebook chính](notebooks/DM12_V3_FINAL.ipynb). [Bản nghiệm thu cũ](https://github.com/trananhhai2006/DM26-12-Bosch-Defect-Detection/blob/caec177ce24b3f6cedd57e8a4ec6067be1a78ba5/BAO_CAO_NGHIEM_THU_DM12_V3.md) ghi nhiều thí nghiệm tiền nhiệm. Không trộn điểm của chúng với Final.

## 2. Bảng nghiệm thu

PASS là đã kiểm chứng đạt. PARTIAL là đã làm một phần. FAIL là không đạt tiêu chí. PENDING là chưa thực hiện. BLOCKED là thiếu điều kiện để hoàn tất. Cột trước phản ánh bằng chứng có sẵn khi tiếp nhận, gồm cả phần kiểm toán cục bộ chưa hoàn chỉnh.

| Nội dung | Trạng thái trước | Công việc thực hiện | Bằng chứng | Trạng thái sau |
|---|---|---|---|---|
| Dữ liệu, Id, chia thời gian và mẫu 1:1 | PARTIAL | Đọc lại bốn CSV, đối chiếu Id chia tập, phát lại seed 42 và kiểm tra giao tập | `audit_raw`, `balanced_contract`, checks | PASS |
| 30 đặc trưng và điểm Final | PARTIAL | So giá trị, NaN và thứ tự trên 13.534 dòng, kiểm tra mã băm và xác suất | `digests`, 140 cây, 30 cột | PASS |
| Dùng Final tại thời điểm vừa hoàn tất | PARTIAL | Đếm hàng đến sau, hàng đồng thời và liên kết Fit → Test | Mục 3, `future` | FAIL |
| History, Route và nhãn trong 30 biến | PARTIAL | Đối chiếu cửa sổ, không truyền nhãn vào hàm lịch sử, thử thay đổi dữ liệu tương lai | `sensor_history`, `online_mean`, kiểm thử tiền tố | PASS |
| TE, WoE và xếp hạng | PARTIAL | Thử đảo nhãn ngoài Fit, kiểm tra 4 khối WoE và tính lại điểm tổng hợp 2.315 cột | Mục 3, chưa học lại toàn bộ ứng viên | PARTIAL |
| Trùng vector và ảnh hưởng lấy mẫu | PARTIAL | Ghép chính xác từng cặp tập, tạo biến trước khi chọn dòng mô hình, đổi seed Fit | `duplicates`, mục 4 | PASS |
| Holdout độc lập với toàn bộ quá trình nghiên cứu | FAIL | Xác nhận đã khảo sát từ trước, xác định quy trình kiểm định mới | [Lịch sử chấm](results/acceptance/metrics.csv), mục 7 | BLOCKED |
| Past-only và đối chứng LightGBM | PENDING | Loại 25 biến, tính lại History, giữ 140 cây và ngưỡng 0,5 | `metrics.Past`, `metrics.no_inter` | PASS |
| Mục tiêu nội bộ 70% cho Past-only | PENDING | Chấm một ngưỡng trên Test 1:1 | Mục 4 | FAIL |
| Ablation, seed, khoảng tin cậy, tài nguyên và ngân sách | PENDING | Chạy trên Test cố định, đối chiếu bản huấn luyện lại với Final | `metrics`, `timings`, `peak_mib` | PASS |
| Biến động, F3850 và 301 dự đoán sai | PARTIAL | Chia ba giai đoạn, TreeSHAP từng hàng, phân tích theo nhóm | `features`, `windows`, `groups`, `errors` | PASS |
| So sánh Bosch | PARTIAL | Đối chiếu nguồn gốc, cách chia và tiêu chí chấm | Mục 6, chưa có giao thức ngoài tương đương | PARTIAL |
| Đề cương, phân công và bàn giao | PARTIAL | Đối chiếu M1–M7, bảng phân công hai người, đồng bộ README và notebook | Mục 7–8 | PARTIAL |
| Nhất quán tệp lịch sử V4 → V5 | PARTIAL | Cô lập phép kiểm tra mã băm, phát lại các kiểm thử chức năng | `test_fixed_manifest_lineage` | FAIL |
| Tái lập toàn bộ dự án | PARTIAL | Phát lại đường đi bốn CSV → 30 biến → điểm và đối chứng, chạy notebook | Chưa dựng lại các nhánh EDA và tìm cấu hình cũ | PARTIAL |

## 3. Kiểm tra dữ liệu và nguồn gốc đặc trưng

[Chia tập](src/data_splitting.py) theo Date đầu tiên, phân vị 60% và 80% tại 991,42 và 1356,56. Loại 19.728 và 2.468 sản phẩm giao biên, cùng 582 sản phẩm không Date. Giữ mọi lỗi trong mỗi phần hợp lệ, lấy số sản phẩm tốt tương ứng không hoàn lại theo thứ tự Fit → Validation → Test. Fit có 5.091 mỗi lớp, Validation 712, Test 964. Không có Id giao nhau.

**Ba loại rủi ro cần tách biệt**

- **Nhãn.** `Response` quyết định lấy mẫu, huấn luyện và tính chỉ số. Không có nhãn trong các toán hạng tạo 30 biến. [TE danh mục](results/data_preparation/categorical_encoding/00_summary.json) mặc định tắt. Trong nhánh V4, `supervised` học từ các hàng lịch sử, đảo nhãn ngoài Fit không đổi đầu ra kiểm thử. [WoE R6](results/data_preparation/v4_history_1_1/competition_fixed/woe_fixed_audit.csv) dùng `fit & (end < lower)`, bốn khối đều thỏa max_end < min_start. Không cột TE hay WoE nào được đưa vào Final.
- **Tương lai và giao tập.** [Mã dựng biến](src/advanced_feature_engineering.py) ghép 1.183.747 dòng train và 1.183.748 dòng test Kaggle. `competition_neighbors` và `reference_sort_views` dùng chỉ số hạng cộng một, tương đương shift âm sau sắp xếp. `bosch_series` dùng cả phần phía sau. Không thấy rolling căn giữa trong 30 công thức. Một số hàng Date trống còn được điền chỉ số cột đầu bằng bfill trong R2. Xóa hai biến đếm thành viên train/test không tách được luồng đầu vào.
- **Lựa chọn.** [rank_competition_fixed](src/feature_selection.py) lấy `split == fit` trước khi học từ điển và xếp hạng. Từ 2.875 ứng viên, bỏ 11 toàn thiếu, 121 hằng, 428 trùng. Tính lại tổng hạng phân vị MI/Gain/Lift/AUC/AUC ngoài S32 với trọng số 20/30/20/10/20% khớp CSV. Loại hai biến thành viên rồi lấy 30 cột đầu khớp Booster. [22 cấu hình](results/modeling/competition_fixed/model_comparison.csv) đã dùng Validation để lựa chọn. Điều này không bảo đảm các đầu vào Fit có tính nhân quả. Chưa tái huấn luyện toàn bộ bước xếp hạng và không thể loại trừ ảnh hưởng từ EDA trước đây.

### Bằng chứng từ thứ tự sản phẩm

Trong bảng sau, “sau” là hàng kế tiếp có Date cuối lớn hơn Date cuối của sản phẩm đang chấm. “Cùng” không bảo đảm đã có dữ liệu trước lúc chấm. “Fit → Test” đếm liên kết tới đúng 1.928 Id Test 1:1. Các cột có thể chồng lấp. Số lần gặp hàng sau là chỉ báo về thời điểm hoàn tất, không xác định chính xác thời điểm từng giá trị cảm biến được công bố.

| Thứ tự | Sau trên Test | Cùng trên Test | Hàng xóm từ test Kaggle | Fit → Test 1:1 |
|---|---:|---:|---:|---:|
| s5 | 486 | 436 | 967 | 3 |
| s1 | 628 | 970 | 950 | 0 |
| s0 | 434 | 200 | 0 | 7 |
| s2 | 264 | 1626 | 969 | 0 |
| R3__end_next | 52 | 1876 | 998 | 0 |
| R3__total_next | 342 | 622 | 954 | 1 |
| R2__station_next | 627 | 976 | 950 | 0 |
| R5__min_Id_next | 629 | 970 | 955 | 0 |

Riêng `SeriesLen`, 540/1.928 sản phẩm thuộc chuỗi có ít nhất một sản phẩm kết thúc muộn hơn. Kiểm thử thêm một hàng làm thay đổi độ dài chuỗi và hàng kế tiếp. Các phép ghép dùng dữ liệu gốc trước khi lấy mẫu, nên đổi seed chỉ thay tập Fit được chọn. Riêng s0 phụ thuộc thứ tự tệp và cách Kaggle chia nguồn. Không có căn cứ xem hai Id kề nhau là cùng một lô vật lý.

### Từ điển 30 biến theo đúng thứ tự mô hình

Gọi I là Id, B là Date nhỏ nhất, E là Date lớn nhất, D = E − B. Với hàng hiện tại i, j là hàng liền sau theo khóa ghi trong bảng. s0 là thứ tự train rồi test, s1 là (B, I), s2 là (B, E, I), s5 là I. R2 dùng chỉ số cột Date đầu tiên không thiếu rồi thời gian ở cột đó làm tròn hai chữ số và I. R5 dùng min của 52 Date đại diện rồi I, chọn cột nhiều quan sát nhất mỗi trạm từ 10.000 hàng train đầu tiên. R3 dùng biên 9.999.999, R2/R5 dùng 0, R4 và nhóm sort/neighbor để thiếu khi không có hàng hợp lệ. trunc cắt về phía 0.

Các biến R dùng Date của train/test Kaggle, nhóm neighbor còn dùng Numeric. History dùng train Numeric và Date. Route dùng train Date. “Hồi cứu” nghĩa là loại khỏi Past-only. Cột cuối là trung bình trị tuyệt đối TreeSHAP trên 1.928 hàng theo thang log-odds.

| # | Biến | Công thức | Phạm vi | SHAP |
|---:|---|---|---|---:|
| 1 | `R3__start_next` | Iᵢ − Iⱼ theo s1 | Hồi cứu | 1,4173 |
| 2 | `R2__station_next` | Iᵢ − Iⱼ theo R2 | Hồi cứu | 0,1953 |
| 3 | `R4__stop1_next` | Eⱼ − Eᵢ theo s5 | Hồi cứu | 0,0969 |
| 4 | `R1__SeriesLen` | Số Id liên tiếp cùng B, kể cả sau i | Hồi cứu | 0,1466 |
| 5 | `R3sort2__s5_next_EndDiff` | trunc(Eᵢ − Eⱼ) theo s5 | Hồi cứu | 0,0330 |
| 6 | `R3neighbor5__s5_next_L3_S33_F3857_diff` | xᵢ − xⱼ, x = F3857 theo s5 | Hồi cứu | 0,0305 |
| 7 | `R4__start1_next` | Bⱼ − Bᵢ theo s5 | Hồi cứu | 0,0412 |
| 8 | `R3neighbor5__s5_next_L3_S38_F3952` | xⱼ, x = F3952 theo s5 | Hồi cứu | 0,0811 |
| 9 | `R3neighbor1__s1_next_L3_S38_F3952` | xⱼ, x = F3952 theo s1 | Hồi cứu | 0,0046 |
| 10 | `R3neighbor5__s5_next_L3_S30_F3494_diff` | xᵢ − xⱼ, x = F3494 theo s5 | Hồi cứu | 0,1067 |
| 11 | `R3sort2__s5_next_StartDiff` | trunc(Bᵢ − Bⱼ) theo s5 | Hồi cứu | 0,0269 |
| 12 | `R3neighbor5__s5_next_L3_S30_F3754_diff` | xᵢ − xⱼ, x = F3754 theo s5 | Hồi cứu | 0,0926 |
| 13 | `R3__end_next` | Iᵢ − Iⱼ theo (E, I) | Hồi cứu | 0,0363 |
| 14 | `R3sort2__s5_next_Duration` | trunc(Dⱼ) theo s5 | Hồi cứu | 0,0857 |
| 15 | `R3neighbor5__s5_next_L3_S30_F3744_diff` | xᵢ − xⱼ, x = F3744 theo s5 | Hồi cứu | 0,1461 |
| 16 | `R3__total_next` | Iᵢ − Iⱼ theo (D, I) | Hồi cứu | 0,0563 |
| 17 | `hist__L3_S33_F3857__mean_w1` | TB F3857, w = 1 | Past-only | 0,1117 |
| 18 | `R5__min_Id_next` | Iᵢ − Iⱼ theo R5 | Hồi cứu | 0,0252 |
| 19 | `R3sort2__s1_next_EndDiff` | trunc(Eᵢ − Eⱼ) theo s1 | Hồi cứu | 0,0821 |
| 20 | `hist__L3_S33_F3865__mean_w1` | TB F3865, w = 1 | Past-only | 0,1318 |
| 21 | `hist__L3_S33_F3855__mean_w1` | TB F3855, w = 1 | Past-only | 0,0610 |
| 22 | `hist__L3_S33_F3865__mean_w5` | TB F3865, w = 5 | Past-only | 0,1294 |
| 23 | `R3neighbor5__s5_next_L3_S33_F3859_diff` | xᵢ − xⱼ, x = F3859 theo s5 | Hồi cứu | 0,0305 |
| 24 | `R3sort2__s5_next_DurationDiff` | trunc(Dᵢ − Dⱼ) theo s5 | Hồi cứu | 0,0322 |
| 25 | `fe__date__L3_S33__start_since_product_first` | min Date S33 − B | Past-only | 0,1733 |
| 26 | `R3neighbor5__s5_next_L3_S33_F3865_diff` | xᵢ − xⱼ, x = F3865 theo s5 | Hồi cứu | 0,0221 |
| 27 | `R3neighbor5__s5_next_L3_S33_F3855_diff` | xᵢ − xⱼ, x = F3855 theo s5 | Hồi cứu | 0,0259 |
| 28 | `R3sort2__s2_next_IdDiff` | trunc(Iᵢ − Iⱼ) theo s2 | Hồi cứu | 0,0300 |
| 29 | `R3sort2__s0_next_StartDiff` | trunc(Bᵢ − Bⱼ) theo s0 | Hồi cứu | 0,0361 |
| 30 | `R3sort2__s5_next_Start` | trunc(Bⱼ) theo s5 | Hồi cứu | 0,1282 |

**History.** Với cảm biến x hiện có của chính sản phẩm, lấy trung bình x của ít nhất 5 hàng có số đo và đã hoàn tất trong [E−w, E). Làm tròn Date thành tick 0,01, giá trị cảm biến đến 6 chữ số thập phân. Thiếu x hiện tại hoặc thiếu lịch sử thì trả NaN. Không nhận nhãn. Bản gốc dùng 1.161.683 hàng theo danh sách telemetry cũ. Past-only tính bằng tổng tích lũy của mọi sản phẩm train đã hoàn tất, kể cả sản phẩm bị loại khỏi tập huấn luyện do giao biên. Cả hai cách tính đều loại các hàng kết thúc đồng thời. Trên hợp 23.608 Id gồm ba mẫu Fit, Validation và Test, mỗi biến w1 đổi 443 giá trị và w5 đổi 712 giá trị so với nguồn cũ ở sai số tuyệt đối 10⁻⁸. [Kiểm thử](tests/test_acceptance.py) gồm thời gian không sắp sẵn, đồng thời, thiếu và cắt bỏ tương lai.

**Route.** Lấy min Date tại S33 trừ B, theo đơn vị Date gốc. Việc nhân 100 chỉ dùng để lập chỉ mục thời gian History. Nếu S33 thiếu, Route là NaN. Chỉ được chấm sau phép đo cuối và với giả định bản ghi đã có sẵn. Không có log thời điểm hệ thống thực sự nhận phép đo.

**Trùng lặp.** Không vector 30 biến giống hệt giữa từng cặp Fit, Validation, Test. Với Past-only, mỗi cặp có một mẫu giá trị chung là cả năm biến cùng NaN. Có 1.168 hàng Fit, 174 Validation và 365 Test ở trạng thái đó. Đây là giới hạn phân biệt sản phẩm. Kiểm tra này không phát hiện được mọi trường hợp gần trùng hay cùng lô.

## 4. Thực nghiệm LightGBM

Cùng 140 cây, 31 lá, độ sâu tối đa 8, learning rate 0,06, min_data_in_leaf 50, L2 5, feature_fraction 0,85, max_bin 127, không bagging, ba luồng, seed mô hình 42 và ngưỡng 0,5. [Mã chạy](src/acceptance.py) nạp nguyên mô hình khóa, huấn luyện bản sao trong bộ nhớ và kiểm tra điểm khớp trong 10⁻¹² trước ablation. Không dùng Test để chọn cột, tham số hay ngưỡng. Dùng cột có sẵn theo khả năng quan sát, không bổ sung biến vào Final.

| Tập 1:1 | Mô hình | Precision | Recall | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Validation | Final | 93,80% | 78,65% | 85,56% | 0,744324 | 0,900545 | 0,925001 | 675 / 37 / 152 / 560 |
| Validation | Past-only | 57,30% | 43,54% | 49,48% | 0,114300 | 0,583570 | 0,630073 | 481 / 231 / 402 / 310 |
| Test | Final | 90,67% | 76,66% | 83,08% | 0,696125 | 0,864015 | 0,884884 | 888 / 76 / 225 / 739 |
| Test | Past-only | 54,99% | 41,18% | 47,09% | 0,077160 | 0,535154 | 0,556171 | 639 / 325 / 567 / 397 |

### Khoảng tin cậy 95% trên Test

Bootstrap 400 lần, seed 42, lấy lại 50 khối theo phân vị Date cuối, giữ nguyên các hàng trùng thời điểm trong cùng khối. Tính phân vị 2,5% và 97,5% trên cùng bộ điểm đã khóa. Khoảng này có điều kiện theo mẫu Test, không bao gồm bất định khi chọn mô hình, lấy lại mẫu Fit hoặc thay đổi nhà máy.

| Chỉ số | Final | Past-only |
|---|---:|---:|
| Precision | 0,8806 đến 0,9261 | 0,5073 đến 0,5975 |
| Recall | 0,7154 đến 0,8152 | 0,3323 đến 0,5016 |
| F1 | 0,7910 đến 0,8636 | 0,4082 đến 0,5324 |
| MCC | 0,6493 đến 0,7417 | -0,0035 đến 0,1513 |
| ROC-AUC | 0,8352 đến 0,8905 | 0,4812 đến 0,5913 |
| AP | 0,8514 đến 0,9118 | 0,5153 đến 0,6083 |

### Ablation và độ nhạy với seed lấy mẫu

Mỗi lần bỏ nhóm đều huấn luyện lại trên cùng Fit cân bằng. “Bỏ Inter” giữ bốn History theo nguồn cũ. Past-only dùng nguồn lịch sử tính lại không cần biết cách chia tập.

| Biến thể | Cột | Precision | Recall | F1 | MCC | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Final | 30 | 90,67% | 76,66% | 83,08% | 0,696125 | 0,864015 | 0,884884 |
| Bỏ Inter | 5 | 55,14% | 41,18% | 47,15% | 0,079347 | 0,536163 | 0,556607 |
| Bỏ History | 26 | 90,33% | 76,56% | 82,87% | 0,691699 | 0,871045 | 0,889709 |
| Bỏ Route | 29 | 89,08% | 76,97% | 82,58% | 0,681634 | 0,865109 | 0,886382 |
| Chỉ Inter | 25 | 90,44% | 76,56% | 82,92% | 0,692862 | 0,870674 | 0,892027 |
| Chỉ History cũ | 4 | 52,60% | 43,05% | 47,35% | 0,043250 | 0,543394 | 0,557770 |
| Chỉ Route | 1 | 60,87% | 37,76% | 46,61% | 0,145770 | 0,559887 | 0,569984 |
| Past-only | 5 | 54,99% | 41,18% | 47,09% | 0,077160 | 0,535154 | 0,556171 |

Chỉ dùng 25 biến liên sản phẩm đã cho F1 82,92%. Bỏ nhóm này làm F1 giảm 35,93 điểm phần trăm. Phần chênh lệch đo tác dụng của cả nhóm, không tách được riêng thông tin tương lai khỏi thông tin hợp lệ cùng nằm trong nhóm. Thay nguồn History sau khi bỏ nhóm chỉ làm F1 đổi khoảng 0,06 điểm.

| Seed lấy mẫu Fit | F1 Final | MCC Final | F1 Past-only | MCC Past-only |
|---:|---:|---:|---:|---:|
| 17 | 82,62% | 0,68612 | 46,13% | 0,08808 |
| 42 | 83,08% | 0,69612 | 47,09% | 0,07716 |
| 73 | 82,49% | 0,68772 | 46,73% | 0,08077 |

Test, Validation, danh sách biến, seed LightGBM và ngưỡng cố định. Các seed 17 và 73 chỉ lấy lại 5.091 sản phẩm tốt Fit. Ba lần chưa đủ để mô tả mọi biến động.

**Chi phí.** Một lượt trên máy Windows 8 GB, Python 3.11.18. Final khóa dự đoán 1.928 hàng trong 12,0 ms, RSS tiến trình sau chấm 239,9 MiB. Bản sao mất 0,758 s huấn luyện. Past-only mất 0,377 s huấn luyện và 10,7 ms dự đoán, RSS 245,5 MiB. Đỉnh working set của tiến trình đối chứng 258,2 MiB, không gồm bước đọc CSV riêng. Đây là đo một lần trong khi máy có tải khác.

### Ngân sách kiểm tra trên 1.928 sản phẩm

Làm tròn lên thành 10, 20 và 39 lượt, phá hòa bằng hoán vị seed 42 của `top_mask`. Mỗi ô ghi số lỗi tìm thấy, Precision@k và Recall@k. Xếp hạng theo điểm, độc lập với ngưỡng phân lớp. AP dùng tổng Precision theo bước tăng Recall. PR-AUC bên dưới dùng quy tắc hình thang.

| Phương án | 0,5% · 10 | 1% · 20 | 2% · 39 | PR-AUC | MCC |
|---|---:|---:|---:|---:|---:|
| Final | 10 · 100,00% · 1,04% | 20 · 100,00% · 2,07% | 39 · 100,00% · 4,05% | 0,8848 | 0,6961 |
| Past-only | 6 · 60,00% · 0,62% | 12 · 60,00% · 1,24% | 28 · 71,79% · 2,90% | 0,5578 | 0,0772 |
| Isolation Forest | 7 · 70,00% · 0,73% | 10 · 50,00% · 1,04% | 18 · 46,15% · 1,87% | 0,4565 | -0,0450 |
| LOF | 4 · 40,00% · 0,41% | 10 · 50,00% · 1,04% | 18 · 46,15% · 1,87% | 0,4625 | -0,0703 |
| LightGBM 10% mỗi lớp | 6 · 60,00% · 0,62% | 13 · 65,00% · 1,35% | 28 · 71,79% · 2,90% | 0,6060 | 0,0467 |
| LightGBM 25% mỗi lớp | 8 · 80,00% · 0,83% | 13 · 65,00% · 1,35% | 29 · 74,36% · 3,01% | 0,5843 | 0,0623 |
| LightGBM 50% mỗi lớp | 8 · 80,00% · 0,83% | 13 · 65,00% · 1,35% | 29 · 74,36% · 3,01% | 0,5733 | 0,0645 |
| LightGBM 100% mỗi lớp | 6 · 60,00% · 0,62% | 13 · 65,00% · 1,35% | 28 · 71,79% · 2,90% | 0,6022 | 0,0570 |

## 5. Phân tích sai và tính ổn định

**Thiếu F3850.** F3850 chỉ dùng để phân tích nhóm trong phép chấm, không phải đầu vào trực tiếp của 30 biến. Thiếu phép đo có thể phản ánh lộ trình hoặc cách ghi nhận. Không suy ra nguyên nhân lỗi.

| Nhóm | Tốt / lỗi | Mô hình | TP | FN | FP | Recall | MCC | ROC-AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Thiếu | 947 / 842 | Final | 624 | 218 | 68 | 74,11% | 0,686 | 0,850 |
| Thiếu | 947 / 842 | Past-only | 286 | 556 | 314 | 33,97% | 0,009 | 0,491 |
| Có đo | 17 / 122 | Final | 115 | 7 | 8 | 94,26% | 0,485 | 0,906 |
| Có đo | 17 / 122 | Past-only | 111 | 11 | 11 | 90,98% | 0,263 | 0,693 |

Nhóm thiếu chiếm 842/964 lỗi. Trong nhóm này Past-only gần mức xếp hạng ngẫu nhiên. Trong nhóm có đo chỉ có 17 hàng tốt, do đó tỷ lệ báo sai có độ bất định lớn. Không dùng các phân tích sau chấm để chọn lại mô hình.

**TreeSHAP.** LightGBM `pred_contrib=True` trên cả 1.928 hàng, kiểm tra tổng đóng góp và hằng số bằng raw score. Tổng các trung bình trị tuyệt đối của 25 biến liên sản phẩm là 3,009, bốn History là 0,434 và Route là 0,173. Đây là thước đo độ lớn, có thể phân chia tín hiệu giữa các biến tương quan. Không phải tác động nhân quả.

- Trong **225 FN**, 198 thuộc chuỗi đơn và 218 thiếu F3850. Điểm trung vị 0,205. `R3__start_next` đóng góp trung bình −1,181 log-odds. Ví dụ Id 4998 có điểm 0,333 và đóng góp −1,204 từ biến này.
- Trong **76 FP**, 63 thuộc chuỗi nhiều sản phẩm và 68 thiếu F3850. Điểm trung vị 0,840. Cùng biến đó đóng góp trung bình +1,150. Ví dụ Id 21997 có điểm 0,915 và đóng góp +1,787.
- Ở cả 301 ca sai, biến có trị tuyệt đối SHAP lớn nhất đều là `R3__start_next`. Trường `errors.FN.cases` và `errors.FP.cases` lưu Id, điểm, tên biến, đóng góp có dấu và cờ thiếu F3850. Không suy ra rằng bỏ riêng biến đó sẽ sửa được dự đoán.
- Trong 222 lỗi có chuỗi đơn, Final bỏ sót 198. Trong 742 lỗi còn lại, bỏ sót 27. Trong 106 hàng tốt có chuỗi nhiều sản phẩm, 63 bị cảnh báo nhầm. Chuỗi liên tiếp là tín hiệu mạnh và cũng là nguồn sai có hệ thống.

**Biến động theo thời gian.** Ba phần Test theo Date cuối, cắt ở 1426,627 và 1557,413. Mỗi phần không được cân bằng lại.

| Giai đoạn | Tổng / lỗi | Recall Final | F1 Final | Recall Past-only | F1 Past-only |
|---|---:|---:|---:|---:|---:|
| Đầu | 643 / 349 | 87,39% | 89,71% | 51,86% | 56,30% |
| Giữa | 642 / 315 | 76,51% | 83,25% | 36,51% | 42,75% |
| Cuối | 643 / 300 | 64,33% | 74,23% | 33,67% | 40,00% |

Tỷ lệ thiếu Route giảm từ 38,6% xuống 3,4%. Ngược lại, tỷ lệ thiếu F3952 ở hàng kế tiếp theo Id tăng từ 74,3% lên 89,9%. SHAP tuyệt đối trung bình của `R3__start_next` giảm 1,474 → 1,406 → 1,371. Cả hai mô hình mất Recall về cuối. Đây là mô tả theo ba cửa sổ, chưa chứng minh nguyên nhân. Mỗi mục `features.<tên>.windows` trong JSON có đủ số dòng, tỷ lệ thiếu, trung vị và trung bình trị tuyệt đối SHAP cho cả 30 biến.

## 6. Đối chiếu nghiên cứu Bosch

| Nguồn | Phương pháp và đánh giá gốc | Đối chiếu với DM26-12 |
|---|---|---|
| Mangal & Kumar, [Using Big Data to Enhance the Bosch Production Line Performance](https://doi.org/10.1109/BigData.2016.7840826), IEEE Big Data 2016, tr. 2029–2035, [toàn văn](https://arxiv.org/pdf/1701.00705) | Khai phá trạm S32, lộ trình, thời gian và dữ liệu thưa, mã hóa danh mục bằng FTRL, dùng XGBoost. Kiểm định chéo 3 phần cho MCC 0,227 ở ngưỡng 0,11. Bài báo phân biệt điểm public 0,21514 và kết quả cải tiến thêm đặc trưng thời gian ngoài phạm vi chính của bài báo đạt 0,40681 | DM26-12 giữ NaN cho LightGBM, chẩn đoán riêng nhóm thiếu F3850, lấy mẫu 1:1 sau chia thời gian và khóa 0,5. Không thể so MCC trực tiếp |
| [Statfactory](https://github.com/Statfactory/Kaggle_Bosch/blob/88df447ca0da806ffa305c6a1d75051e756338bb/scripts/create_magic_features.fsx), [Joost](https://github.com/joostgp/kaggle_bosch) | Ghép chuỗi, đặc trưng magic và lead/lag. Joost báo MCC 0,50888 trên bảng xếp hạng Kaggle | Tái lập ý tưởng chuỗi và sắp xếp trạm, kiểm tra hàng kế tiếp và biên khả dụng. Đầu vào gộp khác luồng sản xuất trực tuyến |
| [Liam Culligan](https://github.com/liamculligan/bosch-production-line-performance) | SortFeatures, StationPath, StationTime, MCC CV 5 phần 0,47767 và private 0,48726 | R3sort2 và R3neighbor kế thừa sắp xếp, chênh lệch và cảm biến lân cận. Nhóm tách riêng 25 biến hồi cứu để ablation |

[Danh mục nguồn và commit](results/modeling/kaggle_reproduction/reference_sources.csv) còn ghi [waringc](https://github.com/waringc/Kaggle-Bosch-Competition), [aakashveera](https://github.com/aakashveera/bosch-production-line-performance) và [admin-magix](https://github.com/admin-magix/bosch-production-line-performance) cho các nhánh R4–R6. Không nhận ý tưởng lead/lag, chuỗi và WoE là phát minh của nhóm.

Đóng góp của nhóm nằm ở việc tích hợp, chọn cột theo nhiều tiêu chí Fit, đối chiếu đầu vào trên các Id đã khóa, thử Past-only, đo độ nhạy và truy nguyên ca sai. Ưu điểm là có đối chứng cùng mẫu và phép kiểm tra thời điểm. Hạn chế là Holdout đã được xem, đầu vào Final liên kết xuyên tập, và Past-only phân biệt yếu ngoài nhóm có F3850. Không nguồn nào ở trên cho phép đối sánh cùng Id, tỷ lệ lớp, thời điểm dự đoán và cách chọn ngưỡng. **Không kết luận vượt paper hoặc Kaggle.**

## 7. Đối chiếu đề bài và hướng kiểm định

Đối chiếu mục DM26-12 trong `De_cuong_15_de_tai_Khai_pha_du_lieu_2026-2027.docx` (SHA-256 `e9676277aa5d3081dd3b198113b62f2dea1a13e944172406c9ffde08b13d5d7d`). Theo phạm vi đã chốt, chỉ kiểm tra 1:1. Yêu cầu giữ tỷ lệ thật trong đề gốc được ghi là ngoài phạm vi. Chưa thể xác nhận đạt trọn rubric gốc.

| Mục | Trạng thái | Đối chiếu |
|---|---|---|
| M1 | PARTIAL | Đọc Numeric theo khối 4.000 dòng, chia trước lấy mẫu, giữ toàn bộ lỗi trong mỗi tập đủ điều kiện. Chỉ chấm Test 1:1 |
| M2 | PARTIAL | Xác định 540/968 cột Numeric thiếu trên 95% ở Fit. Ba cảm biến History đều qua điều kiện. Dựng mặt nạ trạm để phân tích tuyến riêng, chưa áp chính sách này cho toàn bộ pipeline Final đã khóa |
| M3 | PASS | Hai đối chứng có sẵn trong mã kiểm toán, Isolation Forest và LOF novelty, chỉ fit 5.091 hàng tốt. Không dùng nhãn lỗi để chỉnh tham số. Năm biến kế thừa từ mô hình từng sàng lọc có giám sát, nên phần chọn biểu diễn vẫn chịu ảnh hưởng nhãn Fit |
| M4 | PASS | LightGBM cùng năm biến với đối chứng bất thường, trọng số nghịch tần suất bằng 1 trên hai lớp cân bằng |
| M5 | PARTIAL | Đủ ba ngân sách, PR-AUC, MCC trên Test 1:1. Không xác nhận cho tần suất lỗi nhà máy |
| M6 | PARTIAL | Đồ thị bốn mức ở chương 11 notebook. Giảm đồng thời hai lớp để giữ 1:1 nên không cô lập được tác động số nhãn lỗi |
| M7 | PASS | 20 điểm bất thường IF cao nhất, có nhãn thật, trạm, tuyến và độ lệch, xem bảng dưới |
| Mở rộng và hồ sơ | PARTIAL | Có chuỗi, đồ thị và ablation. Chưa xác minh bộ nộp PDF 7 chương, slide, nhật ký, liên kết các mốc và xác nhận đóng góp cá nhân |

### Đối chứng bổ sung trên cùng mẫu 1:1

Dùng trung vị của hàng tốt Fit để điền năm biến. IF và LOF chuẩn hóa theo hàng tốt Fit. IF gồm 100 cây, tối đa 4.096 mẫu mỗi cây, seed 42. LOF dùng 20 láng giềng. Cả hai xếp theo âm của score_samples, dùng ngưỡng mặc định lần lượt 0,5 và 1,5 để tính MCC. LightGBM phần này cũng nhận dữ liệu điền trung vị, khác Past-only chính giữ NaN. Điền trung vị có thể che mất việc không qua trạm. Hai đường IF và LOF trên biểu đồ ngân sách 1% trùng nhau ở 10 lỗi.

**Q1–Q2.** Trong 20 lượt, IF và LOF cùng tìm thấy 10 lỗi. LightGBM điền trung vị tìm thấy 13 ở cả bốn mức 509, 1.273, 2.546 và 5.091 lỗi Fit, mỗi mức kèm số hàng tốt bằng nhau. Đây là mức nhỏ nhất đã thử, không phải số nhãn tối thiểu cần thiết. Khi có nhãn, nên ưu tiên kiểm chứng thêm mô hình giám sát khả dụng theo thời gian. Khi thiếu nhãn, dùng điểm bất thường để gợi ý điều tra và thu nhãn, không tự động loại hàng.

**Q3.** Mỗi tuyến là tập chỉ số trạm S có ít nhất một phép đo Numeric. Không suy diễn trình tự đi qua trạm. Đây là mười tuyến nhiều hàng nhất trong mẫu, không xếp hạng lại theo nhãn. Tỷ lệ trong mẫu nhỏ có độ bất định lớn và không phải rủi ro vận hành.

| Tuyến | Trạm có đo | Lỗi / tổng | Tỷ lệ trong mẫu |
|---|---|---:|---:|
| 1 | 0, 1, 2, 4, 6, 8, 9, 29, 30, 33, 34, 35, 37 | 20 / 39 | 51,28% |
| 2 | 0, 1, 2, 5, 7, 8, 11, 29, 30, 33, 34, 36, 37 | 18 / 33 | 54,55% |
| 3 | 0, 1, 3, 4, 6, 8, 10, 29, 30, 33, 34, 36, 37 | 10 / 29 | 34,48% |
| 4 | 0, 1, 3, 5, 7, 8, 10, 29, 30, 33, 34, 36, 37 | 14 / 29 | 48,28% |
| 5 | 0, 1, 3, 5, 6, 8, 10, 29, 30, 33, 34, 35, 37 | 18 / 28 | 64,29% |
| 6 | 0, 1, 2, 4, 7, 8, 9, 29, 30, 33, 34, 35, 37 | 8 / 27 | 29,63% |
| 7 | 0, 1, 2, 4, 6, 8, 11, 29, 30, 33, 34, 35, 37 | 7 / 26 | 26,92% |
| 8 | 0, 1, 2, 5, 6, 8, 9, 29, 30, 33, 34, 35, 37 | 16 / 26 | 61,54% |
| 9 | 0, 1, 2, 4, 7, 8, 9, 29, 30, 33, 34, 36, 37 | 10 / 26 | 38,46% |
| 10 | 0, 1, 2, 4, 6, 8, 11, 29, 30, 33, 34, 36, 37 | 7 / 25 | 28,00% |

**Q4.** Một điểm cách xa phân bố hàng tốt có thể do tuyến hiếm hoặc thay đổi nền cảm biến. Một lỗi vẫn có thể mang giá trị thường gặp hoặc không được đo ở S33. Trong 20 trường hợp IF dưới đây, 10 hàng tốt và 10 hàng lỗi. Cột cuối ghi biến có độ lệch chuẩn hóa lớn nhất so với hàng tốt Fit, là dấu hiệu mô tả, không phải lời giải thích nhân quả của IF. F38xx/w là trung bình trượt S33. Trường `anomalies` giữ cả mặt nạ tuyến và cờ thiếu F3850.

| Id | Nhãn | Điểm IF | Trạm có đo | Độ lệch lớn nhất |
|---:|---|---:|---|---|
| 237390 | Tốt | 0,6756 | 12, 13, 15, 16, 18, 20, 21, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,66 |
| 438334 | Lỗi | 0,6703 | 12, 13, 14, 17, 18, 20, 23, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,62 |
| 157435 | Lỗi | 0,6622 | 12, 13, 14, 17, 19, 20, 21, 27, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,60 |
| 219764 | Lỗi | 0,6622 | 12, 13, 14, 17, 19, 20, 23, 27, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,60 |
| 230790 | Lỗi | 0,6622 | 12, 13, 15, 16, 18, 20, 22, 27, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,60 |
| 869443 | Lỗi | 0,6622 | 12, 13, 14, 16, 19, 20, 22, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,60 |
| 869444 | Lỗi | 0,6622 | 12, 13, 14, 16, 19, 20, 22, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,60 |
| 885277 | Tốt | 0,6602 | 12, 13, 14, 16, 19, 20, 21, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,55 |
| 1852874 | Tốt | 0,6547 | 12, 13, 14, 16, 18, 20, 23, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,38 |
| 1998621 | Lỗi | 0,6547 | 12, 13, 15, 16, 19, 20, 23, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,38 |
| 1448793 | Tốt | 0,6536 | 12, 13, 14, 17, 18, 20, 23, 29, 30, 32, 33, 34, 36, 37 | F3857/w1 · z = -3,34 |
| 1555556 | Lỗi | 0,6415 | 0, 1, 3, 5, 7, 8, 11, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,22 |
| 875361 | Tốt | 0,6360 | 0, 1, 3, 5, 6, 8, 10, 26, 29, 30, 33, 34, 35, 37 | F3855/w1 · z = 2,78 |
| 881756 | Tốt | 0,6358 | 0, 1, 2, 5, 6, 8, 10, 26, 29, 30, 33, 34, 36, 37 | F3855/w1 · z = 2,91 |
| 1550086 | Tốt | 0,6347 | 0, 1, 3, 5, 6, 8, 9, 29, 30, 33, 34, 36, 37 | F3855/w1 · z = 2,88 |
| 2238964 | Tốt | 0,6329 | 0, 1, 2, 5, 6, 8, 10, 29, 30, 33, 34, 35, 37 | F3857/w1 · z = -3,15 |
| 1285179 | Tốt | 0,6324 | 0, 1, 3, 5, 6, 8, 9, 29, 30, 33, 34, 35, 37 | F3855/w1 · z = 2,85 |
| 634906 | Lỗi | 0,6320 | 0, 1, 3, 4, 6, 8, 11, 29, 30, 33, 34, 36, 37 | F3855/w1 · z = 2,70 |
| 2248026 | Lỗi | 0,6303 | 0, 1, 2, 5, 6, 8, 9, 29, 30, 33, 34, 36, 37 | F3857/w1 · z = -3,13 |
| 236077 | Tốt | 0,6277 | 0, 1, 3, 5, 6, 8, 11, 29, 30, 33, 34, 35, 37 | F3855/w1 · z = 2,86 |

### Kiểm định độc lập

Giữ nguyên Test 1:1 đã báo cáo. Chưa có nhãn chính thức Kaggle hoặc lô mới độc lập. Muốn xác nhận khả năng triển khai, đăng ký trước hàm tạo biến, thời điểm chấm, mô hình, ngưỡng và quy tắc lấy mẫu. Thu lô sản xuất sau giai đoạn hiện có, ghi thời điểm nhận từng phép đo và QA. Lưu dự đoán trước khi nhận nhãn. Sau đó dùng bộ chọn 1:1 đã đăng ký để chấm một lần. Chia lại Holdout đã xem không tạo bằng chứng độc lập.

## 8. Tái lập, kiểm thử và phân công

Từ gốc dự án trong môi trường dm12, chuẩn bị train_numeric, train_date, test_numeric và test_date dạng CSV trong `data/raw`. Hai tệp test là nguồn đo cho Final. Past-only không sử dụng chúng. Dùng thư mục phát lại khác để giữ nguyên bộ số liệu đã công bố.

```powershell
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "2"
python src/acceptance.py --audit-raw --out results/acceptance/replay_1_1
if ($LASTEXITCODE -ne 0) { throw "Audit failed" }
python src/acceptance.py --audit-run --out results/acceptance/replay_1_1
python -m pytest tests -q -p no:cacheprovider
```

- Bốn CSV đã đọc lại đủ 1.183.747 và 1.183.748 hàng trên mỗi cặp nguồn. Bốn bản chiếu Parquet mới khớp mã băm với bộ đã dùng để kiểm tra. Giá trị 30 cột khớp với bản lưu trong 10⁻⁷, kể cả vị trí NaN. Điểm Validation và Test khớp trong 10⁻¹². Mã băm mô hình Windows là `16bbac80f9b56148ec1abc80f4b6e15d202b7d1a599951263c17a352c2a9df3d`. Bản LF của Git có mã `6ecc17360097b24a525ce774a9cca033e7f787438a8d4a4be6f2bdb18cfa06d4`.
- Đã thử lại với mô hình LF và mã V4/V5 trong Git, chỉ dùng bản chiếu mới, tệp đối chiếu CSV/JSON và mã băm đã lưu, không dùng Parquet cũ. Toàn bộ chỉ số, ca sai và SHAP khớp. Thời gian và RAM phụ thuộc lần chạy. Tập tin `projection.parquet` không đưa lên Git. Notebook có thể dùng bản chiếu sau bước audit khi thiếu tệp cũ.
- Notebook chính chạy 89/89 ô mã. Đây là phát lại phân tích từ các kết quả và tệp nguồn cần thiết, không dựng lại toàn bộ 2.875 ứng viên hoặc quá trình thử 22 cấu hình.
- **40 kiểm thử đạt, 1 thất bại.** Mã băm V4 do [V5 lưu](results/modeling/v5_history_1_1/stack.json) bắt đầu bằng `c16894bd`, khác [bản V4 hiện tại](results/modeling/v4_history_1_1/00_summary.json) bắt đầu bằng `a04fe9c4`. Tệp V4 được ghi muộn hơn V5 theo thời gian sửa trên máy. Tách kiểm tra nguồn gốc thành một test độc lập, vẫn giữ nguyên điều kiện khớp. Tám kiểm thử chức năng liên quan đều chạy qua. Không ghi lại mã băm cũ để hợp thức hóa. Cần manifest V4 đúng thời điểm chạy V5 để xác minh lịch sử.
- Code huấn luyện đối chứng chỉ chạy sau khi kiểm tra nguồn, hàng, cột, mốc thời gian và mã băm. Kết quả Past-only là thí nghiệm, chưa có xác nhận triển khai. Không dùng điểm Test để thay đổi đặc trưng hay ngưỡng.

| Thành viên | Trách nhiệm đề xuất | Minh chứng cần đối soát |
|---|---|---|
| Trần Anh Hải | Chia tập, tái tạo liên sản phẩm và History, kiểm tra rò rỉ, LightGBM, ablation, seed và tích hợp Git | `src/acceptance.py`, checks, cấu hình và ma trận |
| Lê Trung Hiếu | EDA, thiếu dữ liệu và lộ trình, IF/LOF, ngân sách, phân tích F3850 và sai số, trực quan hóa | Notebook, nhóm ca sai, bảng tuyến và 20 bất thường |
| Cả hai | Kiểm tra chéo công thức, bảo vệ lựa chọn, xác minh nguồn và nội dung nộp | Nhật ký và xác nhận của từng thành viên |

Phân công trên dựa vào README và yêu cầu cho nhóm hai người. Chưa có đủ bằng chứng để xác nhận đóng góp cá nhân thực tế. Nhóm cần đối chiếu nhật ký trước khi ký. Đã dùng OpenAI Codex hỗ trợ rà mã, sửa kiểm thử, chạy thí nghiệm, đối chiếu tài liệu và biên tập báo cáo. Số liệu lấy từ kết quả thực thi và tài liệu gốc.
