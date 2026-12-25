# DM26-12 · Tiến độ và nghiệm thu

[Trang chính](README.md) · [Đối chiếu M1–M7](#nghiem-thu) · [Kiểm thử và notebook](#kiem-thu) · [Giới hạn](#gioi-han)

## 1. Tổng quan tiến độ

Đã có kết quả thực nghiệm cho **M1–M7 và Apriori**. Nghiệm thu kỹ thuật xác nhận những bước đã chạy và bằng chứng lưu kèm. Điểm theo rubric của giảng viên và khả năng triển khai tại nhà máy vẫn cần xác minh.

| Giai đoạn | Câu hỏi cần trả lời | Kết quả bàn giao |
| --- | --- | --- |
| [Tuần 1](#tuan-1) | Có thể đánh giá công bằng khi lỗi rất hiếm không? | Dữ liệu phân tầng, kiểm tra mã và khảo sát độ thiếu |
| [Tuần 2](#tuan-2) | Hàng khác thường có phải hàng lỗi? | Mốc ngẫu nhiên, IF, LOF và hai phiên bản tiền xử lý |
| [Tuần 3](#tuan-3) | Thêm nhãn lỗi và lượt kiểm giúp được bao nhiêu? | Rừng phân lớp, bốn mức nhãn, ba ngân sách |
| [Tuần 4](#tuan-4) | Nên điều tra hồ sơ và tổ hợp trạm nào? | 20 hồ sơ, 15 luật, báo cáo và vấn đáp |

<a id="tuan-1"></a>
## 2. Tuần 1 – Khảo sát dữ liệu và EDA

**Nghiệm thu ngày 14/12/2026.** Tệp số có nhãn chiếm 2.139.901.506 byte, gồm 970 cột. `Id` nằm trong khoảng 4–2.367.495, `Response` bằng 0 nếu đạt và 1 nếu lỗi. Có 968 phép đo `float32`. Trong tên `Lx_Sy_Fz`, L là dây chuyền, S là trạm, F là phép đo ẩn danh.

| Tập | Đạt | Lỗi | Mục đích |
| --- | ---: | ---: | --- |
| CSV gốc | 1.176.868 | 6.879 | Nguồn của cả ba tập |
| Train ban đầu (60%) | 706.121 | 4.127 | Phân tầng theo nhãn, hạt giống 42 |
| Train sau lấy mẫu | 70.612 | 4.127 | Giữ khoảng 10% hàng đạt và mọi lỗi của Train |
| Validation (20%) | 235.374 | 1.376 | Chọn tham số ở tỷ lệ lỗi tự nhiên |
| Test (20%) | 235.373 | 1.376 | Đánh giá sau khi khóa cấu hình |

[Kiểm tra ba tệp Parquet](results/study/audit/audit.json) đã đối chiếu từng mã, nhãn, cách chia và lược đồ Arrow với CSV. Không có mã trùng hay giao tập. Có 25.458 dòng lặp dấu vân tay 64 bit của hồ sơ đo. Đây là dấu hiệu cần rà soát, chưa đủ để gộp hai sản phẩm khác mã.

- [Phân bố nhãn](results/figures/labels.png) và [so sánh các tập](results/figures/split_rates.png) cho thấy tỷ lệ lỗi từ 0,581% tăng lên 5,522% trên Train lấy mẫu. Tính hiệu quả ở tỷ lệ tự nhiên để tránh đánh giá quá cao tỷ lệ đúng trong hàng chờ.
- [Độ thiếu toàn tệp](results/figures/missing.png) có trung vị 95,33%, không cột nào trống hoàn toàn. Cột `L1_S25_F2181` thiếu 99,89%. Trên [Train lấy mẫu](results/study/figures/captions.json), trung vị là 95,44%. Bộ lọc cuối kỳ được học riêng trên Train đạt.
- [Trạm S37](results/figures/stations.png) có độ phủ cao nhất, 94,65%. [Dây chuyền L1](results/figures/lines.png) có 513 cột. Một sản phẩm có thể được ghi ở nhiều trạm. Số cột đo không biểu thị sản lượng.
- Phân tích quyết định phương pháp dựa trên [thống kê Train và ngoại lệ theo khoảng tứ phân vị](results/study/mining/descriptive.csv), [tương quan](results/study/mining/correlation.csv) và [số cặp cùng đo](results/study/mining/coobserved.csv). Đánh dấu ngoại lệ để xác minh, tránh xóa tín hiệu lỗi hiếm.

<a id="tuan-2"></a>
## 3. Tuần 2 – Tiền xử lý và phát hiện bất thường

**Nghiệm thu ban đầu ngày 14/12/2026.** Mặt nạ hiện diện lấy từ 968 cột gốc trước khi điền. Loại 492 cột thiếu trên 95%, giữ cột đúng ngưỡng. Loại mã và nhãn khỏi đầu vào. Sáu biến tổng hợp gồm số trạm, số dây chuyền, số đo, số ô thiếu, tỷ lệ thiếu và tần suất tập trạm. Tuyến mới nhận tần suất 0.

| Phiên bản | Học bộ biến đổi | Đầu vào | Mẫu tuyến | Lỗi Test ở 1% theo thứ tự ngẫu nhiên / IF / LOF |
| --- | --- | --- | ---: | ---: |
| [Tuần 2 ban đầu](results/metrics/preprocessing.json) | Trung bình trên 74.739 hàng Train | 476 phép đo + 50 cờ trạm + 6 biến = **532** | 2.482 | [15 / 12 / 11](results/tables/test.csv) |
| [Cuối kỳ](results/study/prepare/schema.csv) | Trung vị trên 70.612 hàng đạt | Thêm 4 cờ dây chuyền = **536** | 2.289 | [15 / 20 / 12](results/study/final/budgets.csv) |

**Q1.** Cùng 2.367 lượt, cả hai bộ phát hiện bất thường ban đầu đều thua lần xếp ngẫu nhiên. Bản cuối kỳ, IF tìm thêm 5 lỗi so với ngẫu nhiên, LOF ít hơn 3. Kỳ vọng ngẫu nhiên là 13,76 lỗi. Chênh lệch vài sản phẩm trên một lần chia chưa chứng minh ưu thế ổn định hoặc tác dụng riêng của cờ chuyền.

[IF](notebooks/05_isolation_forest.ipynb) học từ 16.384 hàng đạt, 64 cây, chọn 512 trong hai cỡ mẫu 128 và 512. [LOF](notebooks/06_lof.ipynb) dùng 2.048 hàng đạt, chuẩn hóa, chiếu PCA xuống 8 chiều và bật `novelty=True` để chấm mẫu mới. Chọn 35 trong hai mức 15 và 35 láng giềng. Hai mô hình học trên hàng đạt nhưng **dùng nhãn Validation khi chọn tham số**, ưu tiên số lỗi ở 1%, hòa thì so AP. [Giải thích lựa chọn, số liệu hai đợt và kịch bản 5 phút](reports/week2/BAO_CAO_VAN_DAP_TUAN_2.md).

<a id="tuan-3"></a>
## 4. Tuần 3 – Phân lớp và đánh giá mô hình

[Random Forest có trọng số](notebooks/08_random_forest.ipynb) dùng cùng 536 biến. Tại mức 10% nhãn, cấu hình 48 cây, sâu tối đa 10, tối thiểu 6 mẫu mỗi lá, trọng số `balanced` tìm 205 lỗi Validation. Cấu hình 72 cây, sâu 16, lá tối thiểu 3, `balanced_subsample` tìm 143 lỗi. AP học/xác thực tương ứng 0,689/0,060 và 0,973/0,035. Chênh lệch gợi ý quá khớp, đồng thời chịu ảnh hưởng của tỷ lệ lớp. [Chín lần thử](results/study/models/trials.csv) · [Cấu hình chốt trước Test](results/study/models/lock.json).

**Q2.** Cố định cấu hình chọn ở 10%, giữ nguyên 70.612 hàng đạt và dùng các tập lỗi lồng nhau theo hạt giống 42. Loại khỏi lần học các lỗi chưa chọn. 1.376 nhãn lỗi xác thực nằm ngoài ngân sách nhãn huấn luyện.

| Nhãn lỗi Train | Số nhãn | Lỗi Test ở 1% | Tỷ lệ đúng | Độ bao phủ | PR-AUC | MCC | Học (giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 412 | 238 | 10,05% | 17,30% | 0,0604 | 0,1252 | 10,17 |
| 25% | 1.031 | 299 | 12,63% | 21,73% | 0,0765 | 0,1593 | 13,30 |
| 50% | 2.063 | 314 | 13,27% | 22,82% | 0,0800 | 0,1677 | 20,22 |
| 100% | 4.127 | 320 | 13,52% | 23,26% | 0,0821 | 0,1710 | 12,24 |

**412 nhãn** là mức thấp nhất đã thử vượt IF và LOF. Ba lần tăng nhãn thu thêm 61, 15 và 6 lỗi. [Độ nhạy trên Validation](results/study/sensitivity/README.md) khi đổi hạt giống chọn nhãn 42, 43, 44 lần lượt cho 190–223, 267–282 và 283–295 lỗi. Mức 100% chỉ đo một lần, 291 lỗi. [Số liệu theo lần](results/study/sensitivity/validation_seeds.csv) · [Đường cong học tập](results/study/figures/labels.png).

### Ảnh hưởng của ngân sách kiểm tra

| Số lỗi tìm thấy trên Test | 0,5% · 1.183 lượt | 1% · 2.367 lượt | 2% · 4.734 lượt |
| --- | ---: | ---: | ---: |
| Ngẫu nhiên | 6 | 15 | 29 |
| IF | 6 | 20 | 28 |
| LOF | 4 | 12 | 28 |
| RF 10% | 203 | 238 | 275 |
| RF 25% | 258 | 299 | 339 |
| RF 50% | 253 | 314 | 350 |
| RF 100% | 252 | 320 | 353 |

RF đủ nhãn thu thêm 68 lỗi trong 1.184 lượt bổ sung đầu tiên, rồi thêm 33 lỗi trong 2.367 lượt tiếp theo. Tỷ lệ đúng biên giảm từ 5,74% xuống 1,39%. Ở 0,5%, RF 25% đứng đầu với MCC 0,1979. Không dùng kết quả này để chọn lại tham số.

Xếp điểm giảm dần, đảo dấu điểm bình thường của IF và LOF, giữ thứ tự dòng khi hòa. Số lượt là phần nguyên của quy mô tập nhân ngân sách. Tỷ lệ đúng chia số lỗi tìm thấy cho số lượt kiểm, độ bao phủ chia cho tổng lỗi. Độ nâng so tỷ lệ đúng với tỷ lệ nền. MCC dùng ma trận quyết định tại từng ngân sách. AP cộng tỷ lệ đúng theo bước tăng độ bao phủ, PR-AUC dùng hình thang. ROC-AUC mô tả thứ hạng trên toàn dải. [Validation](results/study/models/validation.csv) · [21 dòng Test, gồm báo giả, bỏ sót, thời gian](results/study/final/budgets.csv) · [Đường PR](results/study/figures/pr.png).

<a id="tuan-4"></a>
## 5. Tuần 4 – Khai phá tri thức và hoàn thiện báo cáo

**Q3. Trạm và tuyến nào đáng điều tra?** Cờ `L3_S32` đứng đầu về [độ quan trọng Gini](results/study/models/importance.csv) với 0,0732. Tỷ lệ lỗi tại đây là 31,05% trên Train lấy mẫu và [227/4.880, tương đương 4,65% trên Validation](results/study/mining/validation_stations.csv). Nền xác thực là 0,581%. Cần đối chiếu loại sản phẩm và lô trước khi quy trách nhiệm cho trạm.

Apriori xét 1–3 trạm cùng có phép đo với hậu đề sản phẩm lỗi. Ở [ngưỡng hỗ trợ](results/study/mining/support_grid.csv) 0,1%, 0,2%, 0,5%, có 2.701, 1.973, 995 tập ứng viên. Sau khi yêu cầu ít nhất 100 sản phẩm khớp, độ nâng trên 1 và độ tin cậy cải thiện hơn 0,2 điểm phần trăm so với nền và các tiền đề con, còn 57, 21, 6 luật. Chọn [15 luật trên Train](results/study/mining/rules.csv) rồi kiểm chứng trên Validation.

| Tổ hợp trạm | Lỗi / sản phẩm khớp trên Validation | Tỷ lệ lỗi | Độ nâng |
| --- | ---: | ---: | ---: |
| L1_S24 + L3_S32 + L3_S36 | 27/346 | 7,80% | 13,43 |
| L1_S24 + L2_S26 + L3_S32 | 50/518 | 9,65% | 16,61 |

Luật đầu dẫn theo độ nâng Train nhưng chỉ có 87 lỗi trên 74.739 sản phẩm. Độ nâng lớn vẫn có thể đi cùng độ bao phủ thấp. Không cộng số lỗi giữa các luật vì chúng có thể khớp cùng một mã.

**Q4. Vì sao bất thường và lỗi có thể khác nhau?** [20 hồ sơ sau đánh giá IF](results/study/final/cases.csv) gồm năm vị trí cách đều theo hạng trong mỗi nhóm. Mỗi hồ sơ có mã, nhãn, quyết định, điểm, hạng, tuyến, dữ liệu thiếu và phép đo nổi bật.

| Nhóm | Khoảng hạng | Ví dụ |
| --- | ---: | --- |
| TP · Bắt đúng lỗi | 555–2.367 | 601871 có hai phép đo tại S30 lệch mạnh so với trung vị |
| FP · Gọi kiểm hàng đạt | 1–2.366 | 2169985 đứng đầu, có dữ liệu ở cả bốn chuyền nhưng vẫn đạt |
| FN · Bỏ sót lỗi | 2.537–236.740 | 608285 có lỗi dù gần cuối bảng |
| TN · Bỏ qua đúng hàng đạt | 2.368–236.749 | 1064847 đứng cuối, dùng làm đối chứng |

Tuyến hiếm có thể hợp lệ và lỗi thật có thể ít biểu hiện trong phép đo. Đây là giả thuyết cần kiểm tra bằng phiếu lỗi và nhật ký lô. Mẫu minh họa chọn theo nhóm không đại diện tỷ lệ lỗi toàn xưởng.

**Hồ sơ bàn giao.** [PDF](reports/final/ban_nop/Bao_cao.pdf) và [Word](reports/final/ban_nop/Bao_cao.docx) gồm 7 chương, 20 trang A4, nội dung chính trang 4–19 và khai báo AI. Bản Word có 7 bảng, Times New Roman 13, giãn dòng 1,3. [12 slide có ghi chú](reports/final/ban_nop/Thuyet_trinh.pptx) · [60 câu vấn đáp](reports/final/VAN_DAP.md) · [Dấu vân tay gói nộp](reports/final/ban_nop/manifest.json).

<a id="nghiem-thu"></a>
## 6. Nghiệm thu M1–M7

Các trạng thái dưới đây thuộc đợt nghiệm thu thực nghiệm đã lưu. Mỗi dòng dẫn đến bằng chứng riêng.

| Mốc | Trạng thái | Bằng chứng |
| --- | --- | --- |
| M1 · Chia và lấy mẫu | PASS | [Đối chiếu mã, nhãn, số dòng](results/study/audit/audit.json) |
| M2 · Lọc và tạo biến | PASS | [Danh sách 536 biến](results/study/prepare/features.csv), [trước](results/study/prepare/before.csv) và [sau điền](results/study/prepare/after.csv) |
| M3 · IF và LOF | PASS | [Thử tham số trên Validation](results/study/models/trials.csv) |
| M4 · RF có trọng số | PASS | [Cấu hình khóa](results/study/models/lock.json) |
| M5 · So ba ngân sách | PASS | [Kết quả Test](results/study/final/budgets.csv) và [biểu đồ](results/study/figures/budgets.png) |
| M6 · Ngân sách nhãn | PASS | [Bốn mức nhãn](notebooks/09_label_budget.ipynb) |
| M7 · Hồ sơ bất thường | PASS | [Phân tích theo nhóm](notebooks/10_cases.ipynb) |
| Mở rộng · Apriori | PASS | [Luật và kiểm chứng](notebooks/11_rules.ipynb) |

<a id="kiem-thu"></a>
## 7. Kết quả kiểm thử và notebook

**Mốc nghiệm thu đã lưu, Python 3.11.18 trong Conda dm12.** Tuần 1 đạt 8/8 kiểm thử trong 5,08 giây. Tuần 2 đạt 12/12 trong 10,96 giây, gồm ngưỡng 95%, tuyến chưa gặp, tách mã và nhãn, lưu và nạp lại bộ xử lý. Tuần 4 đạt 16/16. Lần kiểm tra tích hợp 10.500 dòng nhân tạo hoàn tất trong 32,0 giây. Lần dùng lại điểm Test và xuất gói nộp mất 105,3 giây. Các thời gian phụ thuộc máy.

**Bộ notebook tại thời điểm nghiệm thu.** Mỗi cuốn dùng nhân mới, xóa đầu ra cũ, kiểm tra bảng HTML, ảnh PNG và nhận xét động. Thời gian 117,7 giây. Đã so 64 dấu vân tay trước và sau chạy, kiểm chứng độc lập 42 dòng Validation và Test từ điểm lưu sẵn. Bảng dưới ghi số liệu lịch sử từ [bản ghi thực thi](results/study/notebooks_manifest.json). [Bản chụp khi xuất báo cáo](results/study/notebooks_at_publication.json) được lưu riêng.

| Notebook theo thứ tự thực thi | Ô | Markdown | Bảng | Hình | Nhận xét động | Câu hỏi | Thực thi | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [01_load_data.ipynb](notebooks/01_load_data.ipynb) | 18 | 13 | 2 | 1 | 3 | 15 | PASS | 0 |
| [01_week1_bosch.ipynb](notebooks/01_week1_bosch.ipynb) | 39 | 27 | 3 | 7 | 10 | 15 | PASS | 0 |
| [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | 21 | 15 | 3 | 1 | 4 | 15 | PASS | 0 |
| [03_feature_engineering.ipynb](notebooks/03_feature_engineering.ipynb) | 21 | 15 | 3 | 1 | 4 | 15 | PASS | 0 |
| [04_baseline.ipynb](notebooks/04_baseline.ipynb) | 15 | 11 | 1 | 1 | 2 | 15 | PASS | 0 |
| [05_isolation_forest.ipynb](notebooks/05_isolation_forest.ipynb) | 22 | 16 | 3 | 1 | 4 | 15 | PASS | 0 |
| [06_lof.ipynb](notebooks/06_lof.ipynb) | 25 | 18 | 4 | 1 | 5 | 15 | PASS | 0 |
| [08_random_forest.ipynb](notebooks/08_random_forest.ipynb) | 22 | 16 | 3 | 1 | 4 | 15 | PASS | 0 |
| [09_label_budget.ipynb](notebooks/09_label_budget.ipynb) | 19 | 14 | 2 | 1 | 3 | 15 | PASS | 0 |
| [07_evaluation.ipynb](notebooks/07_evaluation.ipynb) | 27 | 19 | 4 | 2 | 6 | 15 | PASS | 0 |
| [10_cases.ipynb](notebooks/10_cases.ipynb) | 24 | 17 | 4 | 1 | 5 | 15 | PASS | 0 |
| [11_rules.ipynb](notebooks/11_rules.ipynb) | 18 | 13 | 2 | 1 | 3 | 15 | PASS | 0 |
| **Tổng 12 notebook** | 271 | 194 | 34 | 19 | 53 | 180 | PASS | 0 |

**Bộ cục bộ.** Cả 12 notebook trong bảng khớp SHA-256 của bản ghi thực thi. Đây là kết quả đối chiếu tệp, không phải một lần chạy lại trên dữ liệu Bosch.

<details>
<summary>Điều kiện tái lập, tài nguyên và thời gian tham khảo</summary>

- Cần Python 3.11, RAM 8 GB và khoảng 10 GB trống. Tệp CSV hoặc ZIP của cuộc thi đặt trong `data/raw/`. Nếu xuất PDF, dùng Times New Roman trên Windows hoặc đặt `BOSCH_FONTS` trỏ đến thư mục có `times.ttf` và `timesbd.ttf` hợp lệ.
- Lượt quét đầu 46,69 giây. Toàn bộ hai lượt quét, ghi và kiểm tra mất 329,50 giây cho 237 khối, tối đa 5.000 dòng và 18,51 MiB mỗi bảng. Bộ nhớ tiến trình quan sát ở tuần 1 ít nhất 490 MiB. Đỉnh ở bước Test khoảng 1.211 MiB.
- Thời gian tham khảo từ CSV là 12–20 phút. Đối chiếu dữ liệu 41,8 giây, tạo biến 45,5, huấn luyện 135,5, khai phá 65,4, độ nhạy 109,1, đánh giá 46,1 và vẽ hình 6,8 giây.
- [Hướng dẫn chạy](README.md). Dùng một tên mới với `--run` vì bản tải từ Git thiếu dữ liệu lớn. Giữ cùng tên khi chạy `--final` sau khi khóa tham số. Nếu đầu vào đã đổi, dừng để đối chiếu SHA-256. Không thay bản ghi để ép dùng lại kết quả.
- Muốn xem kết quả, mở trực tiếp notebook đã lưu. Với đầy đủ tệp cục bộ, có thể chọn nhân dm12 và khởi động lại để chạy tất cả các ô. Lệnh `python -m src.notebook_review` xuất lại notebook, bản ghi và biên bản Markdown tự sinh tại gốc. Chỉ dùng trong bản làm việc riêng khi chủ đích tái xuất. Biên bản tự sinh không thuộc bộ tài liệu bàn giao.

</details>

<a id="gioi-han"></a>
## 8. Hạn chế và các hạng mục chưa xác minh

- **NOT VERIFIED · TC1–TC8.** Chưa có mô tả và trọng số chính thức của từng tiêu chí. Chưa thể quy đổi các mốc kỹ thuật thành điểm.
- **BLOCKED · Xác nhận cá nhân.** Danh sách nhóm, giảng viên, chữ ký, nhật ký và tỷ lệ đóng góp trong hồ sơ nộp cần người có trách nhiệm xác nhận.
- Test nội bộ là tập giữ lại lịch sử tuần 2. Chia ngẫu nhiên không kiểm chứng thay đổi theo thời gian, nhà máy hay rò rỉ giữa các hồ sơ gần giống nhau. Ba hạt giống chỉ đo độ nhạy với tập lỗi được chọn.
- Dữ liệu ẩn danh thiếu đơn vị vật lý, thứ tự trạm và nguyên nhân lỗi. Vắng số đo chưa chứng minh sản phẩm bỏ qua trạm. Tầm quan trọng và luật kết hợp không xác lập nhân quả.
- Chưa đo độ trễ, thông lượng, chi phí kiểm hay tổn thất do bỏ lọt tại nhà máy. Cần xác nhận trên lô độc lập và duy trì kiểm tra ngẫu nhiên ngoài hàng chờ trước khi quyết định ngân sách.

<details>
<summary>Tài liệu phương pháp</summary>

1. Liu, Ting & Zhou (2008). *Isolation Forest*. IEEE ICDM, 413–422.
2. Breunig và cộng sự (2000). *LOF: Identifying Density-Based Local Outliers*. ACM SIGMOD, 93–104.
3. Breiman (2001). *Random Forests*. Machine Learning 45, 5–32.
4. Agrawal & Srikant (1994). *Fast Algorithms for Mining Association Rules*. VLDB, 487–499.

</details>
