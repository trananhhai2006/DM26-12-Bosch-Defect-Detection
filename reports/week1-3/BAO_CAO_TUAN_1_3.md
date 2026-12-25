# BÁO CÁO CHI TIẾT TUẦN 1–3

## DM26-12 — Phát hiện sản phẩm lỗi trên dây chuyền sản xuất: so sánh phát hiện bất thường không giám sát và phân lớp có giám sát

**Tài liệu:** Giải trình triển khai, kết quả thực nghiệm và đối chiếu đề cương cho Tuần 1–3  
**Dữ liệu:** Bosch Production Line Performance — `train_numeric.csv` (1.183.747 sản phẩm)  
**Nguồn kết quả chuẩn:** `results/study/*` (bản cuối kỳ đã khóa); bảng Test chính thức là `results/study/final/budgets.csv`  
**Phạm vi:** Tài liệu bổ trợ, tổng hợp lại công việc Tuần 1–3; **không** sửa đổi `reports/final/ban_nop/`, **không** huấn luyện lại và **không** dùng Test để chọn tham số.

> **Quy ước quan trọng về nguồn số liệu.** Các số liệu không ghi chú “lịch sử” trong báo cáo này được lấy từ kết quả cuối kỳ đã khóa trong `results/study/`: `prepare/`, `models/`, `final/`, `mining/`, `sensitivity/`, `figures/`, `audit/`. Kết quả của vòng Tuần 2 ban đầu (xử lý bằng trung bình, 532 biến) chỉ được trình bày trong một mục riêng có nhãn **“lịch sử”** để giải thích sự tiến hóa của quy trình; các số đó không được trộn vào bảng so sánh cuối kỳ. Mọi đường dẫn tệp tính từ thư mục gốc của repo.

---

## 0. Tóm tắt điều hành và cách đọc báo cáo

### 0.1. Tóm tắt mười điểm chính

1. **Dữ liệu:** `train_numeric.csv` có 2.139.901.506 byte, 1.183.747 dòng, 970 cột: `Id` (int64), `Response` (Int8) và 968 phép đo cảm biến (float32) thuộc 50 trạm trên 4 dây chuyền. Có 6.879 sản phẩm lỗi, tỷ lệ nền **0,581%**.
2. **Tuần 1:** đọc CSV hai lượt theo khối 5.000 dòng (237 khối; khối lớn nhất 19.410.132 byte ≈ 18,51 MiB), chia phân tầng 60/20/20 trước khi lấy mẫu, giữ 10% sản phẩm đạt của Train. Kết quả: Train lấy mẫu 74.739 dòng (70.612 đạt + 4.127 lỗi, tỷ lệ lỗi 5,522%), Validation 236.750 dòng, Test 236.749 dòng; Validation và Test giữ nguyên tỷ lệ lỗi thật ≈ 0,581%. Xuất Parquet Snappy 237 row group mỗi tệp; đối chiếu 0 ID trùng, 0 ID giao cắt.
3. **Cấu trúc và chất lượng dữ liệu:** không có cột nào quan sát đủ 100%; trung vị độ thiếu của 970 cột là 95,33%; 492/968 cột cảm biến thiếu hơn 95% và 227 cột thiếu hơn 99%. Có 25.458 dòng (phần dôi ra) trùng dấu vân tay 64-bit trên các cột cảm biến dù ID không trùng. Các phân phối số phép đo, số trạm, độ thiếu giữa nhóm đạt và nhóm lỗi chồng lấn mạnh nên không thể tách lớp bằng một ngưỡng đơn biến.
4. **Tuần 2 — xử lý cuối kỳ:** bộ biến đổi `MedianRoute` chỉ học trên 70.612 sản phẩm đạt của Train: giữ 476/968 cảm biến quan sát được ở ít nhất 5% sản phẩm đạt, điền thiếu bằng trung vị của tập đạt, tạo 50 cờ trạm, 4 cờ dây chuyền, 5 chỉ số tóm tắt và `route_frequency` từ 2.289 mẫu trạm; tổng **536 đặc trưng**.
5. **Phát hiện bất thường:** Isolation Forest (`n_estimators=64`, `max_samples=512`) học từ 16.384 sản phẩm đạt; LOF (`k=35`, PCA 8 chiều) học từ 2.048 sản phẩm đạt. **Quan trọng:** tham số của IF và LOF được chọn trên Validation có sử dụng nhãn lỗi ở ngân sách 1% (IF hòa số lỗi rồi phá hòa bằng AP; LOF ưu tiên số lỗi/precision). Đây là chọn mô hình/dò tham số trên Validation, không phải huấn luyện có giám sát, nhưng phải công khai khi trình bày.
6. **Kết quả cuối kỳ trên Test ở ngân sách 1% (2.367 sản phẩm được gọi kiểm tra):** ngẫu nhiên bắt 15 lỗi; IF bắt 20 lỗi (precision 0,845%, recall 1,453%, MCC 0,003487, AP 0,006451); LOF bắt 12 lỗi (precision 0,507%, recall 0,872%, MCC −0,000981, AP 0,007815). Cả hai bộ phát hiện bất thường chỉ hơn ngẫu nhiên rất ít và chưa đủ tin cậy để tự động loại hàng.
7. **Phân lớp Tuần 3:** Random Forest 48 cây, độ sâu tối đa 10, tối thiểu 6 mẫu mỗi lá, `class_weight="balanced"` được chọn ở mức 10% nhãn (412 lỗi). Trên Test tại 1%: RF10 bắt 238 lỗi, RF25 bắt 299, RF50 bắt 314, **RF100 bắt 320 lỗi** (precision 13,52%, recall 23,26%, lift 23,26×, MCC 0,1710, AP 0,0825, PR-AUC 0,0821, ROC-AUC 0,7202; còn bỏ sót 1.056 lỗi).
8. **Ngân sách nhãn:** các mức 10%/25%/50%/100% tương ứng 412/1.031/2.063/4.127 nhãn lỗi Train, luôn giữ đủ 70.612 sản phẩm đạt và đánh giá trên Validation đủ 1.376 lỗi. Ngay mức thấp nhất 10% đã vượt IF/LOF hàng chục lần về số lỗi; lợi ích biên giảm nhanh: Test 1% tăng +61 lỗi từ 10%→25% (+619 nhãn), +15 lỗi từ 25%→50% (+1.032 nhãn), +6 lỗi từ 50%→100% (+2.064 nhãn).
9. **Trạm/lộ trình và Apriori:** trên Validation, `L3_S32` có 227/4.880 sản phẩm lỗi (4,65%, gấp 8,00 lần nền 0,581%); `L3_S38` 0,812% (1,40×); `L1_S24` 0,797% (1,37×); `L2_S26` 0,737% (1,27×). Apriori (mở rộng tùy chọn) tìm 15 luật từ 1–3 trạm. Hai luật có lift Train cao nhất là `L1_S24 + L3_S32 + L3_S36` (Validation 27/346 = 7,80%, lift 13,43) và `L1_S24 + L2_S26 + L3_S32` (Validation 50/518 = 9,65%, lift 16,61). Đây là tương quan trên dữ liệu quan sát, chưa phải nhân quả.
10. **20 hồ sơ điển hình:** chọn 5 hồ sơ cách đều theo hạng trong mỗi nhóm TP/FP/FN/TN sau khi IF chấm Test ở 1%. Hồ sơ minh họa vì sao bất thường không đồng nghĩa lỗi (FP có lệch nhỏ nhưng IQR nhỏ; FN có thể có tín hiệu mạnh nhưng hạng 2.537, sát ngưỡng; ngưỡng cắt 2.367/2.368 gần như hòa nhau). Mẫu 20 hồ sơ không đại diện cho tỷ lệ toàn bộ.

### 0.2. Vì sao Accuracy gây hiểu lầm?

Trên Test, chỉ cần dự đoán “tất cả đều đạt” đã đạt độ chính xác `1 − 1.376/236.749 = 99,4188%`, nhưng bắt được **0 lỗi**. Trên toàn CSV, “đoán tất cả đạt” đạt `99,4189%`. Vì vậy báo cáo này không dùng Accuracy làm chỉ số so sánh; các chỉ số chính là **Precision@k, Recall@k** tại các ngân sách kiểm tra 0,5%/1%/2%, bổ trợ bởi **AP, PR-AUC và MCC**; **ROC-AUC** chỉ để tham khảo vì dễ lạc quan khi lớp dương rất hiếm.

### 0.3. Cách đọc các bảng kết quả

- `Random` là đường cơ sở xếp hạng ngẫu nhiên bằng `numpy.random.default_rng(42).random(N)`, không học gì.
- Với mỗi ngân sách kiểm tra, `k = floor(N × ngân sách)`; tại 1% trên Test `k = 2.367`, trên Validation `k = 2.367`, tại 0,5% `k = 1.183`, tại 2% Test `k = 4.734` và Validation `k = 4.735`.
- Ký hiệu: TP = số lỗi nằm trong top-k; FP = `k − TP` sản phẩm đạt bị gọi kiểm tra; FN = `D − TP` lỗi bị bỏ sót. `Precision@k = TP/k`; `Recall@k = TP/D`; `Lift = Precision@k / (D/N)`; MCC tính trên quyết định nhị phân top-k. AP là average precision (trung bình precision có trọng số theo mức tăng recall); PR-AUC là diện tích hình thang dưới đường precision–recall; hai giá trị gần nhau nhưng không đồng nhất.
- Các bảng dùng định dạng số Việt Nam: dấu chấm hàng nghìn, dấu phẩy thập phân; riêng ID sản phẩm giữ nguyên dạng số không tách.

---

## 1. Tuần 1 — Đọc dữ liệu theo khối, phân tầng và EDA

**Câu hỏi của tuần:** đọc an toàn tệp `train_numeric.csv` rất lớn, giữ được tập đánh giá có tỷ lệ lỗi thật, và tạo nền dữ liệu tin cậy trước khi mô hình hóa. **Mục tiêu đề cương:** M1 và phần chuẩn bị cho M2. **Kết quả chính:** phân tầng 60/20/20 trước khi lấy mẫu; Train lấy mẫu còn 74.739 dòng, Validation và Test giữ tỷ lệ lỗi tự nhiên; hồ sơ thiếu, cấu trúc trạm, ngoại lệ và tương quan được ghi lại bằng số liệu kiểm chứng được.

### 1.1. Đầu vào, lược đồ và cấu trúc

`data/raw/train_numeric.csv` có kích thước **2.139.901.506 byte**, **1.183.747 dòng**, **970 cột**:

- `Id`: `int64`, duy nhất, miền giá trị 4–2.367.495 (không liên tục); không dùng làm đặc trưng để tránh học thuộc mã sản phẩm.
- `Response`: `Int8`, chỉ nhận 0 (đạt) hoặc 1 (lỗi); có **6.879 lỗi** trên **1.176.868 sản phẩm đạt**, tỷ lệ nền toàn tệp **0,5811%**.
- 968 cột cảm biến kiểu `float32`, tên có dạng `Lx_Sy_Fz` (dây chuyền `L`, trạm `S`, phép đo `F`), thuộc **4 dây chuyền, 50 trạm**.

Bảng cấu trúc cảm biến theo dây chuyền:

| Dây chuyền | Số cảm biến | Số trạm | Ghi chú |
| --- | ---: | ---: | --- |
| L0 | 168 | 24 | Toàn bộ 168 cảm biến L0 được giữ ở bước tạo đặc trưng cuối kỳ |
| L1 | 513 | 2 | `L1_S24` có 229 cảm biến, `L1_S25` có 284 cảm biến |
| L2 | 42 | 3 | `L2_S26`, `L2_S27`, `L2_S28`, mỗi trạm 14 cảm biến |
| L3 | 245 | 21 | Trạm có nhiều cảm biến nhất là `L3_S30` (68) |
| **Tổng** | **968** | **50** | 4 dây chuyền, không có tên cột trùng |

### 1.2. Cách triển khai thực tế

#### 1.2.1. Đọc lược đồ và đọc theo khối

`src/week1.py` thực hiện các bước theo đúng thứ tự sau:

1. **Đọc lược đồ:** mở phần đầu CSV bằng `csv.reader` (UTF-8 có BOM), đọc tên cột, kiểm tra tên cột duy nhất và có đủ `Id`, `Response`; gán kiểu `int64` cho `Id`, `Int8` cho `Response`, `float32` cho 968 cột còn lại.
2. **Lượt đọc thứ nhất:** `pd.read_csv(..., usecols=["Id", "Response"], dtype=..., chunksize=5000)` chỉ đọc hai cột khóa và nhãn. Mỗi khối được kiểm tra `Response ∈ {0,1}`, gom `Id` và nhãn lại; kết thúc lượt đọc kiểm tra `len(np.unique(ids)) == len(ids)` để bảo đảm không có `Id` trùng. Có **237 khối**; khối lớn nhất có 5.000 dòng.
3. **Phân tầng trước, lấy mẫu sau:** gọi `stratified_assignment(labels, seed=42)` trên toàn bộ 1.183.747 dòng.
4. **Lượt đọc thứ hai:** đọc lại đủ 970 cột theo khối. Với từng khối, mã kiểm tra lại `Id` và `Response` phải khớp chính xác lượt đọc đầu. Đồng thời tính:
   - số ô thiếu của từng cột và độ phủ của từng trạm (một trạm được coi là “có mặt” trong một sản phẩm nếu có ít nhất một cảm biến của trạm đó không thiếu);
   - dấu vân tay 64-bit của véc-tơ 968 cảm biến bằng `pd.util.hash_pandas_object(..., index=False)`;
   - ghi các dòng thuộc ba mặt nạ `train`, `validation`, `test` vào ba tệp Parquet nén Snappy trong thư mục tạm.
5. **Đối chiếu sau ghi:** `verify_exports` đọc lại từng tệp Parquet theo lô 16.384 dòng, so sánh `Id` và `Response` với CSV gốc theo đúng thứ tự mặt nạ; sau đó đổi tên thư mục tạm thành thư mục kết quả.

Kích thước khối 5.000 dòng giữ mức dữ liệu mỗi khối nhỏ (khối Dataframe lớn nhất đo được **19.410.132 byte**, xấp xỉ 18,51 MiB). Tổng thời gian ghi nhận cho toàn bộ Tuần 1 là **329,502 giây**; riêng lượt quét đầu **46,685 giây**. Thời gian này thấp hơn đáng kể so với cách đọc trực tiếp toàn bộ CSV một lần mà nhật ký vận hành ghi nhận là 12–20 phút; cần lưu ý đây là quan sát trên máy chạy hiện tại, không phải cam kết tài nguyên tối thiểu. Chạy lại và cấu hình phần cứng có thể khác.

#### 1.2.2. Quy tắc chia 60/20/20 và lấy mẫu 10% sản phẩm đạt

Với **từng lớp** (đạt và lỗi) một cách độc lập, `stratified_assignment`:

- tạo bộ sinh số ngẫu nhiên `np.random.default_rng(42)`;
- xáo trộn danh sách chỉ số dòng của lớp đó;
- phân bổ theo tỷ lệ `[60, 20, 20]` bằng phương pháp **phần dư lớn nhất** (largest remainder): lấy phần nguyên của `n_lớp × [60,20,20]/100`, sau đó cộng 1 vào các phần có phần dư lớn nhất cho đến đủ tổng;
- gán 60% cho `train` (mã 0), 20% cho `validation` (mã 1), 20% cho `test` (mã 2);
- riêng lớp đạt, chỉ giữ **70.612 dòng đầu** của phần Train đã xáo trộn làm `train` cuối cùng (mã 0); các dòng đạt còn lại của phần Train được đánh mã 3 để không xuất vào tệp `train.parquet`. Công thức số dòng giữ là `(len(train_normal) + 5) // 10`, tức 70.612 dòng.

Kết quả số lượng:

| Tập | Đạt | Lỗi | Tổng | Tỷ lệ lỗi | Vai trò |
| --- | ---: | ---: | ---: | ---: | --- |
| CSV gốc | 1.176.868 | 6.879 | 1.183.747 | 0,5811% | Nguồn |
| Train đầy đủ (60% mỗi lớp) | 706.121 | 4.127 | 710.248 | 0,5811% | Trước khi lấy mẫu |
| **Train lấy mẫu** | **70.612** | **4.127** | **74.739** | **5,5219%** | Học mô hình |
| Validation (20%) | 235.374 | 1.376 | 236.750 | 0,5812% | Chọn tham số |
| Test (20%) | 235.373 | 1.376 | 236.749 | 0,5812% | Đánh giá cuối kỳ |

Hệ quả quan trọng: chỉ **9,99999%** sản phẩm đạt của Train đầy đủ được giữ lại (70.612/706.121), nhưng **toàn bộ 4.127 lỗi** của phần Train được giữ. Vì vậy tỷ lệ lỗi của `train` tăng từ 0,5811% lên 5,5219%, trong khi Validation và Test vẫn giữ tỷ lệ lỗi tự nhiên. Mọi chỉ số Precision/Recall trong báo cáo đều được đo trên tập có tỷ lệ thật, không đo trên tập Train đã làm giàu lỗi.

`data/processed/week1/summary.json` và `results/study/audit/audit.json` ghi nhận:

- 237 row group cho mỗi tệp Parquet `train`, `validation`, `test`;
- **0** ID trùng (kiểm tra trước khi ghi) và **0** ID giao nhau (các mặt nạ rời nhau và được đối chiếu độc lập khi đọc lại);
- **25.458** dòng dôi ra có cùng dấu vân tay 64-bit trên véc-tơ cảm biến so với lần xuất hiện đầu tiên. Đây là dấu hiệu cần điều tra (có thể do cùng một kiểu thiếu dữ liệu ở nhiều trạm bị bỏ qua), **không** phải bằng chứng hai sản phẩm khác nhau là một, và càng không phải lý do xóa dòng một cách máy móc.

#### 1.2.3. Thời gian và bộ nhớ của các giai đoạn đã lưu

Các số dưới đây lấy từ manifest của từng giai đoạn trong `results/study/`; đây là bản ghi lần chạy đã tạo ra kết quả cuối kỳ, không phải phép đo mới.

| Giai đoạn | Thư mục bằng chứng | Thời gian (giây) | Peak RSS (MiB) |
| --- | --- | ---: | ---: |
| Đối chiếu dữ liệu Tuần 1 | `results/study/audit/` | 41,774 | 508,49 |
| Tạo đặc trưng cuối kỳ | `results/study/prepare/` | 45,499 | 1.109,80 |
| Chọn mô hình trên Validation | `results/study/models/` | 135,506 | 1.012,86 |
| Chấm Test và khóa kết quả | `results/study/final/` | 46,071 | 1.211,35 |
| Khai phá trạm/luật/hồ sơ | `results/study/mining/` | 65,396 | 804,00 |
| Độ nhạy mẫu nhãn | `results/study/sensitivity/` | 109,077 | 985,32 |
| Vẽ biểu đồ | `results/study/figures/` | 6,762 | 299,16 |

### 1.3. Hồ sơ thiếu và độ phủ trạm

Trên toàn bộ 1.183.747 dòng:

- Trung vị tỷ lệ thiếu của 970 cột là **95,3291%**; riêng 968 cảm biến là **95,3293%**.
- **492/968** cảm biến thiếu hơn 95%; **227/968** cảm biến thiếu hơn 99%; không có cảm biến nào được quan sát đủ 100%.
- Cảm biến được quan sát tốt nhất là nhóm `L3_S37_F3944`, `F3946`, `F3948`, `F3950`: thiếu 63.353 dòng, tương đương **5,3519%**. Tiếp theo là `L3_S30_F3724`, `F3729`: thiếu 63.936 dòng (**5,4012%**).
- Cảm biến thiếu nhiều nhất là nhóm `L1_S25_F2181`, `F2184`, `F2187`, `F2190`, `F2193`, v.v.: thiếu 1.182.504 dòng (**99,8950%**).

Trên Train lấy mẫu 74.739 dòng (`results/study/mining/descriptive.csv`):

- Trung vị tỷ lệ thiếu là **95,4375%** (hiển thị 95,44% trên biểu đồ); vẫn có 492 cột thiếu hơn 95% và 236 cột thiếu hơn 99%.
- Có **16 cột có độ lệch chuẩn bằng 0** trong mẫu Train; các cột này không bị xóa khỏi dữ liệu gốc nhưng không mang thông tin phân biệt trong mẫu hiện tại.

Độ phủ theo trạm (một sản phẩm được tính là có quan sát tại trạm nếu ít nhất một cảm biến của trạm không thiếu):

| Trạm | Xu hướng | Số dòng có quan sát / 1.183.747 | Tỷ lệ phủ |
| --- | --- | ---: | ---: |
| `L3_S37` | Cao nhất | 1.120.394 | 94,6481% |
| `L3_S30` | Cao | 1.119.811 | 94,5988% |
| `L3_S29` | Cao | 1.119.629 | 94,5835% |
| `L3_S34` | Cao | 1.115.118 | 94,2024% |
| `L3_S33` | Cao | 1.114.695 | 94,1667% |
| `L2_S28` | Thấp nhất | 9.583 | 0,8095% |
| `L3_S32` | Thấp | 24.543 | 2,0733% |
| `L3_S38` | Thấp | 27.142 | 2,2929% |

Không được đồng nhất “tỷ lệ phủ” với “năng suất” hay “xác suất sản phẩm đi qua trạm”: dữ liệu ẩn danh và việc thiếu ô đo có thể phản ánh cả việc không ghi nhận lẫn việc trạm không được đo. Tuy nhiên, một trạm có độ phủ rất thấp (như `L3_S32` chỉ 2,07%) khiến mọi tỷ lệ lỗi tính trên các sản phẩm “có quan sát tại trạm” cần được kiểm chứng cẩn thận vì cỡ mẫu nhỏ và có thể chịu chọn lọc.

### 1.4. Phân tích khám phá trên Train lấy mẫu

#### 1.4.1. Số phép đo và số trạm theo nhãn

`results/study/mining/by_class.csv` tóm tắt hai đặc trưng đếm trên 70.612 sản phẩm đạt và 4.127 sản phẩm lỗi:

| Đặc trưng | Nhóm | Trung bình | Trung vị | Q1–Q3 | Lớn nhất |
| --- | --- | ---: | ---: | ---: | ---: |
| Số phép đo quan sát được | Đạt | 182,98 | 190 | 161–204 | 284 |
| Số phép đo quan sát được | Lỗi | 181,95 | 190 | 160–204 | 259 |
| Số trạm có ít nhất một phép đo | Đạt | 12,16 | 13 | 13–13 | 23 |
| Số trạm có ít nhất một phép đo | Lỗi | 11,76 | 13 | 8–13 | 21 |
| Tỷ lệ thiếu | Đạt | 81,10% | 80,37% | 78,93–83,37% | 100% |
| Tỷ lệ thiếu | Lỗi | 81,20% | 80,37% | 78,93–83,47% | 100% |

Hai phân phối chồng lấn mạnh. Chênh lệch trung bình rất nhỏ so với độ phân tán; trung vị gần như trùng nhau. Vì vậy **không thể** dùng một ngưỡng đơn biến kiểu “sản phẩm có ít phép đo hơn X là lỗi” để tách lớp. Đây là lý do cần mô hình đa biến và đặc trưng lộ trình thay vì quy tắc đếm đơn giản.

#### 1.4.2. Ngoại lệ theo khoảng tứ phân vị (Tukey 1,5 IQR)

`src/study_mining.py::describe` tính cho từng cảm biến: số quan sát, mean, std, min, Q1, trung vị, Q3, max, tỷ lệ thiếu và số giá trị nằm ngoài `[Q1 − 1,5·IQR, Q3 + 1,5·IQR]`. Kết quả:

- Tổng cộng **291.648** ô giá trị bị đánh dấu ngoại lệ Tukey trên 968 cảm biến.
- Trung vị tỷ lệ ngoại lệ so với số quan sát của mỗi cảm biến chỉ khoảng **1,013%**.
- Tỷ lệ ngoại lệ cao nhất thuộc `L3_S31_F3834`: 1.074/2.483 = **43,25%**; `L0_S2_F56`: 7.197/21.579 = **33,35%**; `L3_S29_F3467` và `L3_S29_F3461`: 17.878/70.733 = **25,28%** mỗi cột; `L3_S29_F3407` và `L3_S29_F3412`: 9.710/70.733 = **13,73%**; `L0_S0_F0`: 446/42.553 = **1,048%**.
- **Không xóa** bất kỳ quan sát ngoại lệ nào. Các giá trị này có thể là tín hiệu lỗi, hiện tượng hiếm hợp lệ, hoặc lỗi cảm biến; xóa sớm có thể làm mất chính tín hiệu cần phát hiện. Ngoài ra, khi IQR rất nhỏ (đặc biệt ở cảm biến ít quan sát hoặc gần như hằng số), tỷ lệ “lệch bao nhiêu IQR” có thể rất lớn dù chênh lệch tuyệt đối nhỏ.

#### 1.4.3. Tương quan và số cặp cùng quan sát

Chọn 8 cảm biến có tỷ lệ thiếu thấp nhất và không hằng số trên Train lấy mẫu, rồi tính hệ số tương quan Pearson theo từng cặp trên các dòng cùng có quan sát (`min_periods=30`). Có 28 cặp; số dòng cùng quan sát thực tế dao động khoảng **70.681–70.774** (đều vượt ngưỡng 30):

- Cặp mạnh nhất là `L3_S30_F3494` và `L3_S30_F3499`: **r = 1,000000** trên 70.747 dòng cùng quan sát; hai cột có thống kê mô tả gần như trùng nhau (mean ≈ 5,395×10⁻⁵, std ≈ 0,008682, cùng 3.035 giá trị ngoài IQR). Cần kiểm tra đây có phải hai cảm biến trùng lặp/thừa hay không, không được tự động quy kết là hai hiện tượng vật lý khác nhau.
- `L3_S37_F3944` và `L3_S37_F3950`: r = **0,023568**.
- Tất cả các cặp còn lại có |r| ≤ **0,006632**.

Tương quan thấp ở các cặp còn lại cho thấy các cảm biến ít thiếu không đơn giản là bản sao của nhau. Tuy nhiên, phân tích chỉ gồm 8 cảm biến ít thiếu và đo quan hệ tuyến tính; không kết luận được quan hệ nhân quả, đơn vị vật lý hay ý nghĩa của các phép đo ẩn danh.

### 1.5. Bằng chứng và giới hạn Tuần 1

**Bằng chứng chính:** `data/processed/week1/summary.json`, `columns.csv`, `features.csv`, `stations.csv`, `label_distribution.csv`; `results/study/audit/audit.json`; `results/study/mining/descriptive.csv`, `correlation.csv`, `coobserved.csv`, `by_class.csv`; biểu đồ `results/study/figures/{missing,missing_cells,observed,features,lines,stations,station_count,measurement_count,box,correlation}.png` và `captions.json`.

**Giới hạn cần nói rõ:**

- Chia ngẫu nhiên theo phân tầng chỉ bảo đảm cân đối nhãn, không kiểm soát thay đổi theo thời gian, nhà máy, ca sản xuất hay lô sản phẩm; chưa có tập xác nhận độc lập theo thời gian.
- Thiếu dữ liệu không được chứng minh là thiếu hoàn toàn ngẫu nhiên; một ô trống có thể mang nghĩa “không có ghi nhận”, không đồng nhất với “giá trị bằng 0”.
- Các thống kê số phép đo/số trạm mang tính cấu trúc ghi nhận, không phải thời gian hoặc công suất dây chuyền. Dữ liệu không có thứ tự thời gian, đơn vị đo hay thông tin sản phẩm để giải thích nhân quả.
- 25.458 dòng trùng dấu vân tay cảm biến cần được xem xét riêng; không xóa tự động và không kết luận là trùng sản phẩm.
- Bộ lọc độ thiếu cuối cùng (giữ cột có ít nhất 5% quan sát trên sản phẩm đạt của Train) chỉ được học trên Train đạt ở Tuần 2, không dùng Validation/Test; các thống kê EDA Tuần 1 chỉ để mô tả, không dùng để chọn ngưỡng trên Test.

---

## 2. Tuần 2 — Tiền xử lý cuối kỳ và phát hiện bất thường (M2–M3)

**Câu hỏi của tuần:** nếu chỉ được học từ sản phẩm đạt, Isolation Forest và LOF phát hiện được bao nhiêu lỗi trong top 1%? **Mục tiêu đề cương:** M2 (giảm chiều, tạo đặc trưng lộ trình) và M3 (IF/LOF chỉ huấn luyện trên sản phẩm đạt); chuẩn bị nền cho Q1. **Kết quả chính:** bộ biến đổi `MedianRoute` học trên 70.612 sản phẩm đạt của Train, tạo 536 đặc trưng; IF và LOF thấp hơn hoặc chỉ nhỉnh hơn ngẫu nhiên rất ít trên Test ở ngân sách 1%.

### 2.1. Bộ biến đổi `MedianRoute`

`src/study_data.py` định nghĩa `MedianRoute` và `src/feature_engineering.py` định nghĩa `RouteFeatures`. Quy trình học và biến đổi như sau:

1. **Xác định tập tham chiếu:** đọc metadata của `train.parquet` để lấy danh sách 968 cột cảm biến; duyệt Train theo lô 2.048 dòng; lọc `Response == 0` để chỉ dùng **70.612 sản phẩm đạt**.
2. **Chọn cảm biến giữ lại:** với mỗi cảm biến `j`, đếm số sản phẩm đạt có giá trị không thiếu `count_j`. Giữ cảm biến nếu `count_j × 20 ≥ 70.612`, tức quan sát được ở **ít nhất 5%** sản phẩm đạt (tương đương loại cột thiếu hơn 95% theo tinh thần M2). Có **476/968** cảm biến được giữ: L0 giữ 168/168, L1 giữ 73/513, L2 giữ 28/42, L3 giữ 207/245.
3. **Ước lượng trung vị:** với 476 cột được giữ, tính trung vị từ **chỉ các dòng đạt** của Train, theo từng nhóm 32 cột để tránh tạo ma trận rộng trong RAM. Kết quả là véc-tơ 476 trung vị kiểu `float32`, lưu trong `processor.joblib`.
4. **Tạo cờ lộ trình trước khi điền thiếu:** `RouteFeatures.extract` nhìn vào **cả 968 cảm biến gốc**, chưa điền thiếu, để tạo:
   - 50 cờ trạm `Lx_Sy_observed`: bằng 1 nếu có ít nhất một cảm biến của trạm đó không thiếu;
   - 5 chỉ số tóm tắt: `station_count` (tổng 50 cờ trạm), `line_count` (tổng 4 cờ dây chuyền), `measurement_count` (số cảm biến không thiếu trong 968), `missing_count = 968 − measurement_count`, `missing_fraction = 1 − measurement_count/968`.
5. **Mã hóa lộ trình:** gói 50 cờ trạm thành chuỗi byte bằng `np.packbits`; đếm tần suất từng mẫu trạm trên **70.612 sản phẩm đạt** của Train. Có **2.289** mẫu trạm phân biệt trong tập tham chiếu. Khi biến đổi, `route_frequency = số sản phẩm đạt có cùng mẫu trạm / 70.612`; mẫu trạm chưa từng thấy trong Train nhận tần suất 0.
6. **Thêm cờ dây chuyền:** tính 4 cờ `Lx_observed` bằng phép OR (giá trị lớn nhất) của các cờ trạm thuộc dây chuyền đó.
7. **Điền thiếu và ghép ma trận:** lấy 476 cột cảm biến đã chọn; thay mọi `NaN` bằng trung vị tương ứng đã học; ghép với 50 cờ trạm, 5 chỉ số, 4 cờ dây chuyền và `route_frequency`; ép kiểu `float32`.

Cấu trúc 536 đặc trưng cuối cùng:

| Nhóm đặc trưng | Số lượng | Nguồn và thời điểm tính |
| --- | ---: | --- |
| Cảm biến đã điền trung vị | 476 | 476/968 cột có ≥5% quan sát trên Train đạt; trung vị của Train đạt |
| Cờ trạm quan sát được | 50 | Tính trên đủ 968 cảm biến gốc, **trước** khi điền |
| Chỉ số tóm tắt | 5 | `station_count`, `line_count`, `measurement_count`, `missing_count`, `missing_fraction` |
| Cờ dây chuyền quan sát được | 4 | OR các cờ trạm theo dây chuyền L0–L3 |
| Tần suất lộ trình | 1 | Tần suất mẫu 50 cờ trạm trên 70.612 sản phẩm đạt |
| **Tổng** | **536** | `results/study/prepare/schema.csv`: normal_rows=70.612; raw=968; retained=476; routes=2.289 |

Hai điểm cần phân biệt khi trình bày:

- **2.289** là số mẫu trạm trên 70.612 sản phẩm **đạt** dùng để tính `route_frequency`. Khi thống kê lộ trình trên toàn bộ Train lấy mẫu 74.739 dòng (gồm cả 4.127 lỗi), `results/study/mining/train_routes.csv` có **2.482** lộ trình; trên Validation có **4.061** lộ trình. Các con số này không mâu thuẫn vì khác tập dữ liệu và mục đích.
- Các cờ trạm và `route_frequency` được tạo **trước** khi điền thiếu, nên không bị “làm mất” thông tin về việc sản phẩm có mặt ở trạm nào hay không. Đây là lý do không được điền `0` thay cho `NaN` một cách máy móc: `0` là một giá trị đo hợp lệ, khác với “không có quan sát”.

Ví dụ điền thiếu trong `results/study/prepare/before.csv` và `after.csv` (8 dòng đầu Train, 5 cột cảm biến đầu `L0_S0_F0`, `F2`, `F4`, `F6`, `F8`):

- Các dòng có cả 5 giá trị thiếu (ID 6, 84, 97, 140, 197) sau khi biến đổi nhận đúng véc-tơ trung vị `[0,003; 0,004; −0,033; −0,034; 0,031]` (giá trị hiển thị làm tròn).
- Các dòng có quan sát thật được giữ nguyên; ví dụ ID 103 giữ `[−0,055; −0,041; −0,015; −0,016; 0,074]`, ID 205 giữ `[−0,108; −0,086; −0,179; −0,197; −0,230]`.

Toàn bộ bước tạo đặc trưng và ghi `train.npy`, `validation.npy` chỉ nhìn vào `train.parquet`; Validation/Test chỉ được biến đổi bằng bộ tham số đã học. Manifest `results/study/prepare/manifest.json` ghi thời gian **45,499 giây**, peak RSS **1.109,80 MiB** và mã băm của code/đầu vào/đầu ra.

### 2.2. Isolation Forest và LOF trên dữ liệu đạt

Cả hai mô hình bất thường đều nhận cùng ma trận 536 đặc trưng và **không nhận nhãn** khi fit:

- **Isolation Forest** (`src/isolation_forest.py`): lấy ngẫu nhiên tối đa **16.384** dòng đạt từ 70.612 dòng đạt của Train bằng `normal_sample(..., limit=16384)` với `default_rng(42)`; thử hai cấu hình `IsolationForest(n_estimators=64, max_samples=128, n_jobs=1, random_state=42)` và `max_samples=512`. Điểm dùng để xếp hạng là `score_IF(x) = −score_samples_IF(x)`; điểm càng cao càng bất thường. Không dùng `contamination` để cắt ngưỡng mà luôn lấy top-k theo ngân sách kiểm tra.
- **LoF** (`src/lof.py`): lấy ngẫu nhiên tối đa **2.048** dòng đạt; dùng pipeline `StandardScaler → PCA(n_components=8, svd_solver="randomized", random_state=42) → LocalOutlierFactor(n_neighbors∈{15,35}, novelty=True, algorithm="kd_tree", n_jobs=1)`. Cả bước chuẩn hóa và PCA đều fit bên trong pipeline trên mẫu đạt, không dùng dữ liệu ngoài. Điểm xếp hạng là `score_LOF(x) = −score_samples_pipeline(x)`.

Vì sao dùng `novelty=True` cho LOF? Vì ta cần một mô hình đã “học vùng bình thường” rồi chấm điểm sản phẩm mới, thay vì mỗi lần chấm lại phải tìm láng giềng trong toàn bộ tập huấn luyện. `PCA` 8 chiều giảm chi phí tìm kiếm láng giềng trên 536 chiều và hạn chế nhiễu do các cột gần như hằng số; đổi lại có thể mất một phần tín hiệu ở phương sai thấp — đây là đánh đổi cần ghi nhận, không phải chân lý.

### 2.3. Dò tham số và tiêu chí chọn trên Validation

`src/study_models.py` dùng Validation ở ngân sách **1%** (`k = 2367`) để chọn cấu hình. Khóa so sánh là `(Precision@1%, AP)` theo thứ tự từ điển; vì `k` cố định, ưu tiên `Precision@1%` tương đương ưu tiên số lỗi bắt được trong top 1%. Kết quả `results/study/models/trials.csv`:

| Mô hình | Cấu hình thử | Mẫu đạt tham chiếu | Lỗi bắt Validation | Precision@1% | AP | PR-AUC | ROC-AUC | Diễn giải chọn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IF | `max_samples=128` | 16.384 | 14 | 0,5915% | 0,006166 | 0,006149 | 0,526138 | Hòa hits; AP thấp hơn |
| IF | **`max_samples=512`** | 16.384 | 14 | 0,5915% | **0,006224** | **0,006198** | **0,528538** | **Chọn:** hòa hits, AP cao hơn |
| LOF | `n_neighbors=15` | 2.048 | 13 | 0,5492% | **0,008113** | **0,008077** | **0,570040** | AP/PR/ROC cao hơn nhưng ít lỗi bắt hơn |
| LOF | **`n_neighbors=35`** | 2.048 | **16** | **0,6760%** | 0,007562 | 0,007526 | 0,569042 | **Chọn:** ưu tiên số lỗi/precision tại 1% |

Hai nhận xét quan trọng để trả lời khi bị hỏi:

- Với **IF**, hai cấu hình cùng bắt 14 lỗi; tiêu chí phụ AP chọn `max_samples=512`. Đây là tie-break đã được xác định trước, không phải “dò Test”.
- Với **LOF**, `k=35` tuy có AP/PR-AUC/ROC-AUC thấp hơn `k=15` nhưng bắt được **16 so với 13 lỗi** ở top 1% — đúng mục tiêu ngân sách kiểm tra 1% nên `k=35` được chọn. Cần công khai rằng tiêu chí ưu tiên Precision@1% đã được dùng, không phải chọn theo ROC-AUC.

### 2.4. Kết quả Validation ở ngân sách 1%

Validation có 236.750 dòng, 1.376 lỗi, tỷ lệ nền 0,5812%; `k = 2367`; kỳ vọng ngẫu nhiên là 13,757 lỗi.

| Mô hình | Nhãn lỗi dùng khi huấn luyện | Lỗi bắt (TP) | Precision@1% | Recall@1% | MCC | Lift@1% | AP | PR-AUC | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | Không | 14 | 0,5915% | 1,0174% | 0,000136 | 1,018 | 0,006065 | 0,006023 | 0,506019 |
| IF (512) | Không | 14 | 0,5915% | 1,0174% | 0,000136 | 1,018 | 0,006224 | 0,006198 | 0,528538 |
| LOF (35) | Không | 16 | 0,6760% | 1,1628% | 0,001253 | 1,163 | 0,007562 | 0,007526 | 0,569042 |

Trên Validation, IF gần như đi ngang ngẫu nhiên về số lỗi top-1% (14 so với kỳ vọng 13,757), dù AP/ROC-AUC nhỉnh hơn. LOF bắt nhiều hơn 2 lỗi so với ngẫu nhiên và có MCC dương nhỏ; đây là tín hiệu rất yếu, chưa đủ để kết luận có giá trị vận hành.

### 2.5. Kết quả Test cuối kỳ ở ngân sách 1%

Sau khi khóa cấu hình trong `results/study/models/lock.json` (IF 512, LOF 35), Test được chấm một lần theo đúng quy trình. Test có 236.749 dòng, 1.376 lỗi, tỷ lệ nền **0,5812%**, `k = 2367`; kỳ vọng ngẫu nhiên vẫn là **13,757** lỗi.

| Mô hình | TP | Bỏ sót (FN) | Precision@1% | Recall@1% | MCC | Lift@1% | AP | PR-AUC | ROC-AUC | Fit (s) | Chấm Test (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 15 | 1.361 | 0,6337% | 1,0901% | 0,000694 | 1,090 | 0,005982 | 0,005967 | 0,506967 | 0,000 | 0,002 |
| IF | 20 | 1.356 | 0,8450% | 1,4535% | 0,003487 | 1,454 | 0,006451 | 0,006434 | 0,538725 | 0,171 | 3,735 |
| LOF | 12 | 1.364 | 0,5070% | 0,8721% | −0,000981 | 0,872 | 0,007815 | 0,007797 | 0,584963 | 0,120 | 7,409 |

Kết quả theo ba ngân sách trên Test (chỉ báo cáo, không dùng để chọn lại):

| Mô hình | TP @ 0,5% (`k=1183`) | TP @ 1% (`k=2367`) | TP @ 2% (`k=4734`) |
| --- | ---: | ---: | ---: |
| Random | 6 | 15 | 29 |
| IF | 6 | 20 | 28 |
| LOF | 4 | 12 | 28 |

Diễn giải:

- **IF** nhỉnh hơn ngẫu nhiên 5 lỗi tại 1% (20 so với 15) và có MCC dương nhỏ, nhưng đến 2% lại bắt 28 so với 29 của ngẫu nhiên. Ở 1%, 2.347/2.367 lượt gọi kiểm tra là sản phẩm đạt (false check), tức gần như toàn bộ hàng gọi kiểm tra vẫn là hàng đạt.
- **LOF** tuy có AP, PR-AUC và ROC-AUC cao hơn IF (xếp hạng toàn miền tốt hơn) nhưng tại top 1% chỉ bắt 12 lỗi, ít hơn ngẫu nhiên 3 lỗi và MCC âm nhẹ. Đây là ví dụ rõ cho việc **chỉ số xếp hạng toàn miền và hiệu quả tại ngân sách top-k không luôn đồng hướng**.
- Cả hai bộ phát hiện bất thường **chưa đủ tin cậy để tự động loại sản phẩm**. Chúng chỉ có thể dùng làm danh sách gợi ý kiểm tra ưu tiên, và ngay cả vai trò đó cũng cần kiểm chứng thêm vì độ chính xác tại 1% dưới 1%.

### 2.6. Đối chiếu với vòng Tuần 2 ban đầu (chỉ mang tính lịch sử)

Phần này **không** thay thế kết quả cuối kỳ; mục đích là giải thích vì sao quy trình đã thay đổi. Bản Tuần 2 ban đầu nằm ở `results/tables/`, `results/metrics/` và notebook `02_preprocessing`, `03_feature_engineering`, `04_baseline`, `05_isolation_forest`, `06_lof`, `07_evaluation`.

Khác biệt cốt lõi của bản ban đầu:

- `Preprocessor` fit trên **toàn bộ 74.739 dòng Train** (gồm cả 4.127 lỗi), dùng trung bình cộng để điền thiếu và đếm tần suất lộ trình trên toàn bộ Train.
- Giữ 476 cảm biến, tạo 50 cờ trạm và 6 chỉ số tóm tắt; tổng **532** đặc trưng (chưa có 4 cờ dây chuyền), **2.482** mẫu lộ trình.
- Thời gian ghi nhận: fit 4,909 giây; biến đổi Train 5,462 giây, Validation 14,894 giây, Test 14,245 giây (`results/metrics/preprocessing.json`, `results/metrics/transform.json`).

Bảng đối chiếu **chỉ trên Test 1%** (cột “lịch sử” lấy từ `results/tables/test.csv`, cột “cuối kỳ” lấy từ `results/study/final/budgets.csv`):

| Mô hình | TP lịch sử | AP lịch sử | MCC lịch sử | TP cuối kỳ | AP cuối kỳ | MCC cuối kỳ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 15 | 0,005982 | 0,000694 | 15 | 0,005982 | 0,000694 |
| IF | 12 | 0,007228 | −0,000981 | **20** | 0,006451 | **0,003487** |
| LOF | 11 | 0,007535 | −0,001540 | **12** | **0,007815** | **−0,000981** |

Như vậy quy trình cuối kỳ cải thiện số lỗi bắt tại 1% của IF (12 → 20) và LOF (11 → 12), nhưng không phải mọi chỉ số đều tăng: AP của IF giảm từ 0,007228 xuống 0,006451; AP của LOF tăng nhẹ. Hai lý do chính của thay đổi quy trình:

1. **Chỉ học trên sản phẩm đạt:** dùng 70.612 dòng đạt thay vì 74.739 dòng trộn nhãn để ước lượng trung vị, tần suất lộ trình và fit IF/LOF. Điều này phù hợp với định nghĩa mô hình bất thường “chỉ học từ sản phẩm đạt” và loại nguy cơ rỉ thông tin nhãn vào thống kê tiền xử lý.
2. **Trung vị thay vì trung bình:** trung vị bền vững hơn trước ngoại lệ và các cảm biến có phân phối lệch/giá trị gần hằng số; đồng thời thêm 4 cờ dây chuyền giúp mô hình phân biệt cấu trúc dây chuyền mà 50 cờ trạm riêng lẻ có thể chưa thể hiện rõ.

Bản lịch sử từng ghi nhận IF Validation: 14 hits cho cả `max_samples=128` và `512`, AP lần lượt 0,006404 và 0,006873; LOF Validation: `k=15` được 11 hits (AP 0,007801), `k=35` được 18 hits (AP 0,007418). Các số này chỉ để truy vết lịch sử; mọi bàn giao và so sánh chính thức phải dùng `results/study/`.

### 2.7. Bằng chứng chính của Tuần 2

- **Bộ biến đổi và ví dụ điền thiếu:** `results/study/prepare/schema.csv` (`normal_rows=70.612`, `raw=968`, `retained=476`, `routes=2.289`, `features=536`), `features.csv` (đủ 536 tên biến), `before.csv` và `after.csv` (ví dụ trước/sau điền), `processor.joblib`, `manifest.json`.
- **Chọn mô hình trên Validation:** `results/study/models/trials.csv` (9 dòng thử tham số), `validation.csv` (21 dòng Validation cho 7 mô hình × 3 ngân sách), `lock.json` (cấu hình IF/LOF/RF đã khóa trước khi chấm Test), `importance.csv` (Gini của RF100), `validation_scores.parquet`.
- **Kết quả Test cuối kỳ:** `results/study/final/budgets.csv` (21 dòng Test), `scores.parquet`, `test.npy`, `manifest.json`; đối chiếu ba tập: `results/study/audit/audit.json`.
- **Đối chứng lịch sử, chỉ để truy vết:** `results/tables/`, `results/metrics/` và mục Tuần 2 của `PROGRESS.md`; không dùng các tệp này làm kết quả cuối kỳ.

### 2.8. Giới hạn và điều phải công khai

- **Có dùng nhãn Validation để chọn tham số IF/LOF:** mô hình không dùng nhãn khi fit, nhưng bước chọn `max_samples` và `n_neighbors` có dùng nhãn lỗi của Validation tại ngân sách 1%. Vì vậy Validation không còn là ước lượng hoàn toàn khách quan cho hiệu năng của cấu hình đã chọn; Test mới là kết quả sau khóa cấu hình. Khi trình bày phải nói rõ điều này, không gọi cả quy trình là “hoàn toàn không giám sát”.
- **Test không còn là holdout “chưa từng nhìn thấy” theo nghĩa lịch sử:** Test đã từng được dùng để báo cáo cho pipeline Tuần 2 ban đầu. Cấu hình cuối kỳ không được chọn theo Test, nhưng muốn đánh giá triển khai thực sự cần thêm dữ liệu mới hoặc chia theo thời gian/nhà máy.
- **Chưa đo độ nhạy theo mẫu tham chiếu của IF/LOF:** chỉ có một lần rút 16.384/2.048 dòng đạt với seed 42; chưa có bảng nhiều seed cho hai mô hình này. Không nên khẳng định thứ hạng IF/LOF bền vững trước thay đổi mẫu.
- **Không phải xác suất lỗi:** `-score_samples` chỉ là thứ hạng bất thường, không được hiệu chuẩn thành xác suất. Ngưỡng vận hành phải suy ra từ ngân sách kiểm tra và chi phí, không đọc điểm thô như xác suất.
- **Đặc trưng lộ trình phụ thuộc mẫu:** `route_frequency` bằng 0 với lộ trình chưa xuất hiện; nếu dây chuyền thay đổi lộ trình hoặc tỷ lệ ghi nhận, phân phối đặc trưng sẽ dịch chuyển.
- **Thời gian chỉ là tham khảo:** các số giây lấy từ manifest một lần chạy, `n_jobs=1`, phụ thuộc CPU/RAM.

---

## 3. Tuần 3 — Random Forest, ngân sách nhãn và độ nhạy (M4–M6)

**Câu hỏi của tuần:** khi có nhãn lỗi, Random Forest vượt phát hiện bất thường ở mức nào; cần bao nhiêu nhãn lỗi để vượt? **Mục tiêu đề cương:** M4 (phân lớp có `class_weight`), M5 (so sánh tại 0,5%/1%/2%), M6 (thí nghiệm 10%/25%/50%/100% nhãn lỗi); trả lời chính Q2. **Kết quả chính:** cấu hình RF được chọn ở mức 10% nhãn (412 lỗi) đã bắt 238 lỗi trên Test tại 1%, vượt xa IF (20) và LOF (12); tăng lên 100% nhãn đưa số lỗi bắt lên 320 nhưng lợi ích biên giảm rất nhanh.

### 3.1. Cấu hình Random Forest và bước chọn trên Validation

`src/study_models.py` dùng `RandomForestClassifier` của scikit-learn trên cùng ma trận 536 đặc trưng, với `criterion="gini"`, `bootstrap=True`, `n_jobs=1`, `random_state=42`. Ở mức nhãn thấp nhất **10%** (412 lỗi + 70.612 đạt = 71.024 dòng), hai cấu hình được thử:

- **Cấu hình A:** `n_estimators=48`, `max_depth=10`, `min_samples_leaf=6`, `class_weight="balanced"`.
- **Cấu hình B:** `n_estimators=72`, `max_depth=16`, `min_samples_leaf=3`, `class_weight="balanced_subsample"`.

Kết quả trên Validation tại ngân sách 1% (`k=2367`, `results/study/models/trials.csv`):

| Cấu hình | TP Val | Precision@1% | Recall@1% | MCC | AP | PR-AUC | ROC-AUC | Train AP | Học (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** (48 cây, sâu 10, lá ≥ 6, `balanced`) | **205** | **8,661%** | **14,898%** | **0,106813** | **0,059828** | **0,059451** | **0,671609** | 0,689165 | 10,169 |
| B (72 cây, sâu 16, lá ≥ 3, `balanced_subsample`) | 143 | 6,041% | 10,392% | 0,072185 | 0,035143 | 0,034544 | 0,651484 | **0,972704** | 31,111 |

Diễn giải:

- B có AP trên Train rất cao (0,9727) nhưng AP trên Validation chỉ 0,0351: dấu hiệu **quá khớp** rõ rệt. Cây sâu hơn, lá nhỏ hơn và trọng số tính lại theo từng mẫu bootstrap khiến mô hình học thuộc tập huấn luyện.
- A có AP Train 0,6892 và Validation 0,0598, ít quá khớp hơn; đồng thời bắt nhiều hơn 62 lỗi trên Validation tại cùng ngân sách. A được chọn theo khóa `(Precision@1%, AP)`.
- **`class_weight="balanced"`** trong A tự gán trọng số lớp tỷ lệ nghịch với tần suất: ở mức 10% nhãn, lớp đạt có trọng số xấp xỉ 0,5029 và lớp lỗi xấp xỉ 86,19 (chênh khoảng 171,4 lần). Nhờ vậy cây không bỏ qua lớp thiểu số dù tỷ lệ lỗi trong Train chỉ 5,52% (và trong thực tế 0,581%). Cần lưu ý trọng số làm xác suất dự đoán lệch khỏi tần suất thực; điểm RF chủ yếu dùng để xếp hạng, không phải xác suất hiệu chuẩn.

Sau khi chọn A, cấu hình này được **cố định** cho các mức 25%, 50%, 100% nhãn; không dò lại siêu tham số theo từng mức và không dùng Test để chọn. `results/study/models/lock.json` ghi lại cấu hình và điểm Validation của cả bốn mức trước khi chấm Test.

### 3.2. Giao thức ngân sách nhãn

`label_rows(labels, percent, seed=42)` giữ **toàn bộ 70.612 sản phẩm đạt** và chỉ thay đổi số nhãn lỗi:

1. Tạo hoán vị ngẫu nhiên các chỉ số dòng lỗi bằng `np.random.default_rng(seed).permutation(...)`.
2. Lấy `max(1, len(defects) × percent // 100)` chỉ số đầu tiên.
3. Giữ toàn bộ dòng đạt và các dòng lỗi được chọn; sắp xếp lại chỉ số dòng.

Bốn mức nhãn tại seed 42:

| Mức nhãn | Công thức | Số nhãn lỗi | Tổng dòng Train | Ghi chú |
| --- | --- | ---: | ---: | --- |
| 10% | 4.127 × 10 // 100 | 412 | 71.024 | Mức thấp nhất được thử; dùng chọn A/B |
| 25% | 4.127 × 25 // 100 | 1.031 | 71.643 | Tập lỗi là tập con của mức 50% cùng seed |
| 50% | 4.127 × 50 // 100 | 2.063 | 72.675 | Tập con của mức 100% cùng seed |
| 100% | 4.127 × 100 // 100 | 4.127 | 74.739 | Toàn bộ lỗi Train |

Các tập nhãn ở seed 42 **lồng nhau** (10% ⊂ 25% ⊂ 50% ⊂ 100%), nên đây là đường cong học với cùng hạt giống, không phải bốn thí nghiệm độc lập. Validation luôn giữ đủ 236.750 dòng, 1.376 lỗi; Test luôn giữ đủ 236.749 dòng, 1.376 lỗi. Nhãn lỗi của Validation không tham gia huấn luyện; chỉ dùng để chấm điểm trong giao thức chọn/đánh giá.

### 3.3. Kết quả Validation theo mức nhãn tại ngân sách 1%

| Mô hình | Nhãn lỗi | TP | Precision@1% | Recall@1% | MCC | AP | PR-AUC | ROC-AUC | Train AP | Học (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF10 | 412 | 205 | 8,661% | 14,898% | 0,106813 | 0,059828 | 0,059451 | 0,671609 | 0,689165 | 10,169 |
| RF25 | 1.031 | 267 | 11,280% | 19,404% | 0,141441 | 0,069041 | 0,068660 | 0,694026 | 0,501543 | 13,302 |
| RF50 | 2.063 | 288 | 12,167% | 20,930% | 0,153170 | 0,073383 | 0,072720 | 0,706009 | 0,449401 | 20,221 |
| RF100 | 4.127 | 291 | 12,294% | 21,148% | 0,154846 | 0,076831 | 0,076217 | 0,715236 | 0,440088 | 12,243 |

Ngay ở mức 10% (412 lỗi), RF10 đã bắt **205 lỗi** trên Validation, so với 14 của IF và 16 của LOF ở cùng ngân sách — cách biệt hơn 14 lần. Từ 25% trở lên, lợi ích tăng chậm dần: 205 → 267 → 288 → 291 lỗi. Train AP giảm khi thêm nhãn là hiện tượng hợp lý: càng nhiều dữ liệu, mô hình càng ít học thuộc, trong khi Validation vẫn cải thiện.

### 3.4. Kết quả Test cuối kỳ tại ba ngân sách và các chỉ số xếp hạng

Bảng dưới đây là toàn bộ 21 dòng của `results/study/final/budgets.csv` trên Test (236.749 dòng, 1.376 lỗi). `k` là số sản phẩm được gọi kiểm tra; Precision/Recall/MCC tính trên quyết định top-k. Các giá trị phần trăm làm tròn 3 chữ số thập phân; giá trị gốc có trong CSV.

| Mô hình | Ngân sách | k | TP | Precision@k | Recall@k | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0,5% | 1.183 | 6 | 0,507% | 0,436% | −0,000690 |
| Random | 1% | 2.367 | 15 | 0,634% | 1,090% | 0,000694 |
| Random | 2% | 4.734 | 29 | 0,613% | 2,108% | 0,000590 |
| IF | 0,5% | 1.183 | 6 | 0,507% | 0,436% | −0,000690 |
| IF | 1% | 2.367 | 20 | 0,845% | 1,453% | 0,003487 |
| IF | 2% | 4.734 | 28 | 0,591% | 2,035% | 0,000193 |
| LOF | 0,5% | 1.183 | 4 | 0,338% | 0,291% | −0,002266 |
| LOF | 1% | 2.367 | 12 | 0,507% | 0,872% | −0,000981 |
| LOF | 2% | 4.734 | 28 | 0,591% | 2,035% | 0,000193 |
| RF10 | 0,5% | 1.183 | 203 | 17,160% | 14,753% | 0,154555 |
| RF10 | 1% | 2.367 | 238 | 10,055% | 17,297% | 0,125244 |
| RF10 | 2% | 4.734 | 275 | 5,809% | 19,985% | 0,098238 |
| RF25 | 0,5% | 1.183 | 258 | 21,809% | 18,750% | 0,197898 |
| RF25 | 1% | 2.367 | 299 | 12,632% | 21,730% | 0,159314 |
| RF25 | 2% | 4.734 | 339 | 7,161% | 24,637% | 0,123642 |
| RF50 | 0,5% | 1.183 | 253 | 21,386% | 18,387% | 0,193957 |
| RF50 | 1% | 2.367 | 314 | 13,266% | 22,820% | 0,167692 |
| RF50 | 2% | 4.734 | 350 | 7,393% | 25,436% | 0,128009 |
| RF100 | 0,5% | 1.183 | 252 | 21,302% | 18,314% | 0,193169 |
| RF100 | 1% | 2.367 | 320 | 13,519% | 23,256% | 0,171043 |
| RF100 | 2% | 4.734 | 353 | 7,457% | 25,654% | 0,129199 |

Các chỉ số xếp hạng toàn miền và thời gian tại ngân sách 1%:

| Mô hình | AP | PR-AUC | ROC-AUC | Lift@1% | Kỳ vọng TP | Học (s) | Chấm Test (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0,005982 | 0,005967 | 0,506967 | 1,090 | 13,757 | 0,000 | 0,002 |
| IF | 0,006451 | 0,006434 | 0,538725 | 1,454 | 13,757 | 0,171 | 3,735 |
| LOF | 0,007815 | 0,007797 | 0,584963 | 0,872 | 13,757 | 0,120 | 7,409 |
| RF10 | 0,061045 | 0,060398 | 0,676292 | 17,300 | 13,757 | 10,169 | 2,280 |
| RF25 | 0,077019 | 0,076518 | 0,694709 | 21,734 | 13,757 | 13,302 | 2,359 |
| RF50 | 0,080414 | 0,080034 | 0,703256 | 22,824 | 13,757 | 20,221 | 2,598 |
| RF100 | 0,082545 | 0,082109 | 0,720205 | 23,261 | 13,757 | 12,243 | 2,362 |

Một số đọc hiểu quan trọng:

- **Tại 1%:** RF10 bắt 238 lỗi (Precision 10,05%, Recall 17,30%, MCC 0,1252), RF100 bắt 320 lỗi (Precision 13,52%, Recall 23,26%, MCC 0,1710). So với IF (20) và LOF (12), RF vượt trội cả về số lỗi lẫn Precision/Recall/MCC/AP. Ngay cả RF10 cũng đã vượt IF/LOF hàng chục lần, nên câu hỏi “cần bao nhiêu nhãn” có câu trả lời thực dụng: trong lưới đã thử, **mức thấp nhất 10% (412 nhãn) đã đủ vượt rõ rệt**, không cần chờ đến 100%.
- **Tại 0,5%:** RF25 bắt 258 lỗi, MCC 0,1979 — nhỉnh hơn RF100 (252 lỗi, MCC 0,1932). Đây là quan sát trên Test, **không được dùng để đổi mô hình khóa** (RF100 vẫn là mô hình được chọn theo Validation và quy trình đã công bố). Nếu muốn dùng RF25 cho vận hành 0,5%, phải đăng ký trước một phân tích/chọn mô hình trên Validation hoặc dữ liệu mới, không chọn hậu kiểm từ Test.
- **Tại 2%:** cả bảy mô hình đều tăng Recall so với 1% (ví dụ RF100 từ 23,26% lên 25,65%) nhưng Precision giảm mạnh vì phải gọi kiểm tra thêm 2.367 sản phẩm (RF100: 13,52% → 7,46%). Đây là đánh đổi ngân sách kiểm tra, không phải mô hình “tệ đi”.
- **Khoảng cách với hoàn hảo còn lớn:** RF100 vẫn bỏ sót **1.056/1.376 lỗi** tại 1% và còn **1.023 lỗi** tại 2%; nếu mục tiêu là không lọt lỗi thì mô hình chưa đủ, cần cải thiện đặc trưng/dữ liệu hoặc kết hợp nhiều tầng kiểm tra.
- **Accuracy không được dùng để so sánh:** mục 0.2 đã chỉ rõ dự đoán “tất cả đạt” đã đạt 99,42% nhưng bỏ sót toàn bộ 1.376 lỗi. Các chỉ số trên mới phản ánh hiệu quả trong ngân sách kiểm tra hữu hạn.

### 3.5. Lợi ích biên của nhãn, ngân sách kiểm tra và bài toán chi phí

Từ các cột `labels_used` và `hits` tại 1% trên Test:

| Bước tăng nhãn | Nhãn lỗi thêm | Lỗi bắt thêm trên Test @1% | Lỗi bắt thêm / 100 nhãn bổ sung |
| --- | ---: | ---: | ---: |
| 10% → 25% | +619 | +61 | +9,85 |
| 25% → 50% | +1.032 | +15 | +1,45 |
| 50% → 100% | +2.064 | +6 | +0,29 |

Từ 10% lên 25% chỉ thêm 619 nhãn nhưng bắt thêm 61 lỗi (khoảng 9,85 lỗi/100 nhãn). Từ 25% lên 50% thêm 1.032 nhãn nhưng chỉ thêm 15 lỗi (1,45 lỗi/100 nhãn). Từ 50% lên 100% thêm 2.064 nhãn nhưng chỉ thêm 6 lỗi (0,29 lỗi/100 nhãn). Có thể thấy hiện tượng hiệu suất biên giảm nhanh, **nhưng đây là quan hệ trên một lần chọn nhãn seed 42 và một tập Test**, không phải quy luật chắc chắn cho mọi dây chuyền.

Về phía ngân sách kiểm tra, với RF100 trên Test:

- Tăng từ 0,5% lên 1%: thêm **1.184** lượt kiểm tra, bắt thêm **68** lỗi, tỷ lệ bắt thêm biên ≈ **5,74%**.
- Tăng từ 1% lên 2%: thêm **2.367** lượt kiểm tra, bắt thêm **33** lỗi, tỷ lệ bắt thêm biên ≈ **1,39%**.

Không có dữ liệu chi phí kiểm tra, chi phí xử lý hàng lỗi, tổn thất do lỗi lọt ra thị trường, mức độ nghiêm trọng hay năng lực kiểm tra thực tế. Vì vậy báo cáo **không** kết luận 1% hay 2% là ngân sách tối ưu kinh tế; chỉ cung cấp đường đánh đổi để đơn vị vận hành tự chọn khi có chi phí. Đây cũng là lý do phải nêu rõ giới hạn khi trả lời câu hỏi “nên kiểm tra bao nhiêu phần trăm”.

### 3.6. Độ nhạy với cách chọn nhãn lỗi

`src/label_sensitivity.py` giữ nguyên cấu hình RF (48 cây, sâu 10, lá ≥ 6, `class_weight="balanced"`), giữ nguyên 70.612 dòng đạt, chỉ đổi hoán vị lỗi với ba seed 42, 43, 44 trên Validation (`results/study/sensitivity/validation_seeds.csv`). Các kết quả này **không** tham gia chọn cấu hình hoặc chấm lại Test.

| Mức nhãn | Số nhãn | Seed 42 | Seed 43 | Seed 44 | Khoảng | Trung bình |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 412 | 205 | 223 | 190 | 190–223 | 206,0 |
| 25% | 1.031 | 267 | 274 | 282 | 267–282 | 274,3 |
| 50% | 2.063 | 288 | 295 | 283 | 283–295 | 288,7 |
| 100% | 4.127 | 291 | — | — | 291 | 291,0 |

Chi tiết biến thiên theo seed (Validation, 1%, `k=2367`):

- 10%: Precision 8,027–9,421%, PR-AUC 0,0472–0,0595, MCC 0,0984–0,1169.
- 25%: Precision 11,280–11,914%, PR-AUC 0,0668–0,0702, MCC 0,1414–0,1498.
- 50%: Precision 11,956–12,463%, PR-AUC 0,0681–0,0727, MCC 0,1504–0,1571.
- 100%: chỉ có một tập lỗi duy nhất (toàn bộ 4.127 lỗi), nên mọi hoán vị cho cùng tập dữ liệu; không được báo cáo ba lần chạy độc lập cho 100%.

Hai điều cần nói khi bảo vệ:

1. **Kết luận “RF vượt IF/LOF ngay ở 10% nhãn” bền vững** trước thay đổi seed: ngay seed xấu nhất ở 10% (190 lỗi) vẫn cách rất xa IF/LOF (14–16 lỗi trên Validation). Tuy nhiên con số chính xác theo seed dao động khá lớn (190–223, biên độ 33 lỗi ở 10%).
2. **Không nên overfit vào một seed:** ở seed 43, RF50 đạt 295 lỗi Validation, cao hơn RF100 (291). Điều này cho thấy chênh lệch giữa 50% và 100% nằm trong nhiễu của việc thay đổi mẫu nhãn; không nên khẳng định “càng thêm nhãn luôn càng tốt” cho từng lần chạy. Xu hướng trung bình vẫn tăng, nhưng cần lặp nhiều seed hơn để ước lượng độ bất định.

### 3.7. Giới hạn của Tuần 3

- **Lưới siêu tham số nhỏ:** chỉ thử hai cấu hình RF ở 10% nhãn; không tuyên bố A là tối ưu toàn cục, không thử Gradient Boosting hoặc tinh chỉnh sâu hơn.
- **Không dùng Test để chọn:** mọi cấu hình và mức nhãn được khóa trước khi chấm Test. Quan sát RF25 nhỉnh RF100 tại 0,5% Test chỉ là thông tin bổ sung, không làm thay đổi kết luận khóa.
- **Chưa hiệu chuẩn xác suất:** `class_weight="balanced"` cố ý làm lệch xác suất dự đoán; điểm RF dùng để xếp hạng trong ngân sách, không diễn giải trực tiếp là xác suất lỗi thực tế.
- **Chưa có chi phí:** không kết luận được mức nhãn hay ngân sách kiểm tra tối ưu về tiền/thiệt hại; cần dữ liệu chi phí, mức độ nghiêm trọng lỗi và năng lực kiểm tra.
- **Độ nhạy nhãn còn ít:** chỉ 3 seed cho Validation, chỉ hoán vị lỗi (không thay đổi mẫu đạt, không thay đổi cách chia), chưa có độ nhạy theo seed rừng hoặc theo nhiều lần chia dữ liệu.
- **Không thử dưới 10% nhãn:** vì vậy không thể nói “cần tối thiểu bao nhiêu nhãn” dưới 412; chỉ biết trong các mức đã thử, 10% đã vượt phát hiện bất thường.
- **Chất lượng nhãn và dịch chuyển phân phối:** giao thức giả định nhãn lỗi chính xác và tập Validation/Test đại diện; dữ liệu mới có thể khác nhà máy, ca, dây chuyền hoặc lộ trình.

---

## 4. Trạm, lộ trình và luật kết hợp (M7, Q3–Q4; phân tích bổ sung)

> **Vị trí trong tiến độ.** `PROGRESS.md` xếp phần khai phá trạm/luật/20 hồ sơ vào Tuần 4 (“Khai phá tri thức và hoàn thiện báo cáo”). Báo cáo Tuần 1–3 giữ nguyên mạch Tuần 1 → Tuần 2 → Tuần 3 ở các mục 1–3; mục 4–5 tổng hợp kết quả phân tích bổ sung đã khóa để trả lời trọn Q3–Q4 và đối chiếu M7. **Không** có số liệu nào ở mục 4–5 được dùng để chọn lại mô hình, sửa tham số hay chạm lại Test.

### 4.1. Tỷ lệ lỗi theo trạm trên Train và Validation

Cách đo dùng 50 cờ `Lx_Sy_observed` đã tạo trước khi điền thiếu (`results/study/prepare/features.csv`, `src/feature_engineering.py`). Một sản phẩm được tính là “có quan sát tại trạm” nếu **ít nhất một cảm biến** của trạm không thiếu. Trong bảng dưới: `observed` là số sản phẩm có quan sát tại trạm; `hits` là số sản phẩm lỗi trong đó; `rate = hits / observed`; `lift = rate / tỷ lệ lỗi nền của tập` (Train lấy mẫu: 4.127/74.739 = 5,5219%; Validation: 1.376/236.750 = 0,5812%). Vì một sản phẩm có thể bật nhiều cờ trạm cùng lúc, **không cộng `hits` giữa các trạm** để suy ra số lỗi duy nhất.

**Bảng 4.1.** Tỷ lệ lỗi theo 50 trạm trên Train lấy mẫu (n = 74.739) và Validation (n = 236.750), xếp theo lift Validation giảm dần. Số trong ngoặc sau tên trạm là số cảm biến của trạm.

| Trạm (số CB) | Train n | Train lỗi | Train % | Lift Train | Val n | Val lỗi | Val % | Lift Val | Phủ Val | % lỗi Val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L3_S32` (1) | 2.074 | 644 | 31,051% | 5,62 | 4.880 | 227 | 4,652% | 8,00 | 2,06% | 16,50% |
| `L3_S38` (3) | 1.667 | 120 | 7,199% | 1,30 | 5.542 | 45 | 0,812% | 1,40 | 2,34% | 3,27% |
| `L1_S24` (229) | 11.659 | 900 | 7,719% | 1,40 | 36.774 | 293 | 0,797% | 1,37 | 15,53% | 21,29% |
| `L2_S26` (14) | 14.550 | 1.013 | 6,962% | 1,26 | 45.608 | 336 | 0,737% | 1,27 | 19,26% | 24,42% |
| `L2_S27` (14) | 7.534 | 497 | 6,597% | 1,19 | 24.253 | 154 | 0,635% | 1,09 | 10,24% | 11,19% |
| `L0_S22` (14) | 5.014 | 249 | 4,966% | 0,90 | 16.048 | 101 | 0,629% | 1,08 | 6,78% | 7,34% |
| `L3_S35` (8) | 34.825 | 1.861 | 5,344% | 0,97 | 110.367 | 665 | 0,603% | 1,04 | 46,62% | 48,33% |
| `L0_S16` (2) | 7.522 | 397 | 5,278% | 0,96 | 23.832 | 141 | 0,592% | 1,02 | 10,07% | 10,25% |
| `L2_S28` (14) | 583 | 40 | 6,861% | 1,24 | 1.868 | 11 | 0,589% | 1,01 | 0,79% | 0,80% |
| `L3_S37` (4) | 70.774 | 3.927 | 5,549% | 1,00 | 223.975 | 1.311 | 0,585% | 1,01 | 94,60% | 95,28% |
| `L3_S29` (53) | 70.733 | 3.922 | 5,545% | 1,00 | 223.802 | 1.309 | 0,585% | 1,01 | 94,53% | 95,13% |
| `L3_S30` (68) | 70.747 | 3.926 | 5,549% | 1,00 | 223.868 | 1.308 | 0,584% | 1,01 | 94,56% | 95,06% |
| `L0_S15` (9) | 7.605 | 383 | 5,036% | 0,91 | 24.189 | 139 | 0,575% | 0,99 | 10,22% | 10,10% |
| `L0_S21` (14) | 5.075 | 273 | 5,379% | 0,97 | 16.219 | 93 | 0,573% | 0,99 | 6,85% | 6,76% |
| `L3_S36` (8) | 36.017 | 2.077 | 5,767% | 1,04 | 113.749 | 647 | 0,569% | 0,98 | 48,05% | 47,02% |
| `L0_S19` (3) | 7.688 | 419 | 5,450% | 0,99 | 24.085 | 135 | 0,561% | 0,96 | 10,17% | 9,81% |
| `L0_S12` (12) | 15.261 | 796 | 5,216% | 0,94 | 48.371 | 270 | 0,558% | 0,96 | 20,43% | 19,62% |
| `L0_S13` (2) | 15.261 | 796 | 5,216% | 0,94 | 48.371 | 270 | 0,558% | 0,96 | 20,43% | 19,62% |
| `L0_S20` (3) | 15.264 | 796 | 5,215% | 0,94 | 48.379 | 270 | 0,558% | 0,96 | 20,43% | 19,62% |
| `L3_S49` (7) | 1.839 | 97 | 5,275% | 0,96 | 5.924 | 33 | 0,557% | 0,96 | 2,50% | 2,40% |
| `L0_S18` (3) | 7.575 | 377 | 4,977% | 0,90 | 24.295 | 135 | 0,556% | 0,96 | 10,26% | 9,81% |
| `L0_S4` (2) | 20.995 | 1.092 | 5,201% | 0,94 | 66.994 | 372 | 0,555% | 0,96 | 28,30% | 27,03% |
| `L0_S3` (9) | 21.005 | 1.079 | 5,137% | 0,93 | 67.171 | 371 | 0,552% | 0,95 | 28,37% | 26,96% |
| `L0_S9` (12) | 14.154 | 724 | 5,115% | 0,93 | 45.194 | 249 | 0,551% | 0,95 | 19,09% | 18,10% |
| `L0_S7` (3) | 21.319 | 1.095 | 5,136% | 0,93 | 66.911 | 361 | 0,540% | 0,93 | 28,26% | 26,24% |
| `L0_S14` (9) | 7.665 | 412 | 5,375% | 0,97 | 24.175 | 130 | 0,538% | 0,93 | 10,21% | 9,45% |
| `L0_S8` (3) | 42.534 | 2.180 | 5,125% | 0,93 | 134.717 | 721 | 0,535% | 0,92 | 56,90% | 52,40% |
| `L0_S0` (12) | 42.553 | 2.181 | 5,125% | 0,93 | 134.726 | 721 | 0,535% | 0,92 | 56,91% | 52,40% |
| `L0_S1` (2) | 42.540 | 2.180 | 5,125% | 0,93 | 134.727 | 720 | 0,534% | 0,92 | 56,91% | 52,33% |
| `L3_S43` (8) | 1.865 | 97 | 5,201% | 0,94 | 6.177 | 33 | 0,534% | 0,92 | 2,61% | 2,40% |
| `L0_S6` (3) | 21.272 | 1.088 | 5,115% | 0,93 | 67.970 | 360 | 0,530% | 0,91 | 28,71% | 26,16% |
| `L0_S11` (12) | 14.301 | 705 | 4,930% | 0,89 | 45.100 | 238 | 0,528% | 0,91 | 19,05% | 17,30% |
| `L0_S17` (2) | 7.744 | 399 | 5,152% | 0,93 | 24.563 | 129 | 0,525% | 0,90 | 10,38% | 9,38% |
| `L0_S10` (12) | 14.197 | 756 | 5,325% | 0,96 | 44.789 | 234 | 0,522% | 0,90 | 18,92% | 17,01% |
| `L3_S51` (4) | 3.737 | 184 | 4,924% | 0,89 | 12.069 | 63 | 0,522% | 0,90 | 5,10% | 4,58% |
| `L3_S39` (4) | 3.743 | 185 | 4,943% | 0,90 | 12.084 | 63 | 0,521% | 0,90 | 5,10% | 4,58% |
| `L3_S41` (14) | 3.743 | 185 | 4,943% | 0,90 | 12.088 | 63 | 0,521% | 0,90 | 5,11% | 4,58% |
| `L3_S45` (5) | 3.746 | 185 | 4,939% | 0,89 | 12.088 | 63 | 0,521% | 0,90 | 5,11% | 4,58% |
| `L3_S40` (8) | 3.743 | 185 | 4,943% | 0,90 | 12.090 | 63 | 0,521% | 0,90 | 5,11% | 4,58% |
| `L3_S48` (6) | 3.742 | 184 | 4,917% | 0,89 | 12.090 | 63 | 0,521% | 0,90 | 5,11% | 4,58% |
| `L3_S47` (11) | 3.747 | 185 | 4,937% | 0,89 | 12.092 | 63 | 0,521% | 0,90 | 5,11% | 4,58% |
| `L1_S25` (284) | 5.249 | 251 | 4,782% | 0,87 | 16.771 | 87 | 0,519% | 0,89 | 7,08% | 6,32% |
| `L0_S2` (9) | 21.579 | 1.101 | 5,102% | 0,92 | 67.671 | 350 | 0,517% | 0,89 | 28,58% | 25,44% |
| `L0_S5` (2) | 21.604 | 1.092 | 5,055% | 0,92 | 67.909 | 349 | 0,514% | 0,88 | 28,68% | 25,36% |
| `L3_S34` (4) | 70.015 | 3.436 | 4,908% | 0,89 | 222.968 | 1.144 | 0,513% | 0,88 | 94,18% | 83,14% |
| `L3_S50` (7) | 1.915 | 94 | 4,909% | 0,89 | 6.183 | 31 | 0,501% | 0,86 | 2,61% | 2,25% |
| `L3_S44` (8) | 1.903 | 88 | 4,624% | 0,84 | 5.984 | 30 | 0,501% | 0,86 | 2,53% | 2,18% |
| `L3_S33` (10) | 69.881 | 3.340 | 4,780% | 0,87 | 222.902 | 1.105 | 0,496% | 0,85 | 94,15% | 80,31% |
| `L0_S23` (14) | 5.188 | 274 | 5,281% | 0,96 | 16.149 | 76 | 0,471% | 0,81 | 6,82% | 5,52% |
| `L3_S31` (4) | 2.483 | 62 | 2,497% | 0,45 | 7.698 | 17 | 0,221% | 0,38 | 3,25% | 1,24% |

Các điểm đọc từ bảng:

- **`L3_S32`** nổi bật ở cả hai tập: Train 644/2.074 = 31,05% (lift 5,62) và Validation 227/4.880 = 4,65% (lift 8,00). Trạm này chỉ chiếm 2,06% số sản phẩm Validation nhưng chứa tới 16,50% tổng số lỗi Validation. Đây là tín hiệu mạnh nhất và lặp lại được về hướng, nhưng độ phủ rất thấp nên phải đọc là “cờ lộ trình hiếm đi kèm rủi ro cao”, không phải “trạm gây lỗi”.
- **`L3_S38`** cũng lặp lại hướng nhưng yếu hơn nhiều: Train 7,20% (lift 1,30), Validation 0,812% (lift 1,40), độ phủ 2,34% (5.542 sản phẩm).
- **`L1_S24`** (Validation 293/36.774 = 0,797%, lift 1,37) và **`L2_S26`** (336/45.608 = 0,737%, lift 1,27) là hai trạm có độ phủ lớn (15,53% và 19,26%) và đóng góp nhiều lỗi nhất (21,29% và 24,42% tổng lỗi Validation). Mức nâng khiêm tốn nhưng ổn định giữa hai tập (Train lần lượt 7,72% và 6,96%).
- **`L2_S27`** nhỉnh hơn nền nhẹ (Validation 0,635%, lift 1,09; Train 6,60%, lift 1,19), độ phủ 10,24%. **`L2_S28`** không lặp lại được trên Validation (0,589%, lift 1,01; chỉ 1.868 sản phẩm, độ phủ 0,79%) dù Train 6,86%: đây là ví dụ cỡ mẫu nhỏ làm ước lượng bất ổn.
- **`L3_S31`** thấp hơn nền ở cả hai tập (Validation 0,221%, lift 0,38; Train 2,50%, lift 0,45), độ phủ 3,25%: không có cơ sở nói trạm này “an toàn”, chỉ có nghĩa là trong mẫu hiện tại tỷ lệ lỗi quan sát thấp hơn nền.
- Chênh lệch **mức** giữa Train và Validation (ví dụ `L3_S32` 31,05% so với 4,65%) chủ yếu do Train đã lấy mẫu còn 10% hàng đạt nên tỷ lệ lỗi nền bị đẩy lên 5,52%, gần gấp 10 lần nền thật; vì vậy **lift và hướng lặp lại** có ý nghĩa hơn so sánh trực tiếp confidence. Validation giữ tỷ lệ thật nên là nơi đọc tỷ lệ tự nhiên; Test không dùng cho phân tích khám phá này để tránh biến Test thành tập dò tìm.

Các trạm có tỷ lệ quan sát được trong 50 cờ không đồng nghĩa với năng lực sản xuất hay thứ tự đi qua trạm. `L3_S32` chỉ có **1 cảm biến** là `L3_S32_F3850` (theo `data/processed/week1/features.csv`); việc cảm biến này có mặt hay vắng mặt có thể phản ánh điều kiện ghi nhận, loại sản phẩm hoặc lô, chứ chưa chứng minh quan hệ nhân quả với lỗi.

### 4.2. Tỷ lệ lỗi theo lộ trình sản xuất

Mỗi sản phẩm được biểu diễn bằng tập 50 cờ trạm (bỏ qua thứ tự vì dữ liệu không có thứ tự thời gian). Trên Train lấy mẫu có **2.482** lộ trình phân biệt; trên Validation có **4.061** lộ trình. Hai tập có **1.953** lộ trình chung, 529 lộ trình chỉ có ở Train và 2.108 lộ trình chỉ có ở Validation. Validation có 236.750 dòng, gấp 3,17 lần Train lấy mẫu (74.739 dòng), nên số lộ trình nhiều hơn là bình thường; phần lớn lộ trình mới xuất hiện rất ít lần. Trong 4.061 lộ trình Validation, chỉ **108** lộ trình có từ 500 sản phẩm trở lên, nhưng 108 lộ trình này bao phủ **77,14%** số dòng; 3.953 lộ trình còn lại là lộ trình hiếm, nên xếp hạng theo tỷ lệ lỗi trên các lộ trình nhỏ rất dễ nhiễu.

**Bảng 4.2a.** 10 lộ trình phổ biến nhất trên Validation (kèm thống kê Train nếu lộ trình có trong Train lấy mẫu).

| # | Lộ trình (các trạm có quan sát) | Train n | Train lỗi | Train % | Val n | Val lỗi | Val % | Lift Val |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 3.709 | 235 | 6,336% | 11.788 | 76 | 0,6447% | 1,11 |
| 2 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 3.612 | 224 | 6,202% | 11.356 | 76 | 0,6692% | 1,15 |
| 3 | L1_S25 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 1.441 | 53 | 3,678% | 4.686 | 17 | 0,3628% | 0,62 |
| 4 | L1_S25 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 1.402 | 46 | 3,281% | 4.533 | 16 | 0,3530% | 0,61 |
| 5 | L1_S24 + L2_S27 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 1.320 | 67 | 5,076% | 4.249 | 24 | 0,5648% | 0,97 |
| 6 | L1_S24 + L2_S27 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 1.177 | 81 | 6,882% | 4.046 | 19 | 0,4696% | 0,81 |
| 7 | L0_S0 + L0_S1 + L0_S2 + L0_S5 + L0_S6 + L0_S8 + L0_S11 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 644 | 25 | 3,882% | 2.190 | 6 | 0,2740% | 0,47 |
| 8 | L1_S25 + L2_S27 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 667 | 19 | 2,849% | 2.175 | 10 | 0,4598% | 0,79 |
| 9 | L0_S0 + L0_S1 + L0_S2 + L0_S5 + L0_S6 + L0_S8 + L0_S9 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 655 | 29 | 4,427% | 2.154 | 13 | 0,6035% | 1,04 |
| 10 | L0_S0 + L0_S1 + L0_S3 + L0_S4 + L0_S6 + L0_S8 + L0_S9 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 624 | 24 | 3,846% | 2.146 | 17 | 0,7922% | 1,36 |

**Bảng 4.2b.** 10 lộ trình có tỷ lệ lỗi Validation cao nhất trong nhóm `n ≥ 500`, kèm 2 lộ trình `n ≥ 500` có 0 lỗi để đối chứng.

| Nhóm | Lộ trình (các trạm có quan sát) | Val n | Val lỗi | Val % | Lift Val |
| --- | --- | ---: | ---: | ---: | ---: |
| Cao nhất | L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 1.095 | 14 | 1,2785% | 2,20 |
| Cao nhất | L0_S12 + L0_S13 + L0_S15 + L0_S16 + L0_S19 + L0_S20 + L0_S21 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 781 | 9 | 1,1524% | 1,98 |
| Cao nhất | L0_S12 + L0_S13 + L0_S14 + L0_S17 + L0_S18 + L0_S20 + L0_S22 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 760 | 8 | 1,0526% | 1,81 |
| Cao nhất | L0_S12 + L0_S13 + L0_S15 + L0_S17 + L0_S18 + L0_S20 + L0_S23 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 776 | 8 | 1,0309% | 1,77 |
| Cao nhất | L0_S12 + L0_S13 + L0_S14 + L0_S16 + L0_S19 + L0_S20 + L0_S23 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 744 | 7 | 0,9409% | 1,62 |
| Cao nhất | L0_S12 + L0_S13 + L0_S14 + L0_S16 + L0_S19 + L0_S20 + L0_S22 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 693 | 6 | 0,8658% | 1,49 |
| Cao nhất | L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 1.116 | 9 | 0,8065% | 1,39 |
| Cao nhất | L0_S12 + L0_S13 + L0_S15 + L0_S16 + L0_S18 + L0_S20 + L0_S22 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 757 | 6 | 0,7926% | 1,36 |
| Cao nhất | L0_S0 + L0_S1 + L0_S3 + L0_S4 + L0_S6 + L0_S8 + L0_S9 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 2.146 | 17 | 0,7922% | 1,36 |
| Cao nhất | L0_S12 + L0_S13 + L0_S15 + L0_S17 + L0_S19 + L0_S20 + L0_S21 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 | 762 | 6 | 0,7874% | 1,35 |
| 0 lỗi | L0_S12 + L0_S13 + L0_S15 + L0_S16 + L0_S19 + L0_S20 + L0_S23 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 772 | 0 | 0,0000% | 0,00 |
| 0 lỗi | L0_S12 + L0_S13 + L0_S14 + L0_S17 + L0_S19 + L0_S20 + L0_S21 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 | 751 | 0 | 0,0000% | 0,00 |

Cách đọc bảng lộ trình:

- Lộ trình phổ biến nhất trên Validation (`L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37`) có 11.788 sản phẩm, 76 lỗi, tỷ lệ 0,6447%, lift 1,11 — **không** phải lộ trình rủi ro cao dù đông nhất. Đây cũng là lộ trình đông nhất Train (3.709 dòng, 4,96% Train) với 235 lỗi, 6,34% so với nền Train 5,52%. Lộ trình phổ biến thứ hai trên Validation có 11.356 sản phẩm, 76 lỗi, 0,6692%, lift 1,15.
- Nhóm lộ trình có tỷ lệ cao nhất khi yêu cầu `n ≥ 500` trên Validation là `L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37`: 14/1.095 = **1,2785%** (lift 2,20). Kế tiếp là lộ trình 13 trạm bắt đầu bằng nhóm `L0_S12…L0_S21` và kết thúc bằng cụm `L3_S29…L3_S37`: 9/781 = **1,1524%** (lift 1,98). Cả hai chỉ có 14 và 9 lỗi; đây là giả thuyết cần kiểm chứng trên lô khác, không phải kết luận vận hành.
- Một số lộ trình có `n ≥ 500` nhưng **0 lỗi** trong Validation (ví dụ hai lộ trình 751 và 772 sản phẩm trong bảng). Với nền 0,5812%, số lỗi kỳ vọng chỉ khoảng 4–4,5 mỗi lộ trình, nên quan sát 0 lỗi không đủ để nói “lộ trình an toàn”; cần cỡ mẫu lớn hơn hoặc kiểm định thống kê.
- Lộ trình ở đây là **mẫu trạm có quan sát**, không phải thứ tự công nghệ thật; tên trạm bị ẩn danh. Không suy ra được nguyên nhân, thời gian chu kỳ hay năng suất từ bảng này.

### 4.3. Khai phá luật kết hợp bằng Apriori (phần mở rộng tùy chọn)

Apriori **không nằm trong M1–M7 bắt buộc**; đây là phần mở rộng tùy chọn nhằm tìm tổ hợp trạm xuất hiện cùng sản phẩm lỗi nhiều hơn mức nền, bổ trợ cho Q3. Cài đặt nằm trong `src/study_mining.py::associations`; đầu ra là `results/study/mining/rules.csv` và `support_grid.csv`.

**Cách làm:**

1. **Giao dịch:** mỗi sản phẩm Train lấy mẫu (74.739 dòng, gồm 70.612 đạt + 4.127 lỗi) là một tập mục gồm các trạm có `observed = 1`; hậu đề cố định là “sản phẩm lỗi” (`Response = 1`). Tỷ lệ lỗi nền trên Train lấy mẫu là `p = 4.127 / 74.739 = 5,5219%`.
2. **Apriori:** tạo mặt nạ bit cho từng trạm; xét các tập tiền đề gồm **1 đến 3 trạm** (`combinations`). Một tập được giữ để mở rộng nếu số sản phẩm lỗi khớp tập đó `≥ max(10, ceil(0,001 × 74.739)) = 75`; nhờ tính chất đóng xuống, tập con nào không đạt cũng bị loại trước khi xét tập cha. Với tiền đề `A`:
   - `support(A → lỗi) = P(A và lỗi) = hits / n`
   - `confidence(A → lỗi) = P(lỗi | A) = hits / antecedent`
   - `lift = confidence / p`
   - `leverage = P(A và lỗi) − P(A)·P(lỗi)`
3. **Lọc luật:** chỉ giữ luật có `antecedent ≥ 100`, `lift > 1`, và `confidence` lớn hơn **cả** tỷ lệ nền lẫn confidence của mọi tiền đề con ít nhất **0,2 điểm phần trăm** (`+0,002`). Điều kiện này loại các luật mà việc thêm trạm không cải thiện độ tin cậy đáng kể.
4. **Chọn báo cáo:** sắp xếp luật đạt lọc theo `(−lift, −hits)` trên Train và lấy tối đa **15 luật**; sau đó tính toàn bộ chỉ số trên **Validation** (236.750 dòng, nền 0,5812%) để kiểm chứng. Không dùng Validation để chọn lại luật, không dùng Test cho Apriori.

Lưới ngưỡng support ghi trong `support_grid.csv` (tính trước khi cắt top 15):

| Ngưỡng min_support | Tập mục 1–3 trạm đạt ngưỡng (có ≥75 lỗi) | Số luật còn lại sau lọc |
| ---: | ---: | ---: |
| 0,1% | 2.701 | 57 |
| 0,2% | 1.973 | 21 |
| 0,5% | 995 | 6 |

Bảng 15 luật cuối (Train: nền 5,5219%; Validation: nền 0,5812%):

**Bảng 4.3.** 15 luật Apriori được chọn theo lift Train (tối đa 15 luật), kiểm chứng trên Validation.

| # | Tiền đề (trạm) | Train n | Train lỗi | Support Train | Conf Train | Lift Train | Val n | Val lỗi | Conf Val | Lift Val |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | L1_S24 + L3_S32 + L3_S36 | 176 | 87 | 0,1164% | 49,43% | 8,95 | 346 | 27 | 7,80% | 13,43 |
| 2 | L1_S24 + L2_S26 + L3_S32 | 269 | 122 | 0,1632% | 45,35% | 8,21 | 518 | 50 | 9,65% | 16,61 |
| 3 | L2_S26 + L3_S32 + L3_S36 | 254 | 113 | 0,1512% | 44,49% | 8,06 | 484 | 34 | 7,02% | 12,09 |
| 4 | L1_S24 + L3_S32 | 344 | 150 | 0,2007% | 43,60% | 7,90 | 694 | 60 | 8,65% | 14,88 |
| 5 | L2_S26 + L3_S32 | 479 | 207 | 0,2770% | 43,22% | 7,83 | 996 | 75 | 7,53% | 12,96 |
| 6 | L3_S32 + L3_S36 | 1.070 | 355 | 0,4750% | 33,18% | 6,01 | 2.417 | 107 | 4,43% | 7,62 |
| 7 | L3_S32 | 2.074 | 644 | 0,8617% | 31,05% | 5,62 | 4.880 | 227 | 4,65% | 8,00 |
| 8 | L0_S8 + L2_S27 + L3_S36 | 1.341 | 126 | 0,1686% | 9,40% | 1,70 | 4.195 | 25 | 0,60% | 1,03 |
| 9 | L0_S0 + L2_S27 + L3_S36 | 1.344 | 126 | 0,1686% | 9,38% | 1,70 | 4.192 | 25 | 0,60% | 1,03 |
| 10 | L0_S1 + L2_S27 + L3_S36 | 1.344 | 126 | 0,1686% | 9,38% | 1,70 | 4.194 | 25 | 0,60% | 1,03 |
| 11 | L0_S10 + L2_S26 + L3_S30 | 961 | 82 | 0,1097% | 8,53% | 1,55 | 3.041 | 24 | 0,79% | 1,36 |
| 12 | L0_S10 + L2_S26 | 990 | 82 | 0,1097% | 8,28% | 1,50 | 3.144 | 25 | 0,80% | 1,37 |
| 13 | L0_S6 + L2_S27 + L3_S29 | 1.266 | 103 | 0,1378% | 8,14% | 1,47 | 4.164 | 25 | 0,60% | 1,03 |
| 14 | L0_S6 + L2_S27 + L3_S30 | 1.266 | 103 | 0,1378% | 8,14% | 1,47 | 4.153 | 25 | 0,60% | 1,04 |
| 15 | L0_S6 + L2_S27 + L3_S37 | 1.267 | 103 | 0,1378% | 8,13% | 1,47 | 4.162 | 25 | 0,60% | 1,03 |

**Nhận xét:**

- **Nhóm luật mạnh** (7 luật đầu, Train lift 5,62–8,95): cả 7 đều chứa `L3_S32`; nhiều luật kết hợp thêm `L1_S24`, `L2_S26`, `L3_S36`. Luật đứng đầu theo lift Train là `L1_S24 + L3_S32 + L3_S36`: Train 87/176 = 49,43% (lift 8,95); Validation 27/346 = 7,80% (lift 13,43). Luật có nhiều lỗi nhất trên Validation là `L1_S24 + L2_S26 + L3_S32`: 50/518 = 9,65% (lift 16,61). Luật đơn `L3_S32` có support lớn nhất trong nhóm mạnh và 227 lỗi Validation (4,65%, lift 8,00). Tín hiệu “có `L3_S32`” nhất quán với mục 4.1.
- **Nhóm luật yếu** (8 luật còn lại): Train lift 1,47–1,70 nhưng trên Validation chỉ còn 1,025–1,368, mỗi luật bắt 24–25 lỗi trong hàng nghìn sản phẩm (ví dụ `L0_S10 + L2_S26` 25/3.144 = 0,7952%, lift 1,368). Đây là các tương quan rất nhẹ, không nên đưa vào khuyến nghị vận hành.
- **Support rất nhỏ:** luật mạnh nhất về lift chỉ khớp 27 sản phẩm lỗi Validation trên 236.750 dòng (support 0,0114%); luật `L1_S24 + L2_S26 + L3_S32` khớp 50 lỗi (support 0,0211%). Lift lớn đi kèm độ bao phủ thấp: các luật này chỉ chỉ ra một nhóm nhỏ cần điều tra, **không** giải thích phần lớn 1.376 lỗi.
- **Không cộng hits giữa các luật:** một sản phẩm có thể khớp nhiều luật (ví dụ cùng có `L3_S32`), nên tổng hits theo luật không phải số lỗi duy nhất.
- **Vì sao confidence Train cao hơn Validation nhiều lần?** Vì Train đã bỏ 90% hàng đạt, làm nền lỗi tăng từ 0,5812% lên 5,5219%. Vì vậy không được đọc confidence Train (ví dụ 49,43%) như tỷ lệ lỗi thực tế của nhà máy; Validation mới cho tỷ lệ theo nền tự nhiên (7,80%). Lift vẫn hữu ích để so sánh tương đối trong từng tập, nhưng không thay thế kiểm chứng nhân quả.
- **Apriori chỉ là liên kết thống kê:** không có thứ tự thời gian, không xét lô, loại sản phẩm hay tình trạng cảm biến; không được kết luận “tổ hợp trạm gây lỗi” hay can thiệp thiết bị chỉ dựa vào bảng này.

### 4.4. Vì sao mô hình chú ý các trạm này? Đối chiếu với độ quan trọng Gini

`results/study/models/importance.csv` lưu độ quan trọng Gini của mô hình RF100 (huấn luyện trên đủ 4.127 nhãn lỗi). Một số quan sát:

- Top 5: `L3_S32_observed` 0,073215; `L3_S33_observed` 0,059829; `route_frequency` 0,047016; `L3_S34_observed` 0,030921; `L3_S29_F3407` 0,026902. Tiếp theo: `L3_S29_F3351` 0,019249; `L3_S29_F3412` 0,018695; `station_count` 0,017970; `L1_S24_F1844` 0,017705; `L3_S29_F3339` 0,015899.
- Theo nhóm: 476 cảm biến chiếm tổng 0,696458; 5 chỉ số tóm tắt + `route_frequency` chiếm 0,108903; 50 cờ trạm chiếm 0,192653; 4 cờ dây chuyền chỉ 0,001986. Có **85 đặc trưng** độ quan trọng bằng 0 trong mô hình này.
- `L3_S33_observed` có Gini cao thứ hai (0,059829) dù tỷ lệ lỗi Validation tại `L3_S33` thấp hơn nền (1.105/222.902 = 0,4957%, lift 0,85). Điều này nhắc rằng **Gini đo mức hữu ích khi phân tách trong mô hình, không phải tỷ lệ lỗi biên**. Các đặc trưng tương quan (trạm, cờ trạm, tóm tắt, tuyến) chia sẻ độ quan trọng với nhau; Gini không xác lập nhân quả và không nên loại đặc trưng chỉ vì Gini thấp.
- Việc `L3_S32_observed` đứng đầu cả Gini lẫn tỷ lệ lỗi Validation là bằng chứng hội tụ có sức thuyết phục cho Q3, nhưng vẫn chỉ là **liên tưởng thống kê** cần kiểm chứng vận hành (lô, thời điểm, loại sản phẩm, tình trạng cảm biến).

**Bằng chứng mục 4:** `results/study/mining/train_stations.csv`, `validation_stations.csv`, `train_routes.csv`, `validation_routes.csv`, `support_grid.csv`, `rules.csv`; `results/study/models/importance.csv`; `results/study/figures/stations.png`, `importance.png`, `station_count.png`.

---

## 5. Phân tích 20 hồ sơ bất thường điển hình (M7, Q4)

### 5.1. Cách chọn 20 hồ sơ từ kết quả IF đã khóa

Nguồn là `results/study/final/cases.csv` (20 dòng), sinh từ `scores.parquet` của lần chấm Test cuối kỳ, không huấn luyện lại. Quy trình chọn đã cố định trước khi xem:

1. Dùng điểm IF của cấu hình đã khóa (`n_estimators=64`, `max_samples=512`, học từ 16.384 sản phẩm đạt) trên toàn bộ Test; giảm dần điểm, hòa thì giữ thứ tự dòng, được `rank` từ 1 đến 236.749.
2. Top 1% gồm `236.749 // 100 = 2.367` hồ sơ đầu; dự đoán dương nếu `rank ≤ 2.367`.
3. Chia 4 nhóm theo `(Response, dự đoán)`: TP (lỗi được gọi), FP (hàng đạt bị gọi), FN (lỗi bị bỏ sót), TN (hàng đạt bị bỏ qua). Trong mỗi nhóm, sắp theo hạng và lấy **5 vị trí cách đều** bằng `np.linspace(0, len(g) − 1, 5)`.
4. Với mỗi hồ sơ, ghi: điểm IF, hạng, lộ trình 50 cờ trạm, số phép đo quan sát được, số ô thiếu, hai phép đo có tỷ lệ `|giá trị − trung vị Train| / IQR` lớn nhất (IQR là Q3 − Q1 trên 74.739 dòng Train lấy mẫu, `results/study/mining/descriptive.csv`).

Đây là mẫu **có mục đích theo nhóm**, không phải mẫu ngẫu nhiên hay mẫu đại diện tỷ lệ: 5/20 hồ sơ mỗi nhóm là do thiết kế, không phải vì tỷ lệ lỗi hay tỷ lệ báo giả là 25%. Mẫu dùng để giải thích cơ chế đúng/sai (M7, Q4), không dùng để ước lượng độ chính xác toàn xưởng hay suy rộng khoảng tin cậy.

**Bảng 5.1.** Bốn nhóm hồ sơ và quy tắc lấy mẫu 5 vị trí cách đều theo hạng trong mỗi nhóm (IF, ngân sách 1% trên Test).

| Nhóm | Ý nghĩa | Số hồ sơ trong Test | 5 hạng được chọn | Khoảng điểm IF | Số hồ sơ lấy |
| --- | --- | ---: | --- | --- | ---: |
| **TP (1→1)** | Lỗi được gọi kiểm tra đúng | 20 | 555; 1.049; 1.416; 1.908; 2.367 | 0,425348–0,442534 | 5 |
| **FP (0→1)** | Hàng đạt bị gọi kiểm tra (báo giả) | 2.347 | 1; 588; 1.180; 1.774; 2.366 | 0,425352–0,496428 | 5 |
| **FN (1→0)** | Lỗi bị bỏ sót | 1.356 | 2.537; 53.415; 104.105; 166.265; 236.740 | 0,320823–0,424346 | 5 |
| **TN (0→0)** | Hàng đạt bị bỏ qua đúng | 233.026 | 2.368; 61.034; 119.646; 178.212; 236.749 | 0,319526–0,425340 | 5 |

### 5.2. Bảng 20 hồ sơ điển hình

Cột “Nhãn→Dự đoán” là `Response → pred`; “Số trạm” là số trạm có ít nhất một phép đo quan sát được; “Số đo / Thiếu” tính trên 968 cảm biến gốc. Tín hiệu nổi bật ghi theo dạng `cảm biến = giá trị (lệch bao nhiêu IQR so với trung vị Train)`.

**Bảng 5.2.** 20 hồ sơ bất thường điển hình (5 hồ sơ mỗi nhóm), xếp theo nhóm TP → FP → FN → TN và theo hạng tăng dần. Tín hiệu ghi dạng `cảm biến = giá trị (lệch IQR so với trung vị Train)`.

| ID | Nhóm (nhãn→dự đoán) | Hạng | Điểm IF | Số trạm | Số đo / thiếu | Tín hiệu nổi bật (2 phép đo) | Diễn giải ngắn |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 601871 | TP (1→1) | 555 | 0,442534 | 7 | 165 / 803 | L3_S30_F3799=−0,974 (lệch 246,75 IQR); L3_S30_F3764=−0,969 (lệch 245,25 IQR) | Được ưu tiên; kiểm tra cuối xác nhận lỗi. |
| 5178 | TP (1→1) | 1.049 | 0,435549 | 8 | 210 / 758 | L3_S30_F3799=−0,974 (lệch 246,75 IQR); L3_S30_F3764=−0,969 (lệch 245,25 IQR) | Được ưu tiên; kiểm tra cuối xác nhận lỗi. |
| 1036058 | TP (1→1) | 1.416 | 0,432090 | 16 | 112 / 856 | L0_S14_F390=0,067 (lệch 1,40 IQR); L0_S23_F671=0,194 (lệch 1,15 IQR) | Được ưu tiên; kiểm tra cuối xác nhận lỗi. |
| 1763393 | TP (1→1) | 1.908 | 0,428273 | 13 | 192 / 776 | L3_S30_F3799=−0,974 (lệch 246,75 IQR); L3_S30_F3764=−0,969 (lệch 245,25 IQR) | Được ưu tiên; kiểm tra cuối xác nhận lỗi. |
| 718242 | TP (1→1) | 2.367 | 0,425348 | 13 | 160 / 808 | L3_S30_F3799=−0,974 (lệch 246,75 IQR); L3_S30_F3764=−0,969 (lệch 245,25 IQR) | Được ưu tiên; kiểm tra cuối xác nhận lỗi. |
| 2169985 | FP (0→1) | 1 | 0,496428 | 18 | 175 / 793 | L1_S24_F1657=−0,008 (lệch 5,50 IQR); L1_S24_F1622=−0,008 (lệch 2,40 IQR) | Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép. |
| 1461646 | FP (0→1) | 588 | 0,441874 | 16 | 112 / 856 | L0_S15_F415=0,339 (lệch 1,40 IQR); L3_S45_F4124=0,209 (lệch 1,32 IQR) | Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép. |
| 2212875 | FP (0→1) | 1.180 | 0,434180 | 16 | 110 / 858 | L3_S47_F4143=−0,01 (lệch 2,50 IQR); L3_S44_F4115=0,196 (lệch 2,29 IQR) | Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép. |
| 1830605 | FP (0→1) | 1.774 | 0,429204 | 16 | 112 / 856 | L3_S49_F4211=0,205 (lệch 3,47 IQR); L3_S48_F4198=−0,058 (lệch 2,06 IQR) | Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép. |
| 1260540 | FP (0→1) | 2.366 | 0,425352 | 10 | 116 / 852 | L3_S41_F4016=−0,179 (lệch 2,54 IQR); L1_S24_F1667=0,073 (lệch 2,48 IQR) | Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép. |
| 1650602 | FN (1→0) | 2.537 | 0,424346 | 9 | 208 / 760 | L3_S30_F3799=−0,974 (lệch 246,75 IQR); L3_S30_F3764=−0,969 (lệch 245,25 IQR) | Có thể tín hiệu lỗi gần vùng sản phẩm đạt. |
| 456847 | FN (1→0) | 53.415 | 0,372410 | 8 | 210 / 758 | L1_S24_F1723=−0,263 (lệch 5,50 IQR); L1_S24_F1758=−0,118 (lệch 3,96 IQR) | Có thể tín hiệu lỗi gần vùng sản phẩm đạt. |
| 1623926 | FN (1→0) | 104.105 | 0,358149 | 13 | 190 / 778 | L0_S5_F114=−0,308 (lệch 1,88 IQR); L3_S29_F3345=−0,245 (lệch 1,45 IQR) | Có thể tín hiệu lỗi gần vùng sản phẩm đạt. |
| 1360783 | FN (1→0) | 166.265 | 0,346487 | 13 | 190 / 778 | L0_S11_F298=−0,312 (lệch 1,50 IQR); L0_S11_F302=−0,32 (lệch 1,41 IQR) | Có thể tín hiệu lỗi gần vùng sản phẩm đạt. |
| 608285 | FN (1→0) | 236.740 | 0,320823 | 7 | 161 / 807 | L1_S25_F2173=0,569 (lệch 3,64 IQR); L1_S25_F1953=0,042 (lệch 3,42 IQR) | Có thể tín hiệu lỗi gần vùng sản phẩm đạt. |
| 1774793 | TN (0→0) | 2.368 | 0,425340 | 11 | 130 / 838 | L1_S24_F1565=−0,277 (lệch 2,53 IQR); L1_S24_F1838=−0,277 (lệch 2,53 IQR) | Dưới ngưỡng ưu tiên; kết quả cuối là đạt. |
| 1392885 | TN (0→0) | 61.034 | 0,369651 | 13 | 192 / 776 | L3_S29_F3427=−0,422 (lệch 4,25 IQR); L0_S22_F556=0,178 (lệch 3,40 IQR) | Dưới ngưỡng ưu tiên; kết quả cuối là đạt. |
| 734889 | TN (0→0) | 119.646 | 0,354920 | 13 | 190 / 778 | L0_S10_F274=0,006 (lệch 3,00 IQR); L3_S30_F3754=−0,319 (lệch 2,15 IQR) | Dưới ngưỡng ưu tiên; kết quả cuối là đạt. |
| 1109631 | TN (0→0) | 178.212 | 0,344429 | 13 | 190 / 778 | L0_S11_F290=0,037 (lệch 1,77 IQR); L0_S11_F326=0,125 (lệch 1,39 IQR) | Dưới ngưỡng ưu tiên; kết quả cuối là đạt. |
| 1064847 | TN (0→0) | 236.749 | 0,319526 | 7 | 160 / 808 | L3_S30_F3494=0,02 (lệch 2,33 IQR); L3_S30_F3499=0,02 (lệch 2,33 IQR) | Dưới ngưỡng ưu tiên; kết quả cuối là đạt. |

Đối chiếu với ma trận nhầm lẫn của IF trên Test tại ngân sách 1%:

| TP | FP | FN | TN | Precision@1% | Recall@1% | Tổng bị gọi |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 2.347 | 1.356 | 233.026 | 0,845% | 1,4535% | 2.367 |

Như vậy trong 2.367 hồ sơ được ưu tiên kiểm tra, có tới **2.347 hàng đạt** (báo giả) và chỉ **20 lỗi**; ngược lại **1.356 lỗi** nằm ngoài top 1%. Bảng 20 hồ sơ cho thấy cụ thể cơ chế của cả hai phía.

### 5.3. Đọc theo bốn nhóm

#### 5.3.1. TP — 20 lỗi được gọi đúng (5 hồ sơ: 601871, 5178, 1036058, 1763393, 718242)

- Hạng 555–2.367, điểm 0,425348–0,442534. Cả 5 đều nằm trong top 1% và có nhãn lỗi thật.
- **Bốn trong năm hồ sơ** (601871, 5178, 1763393, 718242) cùng có hai tín hiệu mạnh nhất: `L3_S30_F3799 = −0,974` (lệch 246,75 IQR) và `L3_S30_F3764 = −0,969` (lệch 245,25 IQR). Giá trị lệch rất lớn theo đơn vị IQR, nhưng cần nhớ IQR của các cảm biến này rất nhỏ nên tỷ số bị phóng đại; không có đơn vị vật lý để nói mức lệch thực tế là bao nhiêu.
- Hồ sơ còn lại 1036058 (hạng 1.416) không có hai tín hiệu cực đoan đó; tín hiệu mạnh nhất chỉ là `L0_S14_F390 = 0,067` (1,40 IQR) và `L0_S23_F671 = 0,194` (1,15 IQR). Điều này cho thấy IF không chỉ dựa vào một cặp cảm biến cực đoan: điểm bất thường là tổng hợp của tổ hợp 536 đặc trưng (cảm biến, cờ trạm, số đo, tần suất lộ trình).
- Các hồ sơ TP có 7–16 trạm, 112–210 phép đo, thiếu 758–856 ô. Không có mẫu số đo hay số trạm nào tách được TP khỏi FP/TN một cách đơn giản.

#### 5.3.2. FP — hàng đạt bị gọi kiểm tra (5 hồ sơ: 2169985, 1461646, 2212875, 1830605, 1260540)

- Hạng 1–2.366, điểm 0,425352–0,496428. **Hồ sơ đứng đầu toàn bảng IF là một FP**: ID 2169985, điểm 0,496428, nhãn 0 nhưng bị gọi kiểm tra. Đây là minh chứng trực tiếp rằng “bất thường nhất” không đồng nghĩa “lỗi”.
- ID 2169985 có 18 trạm trên cả 4 dây chuyền, 175 phép đo, thiếu 793 ô (81,92%); tín hiệu mạnh nhất là `L1_S24_F1657 = −0,008` (5,50 IQR) và `L1_S24_F1622 = −0,008` (2,40 IQR). Giá trị tuyệt đối rất nhỏ (−0,008) nhưng lệch 5,50 IQR vì IQR của cảm biến nhỏ; đây là hồ sơ “hiếm về tổ hợp” chứ không phải vượt ngưỡng vật lý lớn.
- Các FP còn lại lệch chủ yếu 1,32–3,47 IQR: 1461646 (`L0_S15_F415 = 0,339`, 1,40 IQR; `L3_S45_F4124 = 0,209`, 1,32 IQR); 2212875 (`L3_S47_F4143 = −0,01`, 2,50 IQR; `L3_S44_F4115 = 0,196`, 2,29 IQR); 1830605 (`L3_S49_F4211 = 0,205`, 3,47 IQR; `L3_S48_F4198 = −0,058`, 2,06 IQR); 1260540 (`L3_S41_F4016 = −0,179`, 2,54 IQR; `L1_S24_F1667 = 0,073`, 2,48 IQR).
- Không FP nào có mức lệch hàng trăm IQR như bốn TP có cặp `L3_S30`; điểm IF cao của chúng đến từ tổ hợp nhiều trạm (10–18 trạm) và các đặc trưng lộ trình/đếm, cho thấy IF nhạy với **cấu trúc ghi nhận hiếm** chứ không chỉ với biên độ tín hiệu.

#### 5.3.3. FN — lỗi bị bỏ sót (5 hồ sơ: 1650602, 456847, 1623926, 1360783, 608285)

- Hạng 2.537–236.740, điểm 0,320823–0,424346. Trong đó 1650602 (hạng 2.537) là lỗi có hạng cao nhất bị bỏ sót, chỉ cách ngưỡng top 1% (hạng 2.367) **170 vị trí**; điểm 0,424346 so với điểm hạng 2.367 là 0,425348 (cách 0,001002).
- 1650602 có **đúng cặp tín hiệu cực đoan giống bốn TP** (`L3_S30_F3799 = −0,974`, 246,75 IQR; `L3_S30_F3764 = −0,969`, 245,25 IQR), 208 phép đo, 9 trạm, trong đó có `L3_S32`. Vì vậy không thể nói “cứ có tín hiệu mạnh này là IF bắt được”: điểm IF còn phụ thuộc tổ hợp trạm, các đặc trưng khác và độ sâu cô lập tổng thể; cùng một tín hiệu có thể nằm trên hoặc dưới ngưỡng.
- 456847 (hạng 53.415) có tín hiệu `L1_S24_F1723 = −0,263` (5,50 IQR) và `L1_S24_F1758 = −0,118` (3,96 IQR) — đáng chú ý nhưng vẫn bị xếp dưới ngưỡng.
- 1623926 (hạng 104.105) và 1360783 (hạng 166.265) chỉ lệch 1,41–1,88 IQR ở `L0_S5`, `L3_S29`, `L0_S11`; 608285 (hạng 236.740, gần cuối bảng) lệch 3,42–3,64 IQR ở `L1_S25_F2173 = 0,569` và `F1953 = 0,042`, với 161 phép đo và 7 trạm. Đây là các lỗi có biểu hiện đo lường gần vùng bình thường (hoặc không nổi bật trong không gian 536 đặc trưng đã chọn), nên IF xếp hạng thấp.

#### 5.3.4. TN — hàng đạt nằm dưới ngưỡng (5 hồ sơ: 1774793, 1392885, 734889, 1109631, 1064847)

- Hạng 2.368–236.749, điểm 0,319526–0,425340. Hồ sơ 1774793 ở hạng 2.368, điểm 0,425340: chỉ kém hồ sơ TP cuối cùng (718242, hạng 2.367, điểm 0,425348) **0,000008** và kém FP 1260540 (hạng 2.366, điểm 0,425352) **0,000012**. Ngưỡng top 1% cắt qua một vùng điểm gần như liên tục, nên vài hồ sơ sát ngưỡng gần như “được/không được” hoàn toàn do ngưỡng ngân sách chứ không phải do khác biệt bản chất rõ ràng.
- 1392885 (hạng 61.034) vẫn có tín hiệu khá mạnh `L3_S29_F3427 = −0,422` (4,25 IQR) và `L0_S22_F556 = 0,178` (3,40 IQR) nhưng là hàng đạt. Đây là bằng chứng trực tiếp rằng **lệch vài IQR chưa đủ để kết luận lỗi**.
- 734889 (hạng 119.646) và 1109631 (hạng 178.212) lệch 1,39–3,00 IQR; 1064847 (hạng cuối 236.749) có `L3_S30_F3494 = 0,02` và `L3_S30_F3499 = 0,02`, cùng lệch 2,33 IQR. Hai cảm biến này chính là cặp có tương quan **r = 1,000000** ở Tuần 1 (mục 1.4.3): tín hiệu bị lặp lại do hai cột gần như trùng nhau, không phải hai bằng chứng độc lập.

### 5.4. Trả lời M7 và Q4 từ 20 hồ sơ

- **Bất thường không đồng nghĩa lỗi:** trong top 1% IF có 2.347/2.367 hồ sơ là hàng đạt; hồ sơ điểm cao nhất (2169985) là hàng đạt; nhiều FP chỉ lệch vừa phải (1,3–5,5 IQR) hoặc có lộ trình trạm hiếm. IF đo độ “khác thường” so với phân phối 536 đặc trưng của 16.384 sản phẩm đạt, không đo xác suất lỗi. Cấu trúc ghi nhận (trạm nào được đo, bao nhiêu phép đo, lộ trình nào hiếm) chi phối điểm IF mạnh, trong khi phần lớn tổ hợp hiếm vẫn là biến thiên hợp lệ của quy trình.
- **Lỗi không nhất thiết bất thường:** 1.356 lỗi nằm ngoài top 1%; mẫu FN cho thấy có lỗi có tín hiệu yếu (1,4–3,6 IQR), có lỗi gần ngưỡng (1650602 hạng 2.537), và có lỗi rất thấp (608285 hạng 236.740). Nguyên nhân khả dĩ: biến thiên tự nhiên của cảm biến che tín hiệu lỗi; lỗi không biểu hiện ở các cảm biến đã chọn; đặc trưng lộ trình/trung vị làm mất thông tin cục bộ; hoặc nhãn `Response` phản ánh kiểm tra cuối không hoàn toàn đồng nhất với bất thường số.
- **Ngưỡng top-k tạo tính giả tạo:** hạng 2.366 (FP), 2.367 (TP), 2.368 (TN) có điểm 0,425352; 0,425348; 0,425340 — chênh nhau vài phần triệu. Vì vậy “đúng/sai” tại ranh giới 1% là do ngân sách kiểm tra cắt danh sách, cần đọc kèm điểm và chi phí, không nên tuyệt đối hóa.
- **Giới hạn của phân tích 20 hồ sơ:** chọn 5 hồ sơ mỗi nhóm theo hạng cách đều, không phải mẫu ngẫu nhiên; tín hiệu là tỷ lệ theo IQR nên bị phóng đại khi IQR nhỏ; dữ liệu ẩn danh không có đơn vị, thứ tự thời gian, nguyên nhân hay xác nhận kỹ thuật của từng hồ sơ. Cần đối chiếu phiếu kiểm tra cuối, mã lô, lịch sử trạm nếu muốn kết luận nguyên nhân.

**Bằng chứng mục 5:** `results/study/final/cases.csv`; `results/study/final/scores.parquet`; `results/study/prepare/processor.joblib`; `results/study/mining/descriptive.csv`; `results/study/prepare/features.csv`.

---

## 6. Trả lời trực tiếp bốn câu hỏi khai phá dữ liệu (Q1–Q4)

### 6.1. Q1 — Chỉ học từ sản phẩm đạt thì phát hiện được bao nhiêu sản phẩm lỗi trong top 1%?

**Câu hỏi đề cương:** “Chỉ học từ sản phẩm đạt thì phát hiện được bao nhiêu sản phẩm lỗi trong top 1%?”

**Trả lời ngắn:** Rất ít. Trên Test ở ngân sách 1% (2.367 sản phẩm bị gọi kiểm tra), IF bắt **20 lỗi** (0,845% trong top 1%; 1,4535% tổng số lỗi), LOF bắt **12 lỗi** (0,507%; 0,8721%), trong khi xếp ngẫu nhiên bắt 15 lỗi (0,634%; 1,090%). Cả hai mô hình học từ sản phẩm đạt đều **chưa đủ tin cậy để tự động loại hàng**; IF nhỉnh hơn ngẫu nhiên 5 lỗi, LOF còn kém ngẫu nhiên 3 lỗi tại 1%.

**Số liệu chi tiết (Validation và Test):**

| Tập / ngân sách | Mô hình | TP | Precision@k | Recall@k | MCC | Lift | AP | PR-AUC | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation 1% (`k=2.367`) | Random | 14 | 0,5915% | 1,0174% | 0,000136 | 1,018 | 0,006065 | 0,006023 | 0,506019 |
| Validation 1% | IF (512) | 14 | 0,5915% | 1,0174% | 0,000136 | 1,018 | 0,006224 | 0,006198 | 0,528538 |
| Validation 1% | LOF (35) | 16 | 0,6760% | 1,1628% | 0,001253 | 1,163 | 0,007562 | 0,007526 | 0,569042 |
| Test 1% (`k=2.367`) | Random | 15 | 0,6337% | 1,0901% | 0,000694 | 1,090 | 0,005982 | 0,005967 | 0,506967 |
| Test 1% | **IF (512)** | **20** | **0,8450%** | **1,4535%** | **0,003487** | **1,454** | **0,006451** | **0,006434** | **0,538725** |
| Test 1% | **LOF (35)** | **12** | **0,5070%** | **0,8721%** | **−0,000981** | **0,872** | **0,007815** | **0,007797** | **0,584963** |

Theo ba ngân sách trên Test (số lỗi bắt được):

| Mô hình | 0,5% (`k=1.183`) | 1% (`k=2.367`) | 2% (`k=4.734`) |
| --- | ---: | ---: | ---: |
| Random | 6 | 15 | 29 |
| IF | 6 | 20 | 28 |
| LOF | 4 | 12 | 28 |

**Điều phải nói kèm (rất quan trọng về phương pháp):**
- Cả IF và LOF **không dùng nhãn khi fit**; chúng chỉ thấy 16.384/2.048 sản phẩm đạt của Train. Tuy nhiên, **siêu tham số** (`max_samples` 128 vs 512; `n_neighbors` 15 vs 35) được chọn trên Validation có dùng nhãn lỗi ở ngân sách 1% (ưu tiên số lỗi/precision, hòa mới đến AP). Vì vậy phát biểu chính xác là “mô hình học từ sản phẩm đạt, bước chọn cấu hình có giám sát một phần bằng Validation”; không được gọi toàn bộ quy trình là “hoàn toàn không giám sát, không bao giờ thấy nhãn”.
- Trên Validation, IF 14 và LOF 16 gần nhau; nhưng Validation đã được dùng để chọn cấu hình nên **Test mới là con số báo cáo cuối kỳ**: IF 20, LOF 12.
- **Chỉ số xếp hạng toàn miền không đồng nghĩa hiệu quả top-k:** LOF có AP/PR-AUC/ROC-AUC cao hơn IF trên Test (0,007815/0,007797/0,584963 so với 0,006451/0,006434/0,538725) nhưng tại top 1% lại chỉ bắt 12 lỗi so với 20 của IF. Đây là bài học: ở lớp cực hiếm, thứ hạng trung bình toàn dải có thể khác thứ hạng ở vùng cắt ngân sách.
- Ở 2% IF/LOF (28 lỗi) còn kém ngẫu nhiên (29 lỗi), cho thấy lợi thế nếu có chỉ nhỏ và không ổn định.

### 6.2. Q2 — Cần bao nhiêu nhãn lỗi để phân lớp vượt phát hiện bất thường?

**Câu hỏi đề cương:** “Cần bao nhiêu nhãn lỗi để phân lớp vượt phát hiện bất thường?”

**Trả lời ngắn:** Trong lưới đã thử, **chỉ cần 412 nhãn lỗi Train (mức 10%)** là Random Forest đã vượt rất xa cả IF và LOF: trên Test 1%, RF10 bắt **238 lỗi** so với IF 20 và LOF 12 (hơn IF 11,9 lần, hơn LOF 19,8 lần; Precision 10,05%, Recall 17,30%, MCC 0,1252). Đây là **mức thấp nhất đã thử và đã thắng**, không phải ngưỡng tối thiểu tuyệt đối: chưa thử dưới 10% nên không thể nói “cần đúng 412 nhãn” hay “dưới 412 sẽ không được”.

**Đường cong nhãn (cùng cấu hình RF, cùng seed 42, các tập lỗi lồng nhau):**

| Mức nhãn lỗi | Số nhãn | Tổng dòng Train | Validation 1% TP | Test 1% TP | Test 1% Precision | Test 1% Recall | Test 1% MCC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 412 | 71.024 | 205 | 238 | 10,0549% | 17,2965% | 0,125244 |
| 25% | 1.031 | 71.643 | 267 | 299 | 12,6320% | 21,7297% | 0,159314 |
| 50% | 2.063 | 72.675 | 288 | 314 | 13,2657% | 22,8198% | 0,167692 |
| 100% | 4.127 | 74.739 | 291 | 320 | 13,5192% | 23,2558% | 0,171043 |

**Lợi ích biên giảm nhanh (Test 1%, từ bảng trên):**
- 10% → 25%: thêm 619 nhãn, bắt thêm **61 lỗi** (238 → 299); hiệu suất biên 0,0985 lỗi/nhãn.
- 25% → 50%: thêm 1.032 nhãn, bắt thêm **15 lỗi** (299 → 314); 0,0145 lỗi/nhãn.
- 50% → 100%: thêm 2.064 nhãn, bắt thêm **6 lỗi** (314 → 320); 0,0029 lỗi/nhãn.
- Cùng xu hướng trên Validation: 205 → 267 → 288 → 291; Train AP giảm dần (0,689 → 0,502 → 0,449 → 0,440) vì càng nhiều nhãn mô hình càng ít học thuộc, trong khi Validation vẫn tăng.

**Độ nhạy theo seed chọn nhãn (Validation, RF cố định):**
- 10%: seed 42/43/44 cho 205/223/190 lỗi (khoảng 190–223; trung bình 206,0) — seed xấu nhất vẫn cách IF/LOF (14–16) rất xa.
- 25%: 267/274/282 (trung bình 274,3); 50%: 288/295/283 (trung bình 288,7).
- 100%: chỉ có một tập lỗi duy nhất (toàn bộ 4.127 lỗi), nên chỉ báo cáo seed 42 = 291; không được trình bày như ba lần chạy độc lập.

**Điều phải nói kèm:** 1.376 nhãn Validation và 1.376 nhãn Test là chi phí đánh giá/chọn, không nằm trong ngân sách nhãn huấn luyện 412–4.127; “412 nhãn” là nhãn lỗi Train, vẫn cần 70.612 sản phẩm đạt đã biết (không tốn nhãn lỗi nhưng cần dữ liệu đạt). Không có chi phí gán nhãn, chi phí kiểm tra hay tổn thất bỏ sót nên chưa thể kết luận mức 10% hay 100% là tối ưu kinh tế.

### 6.3. Q3 — Trạm hoặc lộ trình nào gắn với tỷ lệ lỗi cao?

**Trả lời ngắn:** Trên Validation (nền 0,5812%), **`L3_S32`** là trạm có tỷ lệ lỗi cao nhất và vượt trội: **227/4.880 = 4,6516%** (lift 8,00; 16,50% tổng lỗi Validation), nhưng chỉ phủ 2,06% sản phẩm. Các trạm còn lại cao hơn nền ở mức nhẹ: `L3_S38` 45/5.542 = 0,8120% (lift 1,40); `L1_S24` 293/36.774 = 0,7968% (1,37); `L2_S26` 336/45.608 = 0,7367% (1,27); `L2_S27` 154/24.253 = 0,6350% (1,09). Ở mức lộ trình, lộ trình có tỷ lệ cao nhất trong nhóm `n ≥ 500` là `L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37`: 14/1.095 = **1,2785%** (lift 2,20). Apriori cho thấy các tổ hợp chứa `L3_S32` kèm `L1_S24`, `L2_S26`, `L3_S36` có tỷ lệ lỗi Validation cao nhất: `L1_S24 + L2_S26 + L3_S32` 50/518 = **9,65%** (lift 16,61); `L1_S24 + L3_S32 + L3_S36` 27/346 = **7,80%** (lift 13,43).

**Bằng chứng chính:** mục 4.1–4.3; `validation_stations.csv`, `validation_routes.csv`, `rules.csv`. Diễn giải chi tiết:
- `L3_S32` chỉ có một cảm biến `L3_S32_F3850`; độ phủ rất thấp (4.880/236.750 = 2,06%) nên đây là tín hiệu của một nhóm nhỏ, có thể là lộ trình/điều kiện ghi nhận đặc thù. Không được nói “trạm S32 gây lỗi” hay “mọi sản phẩm qua S32 đều lỗi”.
- `L3_S38` (`L3_S38` có 3 cảm biến, độ phủ 2,34%) và các trạm L1/L2 có độ phủ lớn (10–19%) nhưng mức nâng chỉ 1,1–1,4 lần; ý nghĩa thực tế nhỏ và có thể do nhiều yếu tố đi kèm (loại sản phẩm, lô, tuyến).
- Luật Apriori có lift lớn nhưng support rất nhỏ: luật mạnh nhất chỉ khớp 27–50 lỗi Validation trên 236.750 sản phẩm; không cộng hits giữa các luật vì trùng sản phẩm. Train có nền lỗi 5,52% do lấy mẫu nên confidence Train cao hơn nhiều so với Validation; chỉ đọc Validation cho tỷ lệ tự nhiên.
- Chỉ là **tương quan quan sát**, chưa kiểm chứng lô, thời gian, loại sản phẩm hay tình trạng cảm biến. Hướng kiểm chứng: đối chiếu danh sách sản phẩm lỗi có `L3_S32` với phiếu kiểm tra cuối, mã lô, lịch sử hiệu chuẩn cảm biến `L3_S32_F3850`.

### 6.4. Q4 — Vì sao có những bất thường không phải là lỗi, và lỗi không bất thường?

**Trả lời ngắn:**
1. **Bất thường không phải lỗi** vì IF/LOF đo mức “hiếm/khác thường” thống kê so với tập tham chiếu sản phẩm đạt, không đo xác suất lỗi. Trên Test 1%, IF gọi 2.367 sản phẩm nhưng chỉ 20 là lỗi, 2.347 là hàng đạt; hồ sơ điểm cao nhất (ID 2169985) là hàng đạt. Nhiều hàng đạt có lộ trình trạm hiếm, số phép đo khác thường hoặc lệch vừa phải 1,3–5,5 IQR vẫn nằm trong biến thiên cho phép. IF còn bị chi phối bởi cấu trúc ghi nhận (trạm nào có mặt, bao nhiêu phép đo, tần suất lộ trình) và các tương quan giữa 536 đặc trưng.
2. **Lỗi không bất thường** vì 1.356/1.376 lỗi nằm ngoài top 1% IF. Mẫu FN cho thấy lỗi có thể chỉ lệch yếu (1,4–3,6 IQR), hoặc có tín hiệu mạnh nhưng vẫn bị xếp dưới ngưỡng do tổ hợp đặc trưng khác (ID 1650602 hạng 2.537 có đúng cặp tín hiệu `L3_S30` cực đoan như bốn TP). Ngoài ra, lỗi có thể không biểu hiện ở 968 cảm biến số, bị che bởi biến thiên quy trình, bị mất khi điền trung vị/chọn 476 cảm biến, hoặc nhãn `Response` phản ánh tiêu chí kiểm tra cuối khác với khái niệm bất thường số.
3. **Ngưỡng ngân sách tạo biên giả:** ba hồ sơ quanh mốc top 1% (ID 1260540 FP hạng 2.366; 718242 TP hạng 2.367; 1774793 TN hạng 2.368) chỉ cách nhau 0,000004 và 0,000008 điểm IF (0,425352; 0,425348; 0,425340). Tại biên, việc “là lỗi hay không” gần như do cắt danh sách, không phải do khác biệt bản chất.

**Hệ quả thực hành:** không dùng IF/LOF để tự động loại sản phẩm; chỉ có thể dùng như tín hiệu cảnh báo/ưu tiên kiểm tra, kèm kiểm chứng kỹ thuật. Muốn phân biệt tốt hơn cần nhãn lỗi (như RF) và/hoặc dữ liệu thời gian, lô, nguyên nhân, đơn vị vật lý.

**Bằng chứng Q4:** mục 5; `results/study/final/cases.csv`; `results/study/final/budgets.csv`; `results/study/mining/validation_stations.csv`.

---

## 7. Đối chiếu với đề cương DM26-12 và khung báo cáo 7 chương

### 7.1. Ma trận M1–M7 (và phần mở rộng Apriori)

Bảng dưới đối chiếu từng mục tiêu trong đề cương DM26-12 với việc đã làm và bằng chứng đã khóa. Cột “Trạng thái” phản ánh mức độ có sản phẩm/bằng chứng kỹ thuật, không phải điểm rubric; `PROGRESS.md` ghi nhận các mốc M1–M7 và Apriori đều PASS ở đợt nghiệm thu kỹ thuật, trong khi TC1–TC8 (quy đổi điểm theo rubric) **NOT VERIFIED** và xác nhận cá nhân **BLOCKED**.

| Mã | Yêu cầu đề cương (tóm tắt) | Cách đã thực hiện | Bằng chứng chính | Trạng thái / điều phải nói |
| --- | --- | --- | --- | --- |
| **M1** | Đọc `train_numeric` theo khối; chọn tập con gồm toàn bộ sản phẩm lỗi và mẫu ngẫu nhiên sản phẩm đạt; giữ một tập test nguyên tỷ lệ lỗi thật. | Đọc 2 lượt theo khối 5.000 dòng; kiểm tra `Id`/`Response`; phân tầng 60/20/20 theo từng lớp (seed 42, phần dư lớn nhất) trước khi lấy mẫu; giữ toàn bộ 4.127 lỗi Train và 70.612 đạt (10% hàng đạt Train); Validation 236.750, Test 236.749 giữ tỷ lệ lỗi thật 0,5812%. | `src/week1.py`; `data/processed/week1/summary.json`; `results/study/audit/audit.json`; `PROGRESS.md` mục Tuần 1. | **Đạt.** 3 tệp Parquet đã đối chiếu; 0 `Id` trùng, 0 giao tập. Test đã từng được dùng ở vòng Tuần 2 ban đầu nên không còn là holdout “chưa từng thấy” theo nghĩa lịch sử. |
| **M2** | Giảm chiều: loại cột thiếu >95%; tạo đặc trưng lộ trình (sản phẩm đi qua trạm nào) từ mẫu giá trị thiếu. | `MedianRoute` chỉ fit trên 70.612 sản phẩm đạt của Train: giữ 476/968 cảm biến có ≥5% quan sát trên hàng đạt (loại cột thiếu >95% theo tập tham chiếu), điền bằng trung vị đạt; `RouteFeatures` tạo 50 cờ trạm trước khi điền, thêm 4 cờ dây chuyền, 5 chỉ số tóm tắt và `route_frequency` (2.289 mẫu trạm đạt) → **536 đặc trưng**. | `src/study_data.py`; `src/feature_engineering.py`; `results/study/prepare/schema.csv`, `features.csv`, `before.csv`, `after.csv`. | **Đạt.** Không dùng Validation/Test để fit bộ biến đổi. Trên toàn CSV có 492/968 cột thiếu >95%; trên 70.612 hàng đạt Train còn 476 cột đủ ngưỡng. Không điền 0 vì 0 là giá trị đo hợp lệ. |
| **M3** | Phát hiện bất thường: Isolation Forest và LOF (hoặc One-Class SVM trên dữ liệu đã giảm chiều), huấn luyện chỉ trên sản phẩm đạt. | IF: 64 cây, `max_samples=512`, học từ 16.384 hàng đạt. LOF: `n_neighbors=35`, `novelty=True`, PCA 8 chiều sau chuẩn hóa, học từ 2.048 hàng đạt. Không dùng nhãn khi fit; chọn siêu tham số trên Validation 1% (IF: 128 và 512 đều 14 lỗi, AP chọn 512; LOF: `k=35` 16 lỗi so với `k=15` 13 lỗi). | `src/isolation_forest.py`; `src/lof.py`; `src/study_models.py`; `results/study/models/trials.csv`, `lock.json`, `validation.csv`; `results/study/final/budgets.csv`. | **Đạt theo nghĩa học từ hàng đạt.** Phải công khai: bước chọn siêu tham số dùng nhãn Validation tại ngân sách 1%; Validation không còn là ước lượng khách quan cho cấu hình đã chọn; Test 1%: IF 20 lỗi, LOF 12 lỗi. Không thử One-Class SVM (đề cho phép IF/LOF/OCSVM). |
| **M4** | Phân lớp: Random Forest hoặc Gradient Boosting có `class_weight`, cùng tập đặc trưng với phát hiện bất thường. | Random Forest `n_estimators=48`, `max_depth=10`, `min_samples_leaf=6`, `class_weight="balanced"`, cùng 536 đặc trưng. So 2 cấu hình tại 10% nhãn; chọn A (205 lỗi Validation) thay B (143 lỗi, AP Train 0,973 so với Validation 0,035 — quá khớp). Khóa cấu hình, huấn luyện ở 4 mức nhãn. | `src/study_models.py`; `results/study/models/trials.csv`, `lock.json`, `importance.csv`; `results/study/final/budgets.csv`. | **Đạt.** Đề cho phép chọn RF hoặc GB; nhóm chọn RF, không thử GB. `class_weight="balanced"` làm điểm RF không phải xác suất hiệu chuẩn; chỉ dùng xếp hạng. |
| **M5** | So sánh ở kịch bản kiểm tra 0,5%, 1%, 2% sản phẩm: Precision@k, Recall@k; cùng PR-AUC, MCC. | Chấm 7 mô hình (Random, IF, LOF, RF10/25/50/100) × 3 ngân sách = 21 dòng Test; `k = floor(N × budget)`; tính Precision@k, Recall@k, Lift, MCC trên quyết định top-k, AP, PR-AUC, ROC-AUC. | `results/study/final/budgets.csv`; `src/study_models.py::assess`; `results/study/figures/budgets.png`, `pr.png`. | **Đạt.** Không dùng Accuracy; mọi Precision/Recall báo cáo trên Validation/Test có tỷ lệ thật, không tính trên Train đã lấy mẫu. |
| **M6** | Thí nghiệm số lượng nhãn: phân lớp với 10%, 25%, 50%, 100% nhãn lỗi; tìm điểm phân lớp vượt phát hiện bất thường. | `label_rows` giữ nguyên 70.612 hàng đạt, lấy tập con lỗi bằng hoán vị seed 42: 412 / 1.031 / 2.063 / 4.127 nhãn (lồng nhau); giữ cấu hình RF đã chọn; Validation và Test vẫn đủ 1.376 lỗi. Độ nhạy seed 42–44 ở 10/25/50%; 100% chỉ một tập lỗi. | `results/study/models/validation.csv`; `results/study/final/budgets.csv`; `results/study/sensitivity/validation_seeds.csv`; `results/study/figures/labels.png`; `results/study/models/lock.json`. | **Đạt.** Ngay mức thấp nhất 10% (412 lỗi), RF10 đã vượt IF/LOF (Test 238 so với 20/12; Validation 205 so với 14/16). Chưa thử dưới 10%; không khẳng định 412 là mức tối thiểu tuyệt đối. Lợi ích biên giảm nhanh. |
| **M7** | Phân tích 20 bất thường điển hình: trạm, lộ trình; bất thường nào là lỗi, bất thường nào không. | Chọn 5 hồ sơ cách đều theo hạng trong mỗi nhóm TP/FP/FN/TN của IF top 1% Test (20 dòng); ghi trạm, lộ trình, số đo, số thiếu, 2 tín hiệu lệch IQR; phân tích theo nhóm ở mục 5; dùng trả lời Q4. | `results/study/final/cases.csv`; `src/study_mining.py::cases`; `results/study/mining/descriptive.csv`; `results/study/prepare/processor.joblib`. | **Đạt.** Mẫu có mục đích theo nhóm, không đại diện tỷ lệ; tín hiệu IQR bị phóng đại khi IQR nhỏ; không có nguyên nhân/thời gian. |
| **Mở rộng** | Apriori (tùy chọn): tổ hợp trạm gắn với lỗi. | Bitset 50 cờ trạm trên Train 74.739 dòng; xét tổ hợp 1–3 trạm; lọc theo support/hits ≥75, antecedent ≥100, lift >1, confidence cải thiện >0,2 điểm % so với nền và mọi tiền đề con; chọn top 15 theo Train, kiểm chứng Validation. | `src/study_mining.py::associations`; `results/study/mining/rules.csv`, `support_grid.csv`, `validation_stations.csv`. | **Đạt phần mở rộng.** Không bắt buộc; support rất nhỏ; Train có nền lỗi 5,52% do lấy mẫu nên confidence Train không phải tỷ lệ thật; chỉ là liên kết thống kê, không nhân quả. |

### 7.2. Đối chiếu yêu cầu thực nghiệm bắt buộc và sản phẩm đầu ra

| Yêu cầu trong đề cương | Kết quả/định vị trong báo cáo | Bằng chứng |
| --- | --- | --- |
| Bảng so sánh phát hiện bất thường và phân lớp ở 3 ngân sách kiểm tra | Bảng 3.4 (21 dòng Test); bảng tóm tắt 4 nhóm ở mục 0.1 và 6.1–6.2 | `results/study/final/budgets.csv`; `results/study/figures/budgets.png` |
| Đồ thị hiệu năng theo tỷ lệ nhãn lỗi (10–100%) | Mục 3.3, 3.4, 3.6; bảng 4 mức nhãn | `results/study/figures/labels.png`; `results/study/models/validation.csv`; `results/study/final/budgets.csv`; `results/study/sensitivity/validation_seeds.csv` |
| Bảng tỷ lệ lỗi theo lộ trình phổ biến | Mục 4.2 (bảng lộ trình tiêu biểu, nêu rõ lộ trình phổ biến nhất và lộ trình rủi ro cao khi `n ≥ 500`) | `results/study/mining/train_routes.csv`; `validation_routes.csv` |
| Bảng 20 bất thường điển hình có diễn giải | Mục 5.2; phụ lục A (lộ trình đầy đủ 20 hồ sơ) | `results/study/final/cases.csv`; `results/study/prepare/features.csv` |
| Khuyến nghị chọn cách tiếp cận theo mức sẵn có của nhãn | Mục 8.2 (khuyến nghị); kết luận ở mục 8.1, giới hạn ở 8.3, hướng phát triển ở 8.4 | Bằng chứng tổng hợp từ mục 3, 6, 8 |
| Chỉ số đánh giá: Precision@k, Recall@k, PR-AUC, MCC; giải thích vì sao Accuracy gây hiểu lầm | Mục 0.2, 0.3, 2.3–2.5, 3.3–3.4 | `results/study/final/budgets.csv`; `src/study_models.py::assess` |
| Mô hình bất thường không thấy nhãn khi huấn luyện; phải nói rõ nếu dùng nhãn để chọn tham số | Mục 2.2–2.3, 2.8, 6.1, 8.1 | `results/study/models/trials.csv`; `lock.json` |
| Không đánh giá trên tập lấy mẫu cân bằng | Mọi Precision/Recall báo cáo trên Validation/Test giữ tỷ lệ thật; Train 5,52% chỉ để huấn luyện | `results/study/audit/audit.json`; `budgets.csv`; `validation.csv` |
| Không điền thiếu bằng 0; giữ thông tin “không qua trạm/có quan sát” | `RouteFeatures` tạo 50 cờ trạm trước khi điền; điền bằng trung vị trên hàng đạt; `route_frequency` tính trên hàng đạt | Mục 2.1; `src/feature_engineering.py`; `before.csv`/`after.csv` |

### 7.3. Đối chiếu khung báo cáo 7 chương (đề cương Phần 4)

Bản khóa `reports/final/ban_nop/Bao_cao.docx` (và PDF, PPTX, manifest) đã có 7 chương, 20 trang A4, 7 bảng, 9 hình, tài liệu tham khảo [1]–[4] và khai báo AI; báo cáo Tuần 1–3 này **không sửa** bản khóa mà cung cấp chi tiết triển khai, số liệu và ánh xạ để rà soát. Bảng dưới đối chiếu yêu cầu từng chương với tài liệu hiện có:

| Chương (độ dài gợi ý) | Nội dung bắt buộc theo đề cương | Vị trí/tài liệu tương ứng | Hiện trạng và việc cần rà soát |
| --- | --- | --- | --- |
| **1. Giới thiệu bài toán** (1–2 trang) | Bối cảnh, người dùng tri thức, mục tiêu khai phá, câu hỏi khai phá dữ liệu (theo mục D), phạm vi. | Mục 0 (tóm tắt, câu hỏi Q1–Q4); mục 1 (Tuần 1); mục 6 (trả lời Q1–Q4); bản cuối kỳ chương 1. | Đã có bối cảnh, người dùng (kỹ sư chất lượng, quản lý sản xuất), mục tiêu M1–M7, Q1–Q4, phạm vi Bosch `train_numeric.csv`. Cần kiểm tra bản PDF/Word có nêu đúng “người dùng tri thức” như đề cương. |
| **2. Tổng quan dataset và nghiên cứu liên quan** (2–3 trang) | Nguồn, giấy phép, ngày tải, cấu trúc (sơ đồ quan hệ nếu nhiều bảng), từ điển dữ liệu; tối thiểu 3 tài liệu liên quan có trích dẫn. | Mục 1.1 (cấu trúc 1 tệp, 970 cột, 4 dây chuyền/50 trạm); phần Tài liệu tham khảo ([1]–[6]); bản cuối kỳ có [1]–[4]. | **Cần rà soát:** bản Word trích xuất chưa thấy ngày tải và câu chữ giấy phép/quy tắc sử dụng (chỉ có nguồn Kaggle [1] và liên kết `/rules`); nên bổ sung ngày tải thực tế và điều khoản sử dụng nếu giảng viên yêu cầu. Dữ liệu 1 bảng nên không cần sơ đồ quan hệ nhiều bảng; từ điển trường có trong bản cuối kỳ (Bảng 1). Tài liệu liên quan: đã có 4 tài liệu [1]–[4] trong bản cuối kỳ, đủ mức tối thiểu 3; báo cáo này thêm [5]–[6] cho Apriori/scikit-learn. |
| **3. Tiền xử lý và EDA** (3–5 trang) | Bảng vấn đề chất lượng và cách xử lý; 5–8 biểu đồ, mỗi biểu đồ kèm nhận định; quyết định rút ra từ EDA. | Mục 1.3–1.5 (hồ sơ thiếu, độ phủ trạm, ngoại lệ, tương quan), mục 2.1 (xử lý), mục 2.6 (bản lịch sử); 16 ảnh nguồn trong `results/study/figures/` kèm `captions.json`; bản cuối kỳ có 9 hình tổng thể. | Nội dung EDA và quyết định đã đầy đủ trong tài liệu Tuần 1–3; **cần rà soát** số biểu đồ bố trí trong riêng Chương 3 của bản cuối kỳ so với yêu cầu 5–8 biểu đồ kèm nhận định (đề cương không yêu cầu dùng hết 16 ảnh nguồn). Bảng vấn đề chất lượng → xử lý có thể tóm tắt ở phụ lục B. |
| **4. Phương pháp khai phá dữ liệu** (2–4 trang) | Nguyên lý các thuật toán đã dùng (bằng lời và công thức chính), lý do chọn, sơ đồ quy trình. | Mục 2.1–2.2 (MedianRoute, IF, LOF), mục 3.1 (RF, `class_weight`), mục 4.3 (Apriori), phụ lục C (công thức chính), mục 7.4 (sơ đồ quy trình). | Đã có lời giải thích, tham số, lý do chọn và sơ đồ chữ; phụ lục C bổ sung công thức IF/LOF/RF/Apriori/MCC/AP. Cần kiểm tra bản cuối kỳ đã có đủ công thức chính chưa. |
| **5. Thực nghiệm và đánh giá** (3–5 trang) | Thiết lập (chia dữ liệu, tham số, môi trường), chỉ số và lý do chọn, bảng kết quả, các thực nghiệm bắt buộc của đề. | Mục 1.2 (chia), 1.2.3 (thời gian/bộ nhớ), 2.2–2.3, 3.1–3.4 (tham số, kết quả), 3.5–3.6 (chi phí biên, độ nhạy), 7.2 (đối chiếu thực nghiệm bắt buộc). | Đã có chia tập, tham số, kết quả 21 dòng Test, 3 ngân sách, 4 mức nhãn, độ nhạy seed. Môi trường chạy hiện tại ghi nhận Python 3.11.18, scikit-learn 1.9.1, pandas 2.3.3, NumPy 2.4.6 (kiểm tra tại máy); manifest lưu SHA-256 đầu vào/đầu ra, thời gian và peak RSS; cần kiểm tra bản cuối kỳ có nêu môi trường và thời gian chạy chưa. |
| **6. Phân tích kết quả** (3–5 trang) | Trả lời từng câu hỏi khai phá dữ liệu bằng số liệu; tri thức rút ra; phân tích lỗi hoặc trường hợp điển hình; giới hạn. | Mục 4 (trạm/lộ trình/Apriori), mục 5 (20 hồ sơ), mục 6 (Q1–Q4), mục 8.3 (giới hạn). | Đã trả lời trọn Q1–Q4 kèm số liệu, phân tích 20 hồ sơ, trạm/lộ trình/luật. Giới hạn được nêu riêng và trong từng mục. Đây là phần báo cáo Tuần 1–3 bổ sung chi tiết nhiều nhất so với bản cuối kỳ. |
| **7. Kết luận và hướng phát triển** (1 trang) | Tóm tắt đóng góp, câu trả lời chính, hạn chế, hướng phát triển cụ thể. | Mục 8.1 (kết luận Tuần 1–3), 8.3 (giới hạn), 8.4 (7 hướng phát triển); bản cuối kỳ chương 7. | Đã có tóm tắt đóng góp, câu trả lời Q1–Q4 dạng ngắn, hạn chế và 7 hướng phát triển cụ thể. |
| **Phụ lục** (không giới hạn) | Phân công, khai báo AI, nhật ký tuần, bảng bổ sung. | Phụ lục A (lộ trình 20 hồ sơ), phụ lục B (khai báo AI, nhật ký Tuần 1–3, danh mục bằng chứng), phụ lục C (công thức). | **Cần bổ sung/không tự bịa:** bảng phân công và nhật ký xác nhận trong bản cuối kỳ đang là `[Bổ sung]`; `PROGRESS.md` ghi “BLOCKED · Xác nhận cá nhân” — cần tên thành viên, tỷ lệ đóng góp, ngày và chữ ký do người có trách nhiệm xác nhận. Báo cáo Tuần 1–3 không thay thế bảng phân công chính thức. |

**Các sản phẩm bàn giao khác (theo đề cương):** báo cáo PDF/Word (đã khóa, 20 trang A4, Times New Roman 13, giãn dòng 1,3, 7 bảng, 9 hình); mã nguồn notebook và `src/`; README hướng dẫn tải dữ liệu, môi trường, thứ tự chạy, thời gian ước tính; kết quả trong `results/`; slide `Thuyet_trinh.pptx` (12 slide kèm ghi chú theo `PROGRESS.md`); minh chứng đóng góp (đang chờ xác nhận). Các tệp khóa trong `reports/final/ban_nop/` **không bị thay đổi** bởi báo cáo này.

### 7.4. Sơ đồ quy trình đã thực hiện

```text
data/raw/train_numeric.csv (1.183.747 dòng × 970 cột; 6.879 lỗi = 0,5811%)
│
├─ Lượt đọc 1: chỉ Id + Response, khối 5.000 dòng; kiểm tra Id duy nhất, nhãn ∈ {0,1}
├─ Phân tầng 60/20/20 theo lớp (seed 42, phần dư lớn nhất)
│    ├─ Train đầy đủ: 706.121 đạt + 4.127 lỗi
│    │    └─ lấy 70.612 đạt (10%) + giữ toàn bộ 4.127 lỗi
│    │       → train.parquet: 74.739 dòng (tỷ lệ lỗi 5,5219% — đã làm giàu)
│    ├─ validation.parquet: 235.374 đạt + 1.376 lỗi = 236.750 (0,5812%)
│    └─ test.parquet: 235.373 đạt + 1.376 lỗi = 236.749 (0,5812%)
├─ Lượt đọc 2: đủ 970 cột theo khối; đối chiếu lại Id/Response; ghi Parquet Snappy
└─ verify_exports: đọc lại theo lô 16.384 dòng, đối chiếu CSV; 0 Id trùng, 0 giao tập

Fit chỉ trên 70.612 sản phẩm đạt của Train:
MedianRoute + RouteFeatures
  ├─ giữ 476/968 cảm biến có ≥5% quan sát trên hàng đạt; trung vị đạt (476 giá trị)
  ├─ 50 cờ trạm (tính trên 968 cảm biến gốc trước khi điền)
  ├─ 4 cờ dây chuyền; 5 chỉ số tóm tắt
  └─ route_frequency từ 2.289 mẫu trạm đạt
        → ma trận 536 đặc trưng cho Train / Validation / Test

Nhánh không giám sát (fit không dùng nhãn)             Nhánh có giám sát (dùng nhãn lỗi Train)
├─ IF: 16.384 hàng đạt, 64 cây, max_samples ∈ {128,512}   ├─ 4 mức nhãn lỗi: 412 / 1.031 / 2.063 / 4.127
└─ LOF: 2.048 hàng đạt, PCA 8, k ∈ {15,35}                │   (giữ nguyên 70.612 hàng đạt; seed 42; tập lồng)
        │                                               └─ RF: 48 cây, sâu 10, lá ≥6, class_weight="balanced"
        └─ chọn cấu hình trên Validation 1% có nhãn (IF 512; LOF 35)
                │                                               │
                └──────────────► khóa cấu hình (lock.json) ◄────┘
                                       │
                           Test chấm một lần, 3 ngân sách 0,5% / 1% / 2%
                           → budgets.csv (21 dòng): Precision@k, Recall@k, AP, PR-AUC, MCC, ROC-AUC
                                       │
        Phân tích bổ sung (không chọn lại mô hình):
        ├─ Trạm/lộ trình: Train lấy mẫu → Validation giữ tỷ lệ thật
        ├─ Apriori 1–3 trạm: chọn top 15 trên Train → kiểm chứng Validation
        └─ 20 hồ sơ IF top 1% Test: 5 cách đều mỗi nhóm TP/FP/FN/TN → cases.csv
```

---

## 8. Kết luận Tuần 1–3, giới hạn và hướng phát triển

### 8.1. Kết luận chính

1. **Dữ liệu và chia tập (Tuần 1):** đã đọc an toàn 1.183.747 dòng × 970 cột theo hai lượt khối 5.000 dòng, kiểm tra `Id`/`Response`, chia phân tầng 60/20/20 trước khi lấy mẫu và đối chiếu lại 3 tệp Parquet. Train lấy mẫu có 74.739 dòng (70.612 đạt + 4.127 lỗi, tỷ lệ lỗi 5,5219%); Validation 236.750 dòng và Test 236.749 dòng đều giữ 1.376 lỗi (0,5812%). Nhờ giữ tỷ lệ thật trên hai tập đánh giá, các chỉ số Precision@k/Recall@k phản ánh kịch bản kiểm tra thực tế 0,5–2% thay vì bị thổi phồng bởi tập Train đã làm giàu lỗi.
2. **Đặc trưng và EDA (Tuần 1–2):** dữ liệu thiếu rất nhiều (trung vị 95,33% trên toàn tệp) và các phân phối đếm chồng lấn mạnh; không có ngưỡng đơn biến tách lỗi. Bộ biến đổi cuối kỳ `MedianRoute` chỉ học trên 70.612 sản phẩm đạt, giữ 476/968 cảm biến, tạo 50 cờ trạm trước khi điền, 4 cờ dây chuyền, 5 chỉ số tóm tắt và `route_frequency`, tổng 536 đặc trưng. Điền trung vị (không điền 0) và giữ cờ hiện diện giúp bảo toàn thông tin “có quan sát tại trạm”, phù hợp M2.
3. **Phát hiện bất thường (Tuần 2):** IF và LOF học từ sản phẩm đạt nhưng chỉ đạt hiệu quả thấp tại top 1% Test: IF 20/2.367 lỗi (0,845% precision, 1,4535% recall, MCC 0,003487); LOF 12/2.367 lỗi (0,507%, 0,8721%, MCC −0,000981); ngẫu nhiên 15 lỗi. IF nhỉnh hơn ngẫu nhiên 5 lỗi, LOF kém ngẫu nhiên 3 lỗi; cả hai không đủ tin cậy để tự động loại hàng. Phải công khai rằng siêu tham số IF/LOF được chọn trên Validation có dùng nhãn lỗi tại ngân sách 1%.
4. **Phân lớp và ngân sách nhãn (Tuần 3):** Random Forest có `class_weight="balanced"` vượt trội ngay tại 10% nhãn lỗi (412 lỗi): Test 1% bắt 238 lỗi (precision 10,05%, recall 17,30%, MCC 0,1252), so với IF 20 và LOF 12. Tăng nhãn lên 25/50/100% cho 299/314/320 lỗi; lợi ích biên giảm nhanh (+61, +15, +6 lỗi). Độ nhạy seed ở 10% cho 190–223 lỗi Validation, vẫn cách IF/LOF rất xa; 100% chỉ có một tập lỗi duy nhất. Chưa thử dưới 10% nên không kết luận 412 là ngưỡng tối thiểu; không có chi phí nên chưa kết luận mức tối ưu kinh tế.
5. **Trạm, lộ trình và luật (mục 4, M7/Q3–Q4):** `L3_S32` là tín hiệu trạm mạnh nhất trên Validation (227/4.880 = 4,6516%, lift 8,00; độ phủ chỉ 2,06%). Lộ trình có tỷ lệ cao nhất với `n ≥ 500` là `L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37` (14/1.095 = 1,2785%, lift 2,20). Apriori tìm được các tổ hợp chứa `L3_S32` có lift Validation 7,62–16,61 nhưng support rất nhỏ (27–50 lỗi). Đây là các tương quan cần kiểm chứng lô/cảm biến, không phải nhân quả.
6. **20 hồ sơ (mục 5, M7/Q4):** bất thường không đồng nghĩa lỗi (2.347/2.367 hồ sơ IF top 1% là hàng đạt; hồ sơ điểm cao nhất 2169985 là hàng đạt) và lỗi không nhất thiết bất thường (1.356 lỗi bị bỏ sót; ID 1650602 hạng 2.537 có cùng tín hiệu cực đoan như nhiều TP). Ba hồ sơ sát ngưỡng chỉ cách nhau vài phần triệu điểm, cho thấy ranh giới top 1% là do ngân sách cắt danh sách.

### 8.2. Khuyến nghị chọn cách tiếp cận theo mức sẵn có của nhãn

| Tình huống nguồn lực | Khuyến nghị | Căn cứ và điều kiện |
| --- | --- | --- |
| **Không có nhãn lỗi** (chỉ có hàng đạt) | Có thể dùng IF như **tín hiệu thăm dò** để lập danh sách ưu tiên kiểm tra thủ công; không dùng LOF làm quyết định chính (tại 1% Test LOF kém ngẫu nhiên); tuyệt đối không tự động loại hàng. | IF 20 lỗi, LOF 12 lỗi, ngẫu nhiên 15 lỗi tại 1% Test; precision <1%. Cần duy trì kiểm tra ngẫu nhiên ngoài top-k để đo lỗi lọt. Nếu dùng IF, phải ghi rõ tham số được chọn trên Validation có nhãn. |
| **Có ít nhãn lỗi** (trong lưới đã thử: từ 412 lỗi Train, tức mức 10% nhãn lỗi của Train, 412/4.127) | **Chọn Random Forest** để xếp hạng hàng chờ kiểm tra; có thể dùng IF để mô tả thêm các tuyến hiếm nhưng không thay thế RF. | RF10 bắt 238 lỗi Test 1% so với IF 20/LOF 12; Validation 205 so với 14/16; seed 10% xấu nhất vẫn 190 lỗi Validation. Chưa thử dưới 10% nên không khẳng định 412 là tối thiểu; nên thử thêm mức thấp hơn nếu muốn tiết kiệm nhãn. |
| **Có nhãn tăng dần** (25–50–100%) | Nếu chi phí gán nhãn đáng kể, ưu tiên vùng **10–25%** trước vì lợi ích biên lớn nhất (+61 lỗi Test 1% khi thêm 619 nhãn); 50–100% chỉ thêm 6 lỗi trên Test 1% với 2.064 nhãn. | Chưa có chi phí kiểm tra, chi phí nhãn, chi phí bỏ sót và mức độ nghiêm trọng lỗi nên không thể tuyên bố mức tối ưu kinh tế; cần bài toán chi phí cụ thể. |
| **Vận hành thực tế** | Giữ con người trong vòng quyết định: RF/IF chỉ tạo danh sách ưu tiên kiểm tra; không tự động xuất/xử lý hàng cho đến khi kiểm chứng độc lập theo thời gian/nhà máy. | Tốt nhất tại 1% vẫn còn 2.047 báo giả và bỏ sót 1.056 lỗi (RF100 Test 1%); chưa có kiểm chứng ngoài phân phối. |

### 8.3. Giới hạn tổng hợp

| Nhóm giới hạn | Nội dung cụ thể | Hệ quả khi trình bày/phản biện |
| --- | --- | --- |
| **Chia tập và tính đại diện** | Chia ngẫu nhiên phân tầng theo nhãn, một seed 42; không có tập kiểm tra theo thời gian, nhà máy, ca hay lô. Test đã từng được dùng ở vòng Tuần 2 ban đầu nên không còn là holdout “chưa từng thấy” theo nghĩa lịch sử. | Các chỉ số Test là ước lượng nội bộ trong một lần chia; không bảo đảm giữ được trên dữ liệu tương lai/dây chuyền khác. Muốn triển khai cần kiểm chứng độc lập mới. |
| **Lấy mẫu và tỷ lệ nền** | Train giữ 10% hàng đạt (70.612) + toàn bộ 4.127 lỗi nên nền lỗi 5,5219%, gấp ~9,5 lần nền thật 0,5812%; confidence/xác suất học trên Train không phải tỷ lệ nhà máy. | Mọi Precision/Recall phải đọc trên Validation/Test giữ tỷ lệ thật; không dùng confidence Train của Apriori hay xác suất RF làm tỷ lệ lỗi thực tế. |
| **Nhãn và ngân sách nhãn** | Chỉ thử 4 mức 10/25/50/100% với seed 42 (tập lồng nhau); độ nhạy chỉ 3 seed cho 10/25/50%, 100% chỉ một tập lỗi; chưa thử dưới 10%; giả định nhãn `Response` chính xác. | Không kết luận 412 nhãn là tối thiểu tuyệt đối; không kết luận 100% là cần thiết; không bàn được chi phí tối ưu khi chưa có chi phí và chất lượng nhãn. |
| **Chọn siêu tham số** | IF/LOF chọn cấu hình trên Validation **có dùng nhãn lỗi** tại 1%; RF chỉ thử 2 cấu hình ở 10% nhãn rồi cố định, không tinh chỉnh sâu, không thử Gradient Boosting; chưa có kiểm định thống kê/khoảng tin cậy hay lặp nhiều lần chia. | Phải phát biểu “mô hình học từ hàng đạt” chứ không phải “toàn quy trình không giám sát”; tránh khẳng định cấu hình là tối ưu toàn cục; không đổi mô hình theo kết quả Test hậu kiểm (ví dụ RF25 nhỉnh RF100 tại 0,5% Test). |
| **Đo lường và chỉ số** | Lớp lỗi chỉ 0,5812%; Accuracy của “đoán tất cả đạt” là 99,4188% trên Test / 99,4189% toàn CSV; AP/PR-AUC rất nhỏ; ROC-AUC dễ lạc quan; top-k nhạy với vài hồ sơ sát ngưỡng. | Không dùng Accuracy; báo cáo Precision@k, Recall@k, MCC, AP/PR-AUC; không diễn giải ROC-AUC 0,54–0,72 là “gần hoàn hảo”; nêu rõ khác biệt AP và PR-AUC. |
| **Dữ liệu và đặc trưng** | Ẩn danh, không có đơn vị vật lý, thứ tự thời gian, thời lượng chu kỳ, loại sản phẩm, lô; thiếu dữ liệu có thể không ngẫu nhiên; 25.458 dòng trùng dấu vân tay 64-bit chưa xử lý; 16 cột hằng số trên Train; ví dụ cặp `L3_S30_F3494`/`F3499` tương quan r=1,000; điền trung vị có thể làm mất tín hiệu cục bộ. | Không kết luận “không có quan sát = không qua trạm” hay “trùng vân tay = trùng sản phẩm”; không suy ra nguyên nhân vật lý; cần kiểm tra dữ liệu gốc và cảm biến trước khi hành động. |
| **Diễn giải trạm/lộ trình/luật và 20 hồ sơ** | `L3_S32` chỉ có 1 cảm biến và độ phủ 2,06% trên Validation; Apriori top 15 có support rất nhỏ, Train nền bị thổi phồng; các luật có thể trùng sản phẩm; Gini chia sẻ giữa đặc trưng tương quan; 20 hồ sơ chọn có mục đích 5/nhóm, không ngẫu nhiên; tỷ lệ IQR bị phóng đại khi IQR nhỏ. | Chỉ nói “gắn với/tương quan”, không nói “gây ra”; không cộng hits giữa luật; không dùng 20 hồ sơ để ước lượng tỷ lệ; cần kiểm chứng lô, phiếu kiểm tra cuối và tình trạng cảm biến. |
| **Chi phí và vận hành** | Không có chi phí mỗi lượt kiểm tra, chi phí xử lý hàng lỗi, tổn thất bỏ lọt, mức độ nghiêm trọng, năng lực kiểm tra hay độ trễ; không có thử nghiệm triển khai thực tế. | Không tuyên bố 1% hay 2% là tối ưu kinh tế; không đề xuất tự động loại hàng; mọi ngưỡng chỉ là minh họa theo ngân sách giả định. |
| **Xác minh và tài liệu** | `PROGRESS.md`: TC1–TC8 (quy đổi rubric) **NOT VERIFIED**, xác nhận cá nhân/nhóm **BLOCKED**; bảng phân công/nhật ký cuối kỳ còn `[Bổ sung]`; báo cáo cuối kỳ chưa thấy ngày tải/giấy phép; thời gian chạy phụ thuộc máy (manifest một lần chạy). | Không tự điền điểm rubric, tên/tỷ lệ đóng góp hay ngày tải; nhóm phải xác nhận trước khi nộp. Báo cáo Tuần 1–3 chỉ hỗ trợ rà soát, không thay thế văn bản nộp chính thức. |

### 8.4. Hướng phát triển cụ thể

1. **Kiểm chứng ngoài phân phối:** giữ một tập tương lai theo thời gian (hoặc nhà máy/ca) làm Test thật; đánh giá lại cùng bộ chỉ số top-k, AP/PR-AUC, MCC; theo dõi dịch chuyển phân phối điểm và tỷ lệ phát hiện theo tuần.
2. **Tối ưu theo chi phí:** thu thập chi phí một lượt kiểm tra, chi phí xử lý hàng lỗi, tổn thất khi bỏ lọt và mức độ nghiêm trọng; chọn ngân sách/ngưỡng tối thiểu hóa chi phí kỳ vọng thay vì cố định 1%. Duy trì mẫu kiểm tra ngẫu nhiên ngoài top-k để ước lượng lỗi lọt thực tế.
3. **Hiệu chuẩn xác suất:** calibrate RF (ví dụ Platt/isotonic trên Validation) và đánh giá đường cong quyết định/chi phí; không đọc điểm `class_weight="balanced"` như xác suất.
4. **Mở rộng thí nghiệm nhãn:** thử mức dưới 10% (ví dụ 1%, 2%, 5%) nhiều seed; lặp nhiều lần chia; thử Gradient Boosting, One-Class SVM, chọn đặc trưng; với IF/LOF nên chọn tham số bằng validation lồng hoặc tiêu chí không giám sát để tránh dùng nhãn trong bước chọn.
5. **Điều tra kỹ thuật trạm/lộ trình/luật:** kiểm tra `L3_S32` và cảm biến `L3_S32_F3850` theo lô, loại sản phẩm, thời điểm, lịch sử hiệu chuẩn; rà soát cặp cảm biến trùng `L3_S30_F3494/F3499`; xử lý 25.458 dòng trùng dấu vân tay; đối chiếu phiếu kiểm tra cuối cho các hồ sơ FP/FN điển hình.
6. **Mô hình hóa thiếu dữ liệu và lộ trình tốt hơn:** khảo sát cơ chế thiếu (MCAR/MAR/MNAR), thử đặc trưng chuỗi/thời gian nếu có `train_date` hoặc dữ liệu vận hành; tránh điền trung vị làm mất tín hiệu cục bộ; đánh giá độ ổn định của `route_frequency` theo thời gian.
7. **Triển khai có kiểm soát:** dùng RF/IF như danh sách ưu tiên kiểm tra, giữ con người quyết định; đặt giám sát định kỳ, khóa phiên bản mô hình và tái huấn luyện khi có đủ nhãn mới; không tự động loại sản phẩm cho đến khi có kiểm chứng tiến cứu.

<!-- PART5 -->

---

## 9. Kịch bản thuyết trình và vấn đáp theo tuần

Mục này là khung nói ngắn gọn khi trình bày Tuần 1–3 trước lớp hoặc hội đồng, kèm các câu hỏi phản biện thường gặp. Mọi số liệu đều lấy từ các mục trước và nguồn đã khóa trong `results/study/`; không có kết quả mới. Gợi ý phân bổ thời gian: Tuần 1 khoảng 2 phút, Tuần 2 khoảng 2,5 phút, Tuần 3 khoảng 3 phút, phần M7/Q3–Q4 khoảng 2 phút, còn lại dành cho câu hỏi.

### 9.1. Tuần 1 — nói gì trong khoảng 2 phút

**Câu mở đầu:** “Tuần 1 chuẩn bị nền dữ liệu tin cậy cho bài toán lỗi hiếm: đọc an toàn tệp lớn, chia tập trước khi lấy mẫu và mô tả độ thiếu, ngoại lệ, tương quan.”

**Các ý chính:**

1. **Quy mô và nhãn:** `train_numeric.csv` có 2.139.901.506 byte, 1.183.747 dòng × 970 cột: `Id`, `Response` và 968 cảm biến `float32` thuộc 4 dây chuyền, 50 trạm. Có 6.879 lỗi, tỷ lệ nền **0,5811%**. Không đưa `Id` vào mô hình để tránh học mã sản phẩm.
2. **Đọc theo khối và chia tập:** đọc hai lượt theo khối 5.000 dòng (237 khối; khối lớn nhất 19.410.132 byte ≈ 18,51 MiB). Lượt đầu kiểm tra `Id`/`Response` rồi phân tầng 60/20/20 theo lớp với seed 42, phần dư lớn nhất; lượt sau đọc đủ cột và ghi ba tệp Parquet Snappy. Kết quả: Train lấy mẫu 74.739 dòng (70.612 đạt + 4.127 lỗi, tỷ lệ lỗi 5,5219%), Validation 236.750 dòng, Test 236.749 dòng; hai tập đánh giá giữ nguyên 1.376 lỗi (0,5812%). Kiểm tra lại có 0 `Id` trùng và 0 `Id` giao tập.
3. **Vì sao phải chia trước khi lấy mẫu:** nếu lấy mẫu trước rồi mới chia, Validation/Test cũng bị làm giàu lỗi và mọi Precision/Recall sẽ lạc quan. Việc giữ 10% sản phẩm đạt của Train chỉ phục vụ huấn luyện; mọi chỉ số báo cáo đo trên tập giữ tỷ lệ thật.
4. **Chất lượng dữ liệu:** trung vị độ thiếu của 970 cột là **95,33%**; 492/968 cảm biến thiếu hơn 95% và 227/968 thiếu hơn 99%; không cảm biến nào quan sát đủ 100%. Có 291.648 ô ngoài khoảng Tukey 1,5 IQR (trung vị khoảng 1,013% số quan sát mỗi cảm biến; cao nhất `L3_S31_F3834` 43,25%). Có 25.458 dòng lặp dấu vân tay cảm biến 64-bit nhưng `Id` vẫn duy nhất. Cặp `L3_S30_F3494` và `L3_S30_F3499` có r = 1,000000 trên 70.747 dòng cùng quan sát.
5. **Quyết định EDA:** không xóa ngoại lệ, không kết luận dòng trùng vân tay là trùng sản phẩm, không dùng ngưỡng đơn biến để tách lỗi; các phân phối số phép đo/số trạm giữa hai nhóm chồng lấn mạnh.

**Câu chốt Tuần 1:** “Nền dữ liệu đã đủ tin cậy để mô hình hóa, nhưng mọi kết luận phải tách rõ Train đã làm giàu lỗi với Validation/Test giữ tỷ lệ thật.”

**Tránh nói:** “dữ liệu thiếu ngẫu nhiên”; “25.458 dòng là 25.458 sản phẩm trùng”; “cứ ít phép đo là lỗi”; “Test là holdout tuyệt đối chưa từng được dùng”.

### 9.2. Tuần 2 — nói gì trong khoảng 2,5 phút

**Câu mở đầu:** “Tuần 2 trả lời Q1: chỉ học từ sản phẩm đạt thì bắt được bao nhiêu lỗi trong top 1%?”

**Các ý chính:**

1. **Bộ biến đổi `MedianRoute`:** chỉ fit trên **70.612 sản phẩm đạt** của Train. Giữ 476/968 cảm biến có ít nhất 5% quan sát trên tập đạt; điền thiếu bằng trung vị của tập đạt (không điền 0 vì 0 là giá trị đo hợp lệ). Tạo 50 cờ trạm và 4 cờ dây chuyền từ 968 cảm biến gốc **trước khi điền**, thêm 5 chỉ số tóm tắt và `route_frequency` từ 2.289 mẫu trạm đạt: tổng **536 đặc trưng**.
2. **Hai mô hình bất thường:** IF gồm 64 cây, `max_samples=512`, học từ 16.384 sản phẩm đạt; LOF dùng `StandardScaler → PCA(8 chiều, randomized, seed 42) → LocalOutlierFactor(n_neighbors=35, novelty=True)`, học từ 2.048 sản phẩm đạt. Cả hai không nhận nhãn khi fit; điểm xếp hạng là `−score_samples` (điểm càng cao càng bất thường), không dùng ngưỡng `contamination`.
3. **Điểm phải công khai:** bước chọn giữa hai cấu hình IF/LOF có dùng nhãn lỗi của Validation tại ngân sách 1%. IF hòa 14 lỗi giữa `max_samples=128` và `512`, chọn 512 nhờ AP cao hơn (0,006224 so với 0,006166); LOF chọn `k=35` vì bắt 16 lỗi so với 13 lỗi của `k=15`. Đây là chọn mô hình trên Validation, không phải fit có giám sát, nhưng đủ để không gọi cả quy trình là “hoàn toàn không giám sát”.
4. **Kết quả Validation 1%:** IF 14 lỗi (AP 0,006224, ROC-AUC 0,528538); LOF 16 lỗi (AP 0,007562, ROC-AUC 0,569042); ngẫu nhiên 14 lỗi. Tín hiệu rất yếu.
5. **Kết quả Test 1% (sau khóa):** ngẫu nhiên 15 lỗi (AP 0,005982); IF **20 lỗi** (precision 0,8450%, recall 1,4535%, MCC 0,003487, AP 0,006451, PR-AUC 0,006434); LOF **12 lỗi** (precision 0,5070%, recall 0,8721%, MCC −0,000981, AP 0,007815, PR-AUC 0,007797). Tại 2%, IF bắt 28 lỗi so với ngẫu nhiên 29. Cả hai chưa đủ tin cậy để tự động loại hàng.
6. **Lịch sử:** vòng Tuần 2 ban đầu dùng trung bình trên toàn bộ 74.739 dòng Train, 532 đặc trưng, 2.482 mẫu lộ trình và chỉ bắt 12/11 lỗi Test (IF/LOF). Chỉ nhắc để giải thích vì sao chuyển sang trung vị và chỉ học trên hàng đạt; không trộn các số lịch sử vào bảng cuối kỳ.

**Câu chốt Tuần 2:** “IF và LOF chỉ hơn hoặc kém ngẫu nhiên vài lỗi trên top 1%; giá trị của chúng là làm rõ giới hạn của cách học chỉ từ hàng đạt, không phải để thay thế kiểm tra.”

### 9.3. Tuần 3 — nói gì trong khoảng 3 phút

**Câu mở đầu:** “Tuần 3 trả lời Q2: thêm nhãn lỗi và lượt kiểm tra giúp được bao nhiêu so với phát hiện bất thường?”

**Các ý chính:**

1. **Cấu hình RF:** `RandomForestClassifier` trên cùng 536 đặc trưng, `criterion="gini"`, `bootstrap=True`, seed 42, `class_weight="balanced"`. Thử A (`48` cây, sâu `10`, lá tối thiểu `6`, `balanced`) và B (`72` cây, sâu `16`, lá tối thiểu `3`, `balanced_subsample`) ở mức 10% nhãn. Chọn A vì bắt **205 lỗi Validation** so với 143 của B; B có AP Train 0,9727 nhưng AP Validation chỉ 0,0351, dấu hiệu quá khớp rõ.
2. **Khóa cấu hình và bốn mức nhãn:** cấu hình A được giữ nguyên cho 25/50/100% nhãn. Luôn giữ đủ 70.612 sản phẩm đạt; các mức nhãn lỗi lồng nhau theo seed 42: **412 / 1.031 / 2.063 / 4.127 lỗi** (10/25/50/100%). Validation và Test vẫn giữ đủ 1.376 lỗi.
3. **Kết quả Test tại 1% (2.367 lượt):** RF10 **238 lỗi**, RF25 **299**, RF50 **314**, RF100 **320**; so với IF 20 và LOF 12. Ở mức 10% đã có precision 10,05%, recall 17,30%, MCC 0,1252, AP 0,0610; ở 100% là precision 13,52%, recall 23,26%, MCC 0,1710, AP 0,0825, PR-AUC 0,0821, ROC-AUC 0,7202. Tại 0,5%/2% Test: RF10 203/275, RF25 258/339, RF50 253/350, RF100 252/353.
4. **Lợi ích biên giảm nhanh:** tăng 10→25% thêm 619 nhãn được +61 lỗi Test 1%; 25→50% thêm 1.032 nhãn được +15 lỗi; 50→100% thêm 2.064 nhãn được +6 lỗi. Về lượt kiểm tra của RF100: 0,5→1% thêm 1.184 lượt được +68 lỗi (precision biên ≈5,74%), 1→2% thêm 2.367 lượt được +33 lỗi (≈1,39%).
5. **Độ nhạy và giới hạn:** ở 10% nhãn, ba seed 42–44 cho 190–223 lỗi Validation; 25% cho 267–282; 50% cho 283–295; 100% chỉ có một tập lỗi nên chỉ một kết quả 291. Chưa thử dưới 10% nên 412 không phải ngưỡng tối thiểu tuyệt đối. Không có chi phí kiểm tra/xử lý/bỏ sót nên không kết luận 1% hay 2% tối ưu kinh tế.
6. **Không đổi mô hình theo Test:** tại 0,5% Test, RF25 (258 lỗi, MCC 0,1979) nhỉnh hơn RF100 (252 lỗi, MCC 0,1932), nhưng đây là quan sát hậu kiểm; cấu hình đã khóa trước khi chấm Test nên báo cáo trung thực và không chọn lại.

**Câu chốt Tuần 3:** “Chỉ 412 nhãn lỗi đã đủ để RF vượt IF/LOF rất xa trong lưới đã thử; nhưng lợi ích biên giảm nhanh và bài toán kinh tế còn để ngỏ.”

### 9.4. M7, trạm/lộ trình/Apriori và 20 hồ sơ — nói gì trong khoảng 2 phút

1. **Trạm:** `L3_S32` mạnh nhất và lặp lại hướng giữa Train/Validation: Validation **227/4.880 = 4,6516%**, lift 8,00, chiếm 16,50% tổng lỗi nhưng độ phủ chỉ 2,06%; trạm chỉ có một cảm biến `L3_S32_F3850`. `L3_S38` 0,812% (lift 1,40), `L1_S24` 0,797% (lift 1,37), `L2_S26` 0,737% (lift 1,27); `L3_S31` thấp hơn nền (0,221%, lift 0,38), không có nghĩa “an toàn”.
2. **Lộ trình:** lộ trình phổ biến nhất trên Validation (11.788 sản phẩm, 76 lỗi, 0,6447%, lift 1,11) **không** phải lộ trình rủi ro nhất. Trong nhóm `n ≥ 500`, cao nhất là `L1_S24 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37`: 14/1.095 = 1,2785% (lift 2,20). Hai lộ trình 751 và 772 sản phẩm có 0 lỗi nhưng không đủ nói “an toàn”.
3. **Apriori (mở rộng tùy chọn):** xét tổ hợp 1–3 trạm trên Train lấy mẫu; giữ tập có ≥75 lỗi, tiền đề ≥100 sản phẩm, lift >1 và confidence vượt nền cùng mọi tiền đề con ít nhất 0,2 điểm %. Chọn top 15 theo lift Train, kiểm chứng Validation. Luật đứng đầu theo lift Train `L1_S24 + L3_S32 + L3_S36` đạt 27/346 = 7,80% (lift 13,43) trên Validation; luật có lift Validation cao nhất `L1_S24 + L2_S26 + L3_S32` đạt 50/518 = 9,65% (lift 16,61). Support rất nhỏ (27–50 lỗi), không cộng hits giữa các luật, không suy ra nhân quả.
4. **20 hồ sơ:** chọn 5 hồ sơ cách đều theo hạng trong mỗi nhóm TP/FP/FN/TN của IF top 1% Test. Top điểm IF là **FP** ID 2169985 (hàng đạt); TP 601871 hạng 555 có hai tín hiệu `L3_S30` lệch hàng trăm IQR; FN 1650602 hạng 2.537 có cùng tín hiệu cực đoan đó; ba hồ sơ sát ngưỡng 2.366/2.367/2.368 chỉ cách nhau 0,000004–0,000012 điểm. Mẫu có mục đích, không đại diện tỷ lệ.
5. **Gini:** `L3_S32_observed` đứng đầu (0,073215); `L3_S33_observed` đứng nhì (0,059829) dù tỷ lệ lỗi Validation thấp hơn nền (lift 0,85). Gini đo mức hữu ích khi phân tách, không phải tỷ lệ lỗi hay nhân quả.

### 9.5. Câu hỏi thường gặp khi bảo vệ và hướng trả lời

| Câu hỏi | Hướng trả lời ngắn (kèm số liệu) |
| --- | --- |
| Vì sao mô hình “không giám sát” lại dùng nhãn Validation để chọn tham số? | Bước fit của IF/LOF không dùng nhãn; chỉ bước chọn giữa hai cấu hình dùng nhãn Validation ở 1% (IF hòa 14 lỗi, chọn 512 nhờ AP; LOF chọn `k=35` vì 16 so với 13 lỗi). Phải nói “mô hình học từ hàng đạt”, không nói “toàn quy trình không giám sát”; Validation không còn là ước lượng khách quan cho cấu hình đã chọn; Test chấm một lần sau khóa. Muốn thuần không nhãn cần validation lồng hoặc tiêu chí không giám sát. |
| Vì sao không báo cáo Accuracy? | Dự đoán “tất cả đều đạt” đã đúng 99,4188% trên Test nhưng bắt 0 lỗi; trên toàn CSV là 99,4189%. Vì vậy dùng Precision@k, Recall@k, AP/PR-AUC và MCC tại ngân sách 0,5%/1%/2%. |
| Vì sao Train có tỷ lệ lỗi 5,52% trong khi nói nền là 0,581%? | Train lấy 10% sản phẩm đạt (70.612) nhưng giữ toàn bộ 4.127 lỗi, nên tỷ lệ lỗi tăng từ 0,5811% lên 5,5219%. Validation/Test giữ nguyên 0,5812%; Train chỉ dùng để học, không dùng để báo cáo Precision/Recall hay confidence như tỷ lệ thật. |
| Vì sao không xóa ngoại lệ hoặc điền 0? | 291.648 ô ngoài Tukey có thể là tín hiệu lỗi, tuyến hiếm hợp lệ hoặc lỗi cảm biến; xóa sớm có thể mất tín hiệu. `0` là giá trị đo hợp lệ nên không điền 0; điền trung vị trên hàng đạt và giữ cờ hiện diện trạm trước khi điền. 25.458 dòng trùng dấu vân tay chưa được kết luận là trùng sản phẩm. |
| Vì sao IF/LOF kém mà vẫn giữ trong báo cáo? | Đó là câu trả lời trực tiếp cho Q1: tại 1% Test, IF bắt 20 lỗi và LOF 12 lỗi so với ngẫu nhiên 15; LOF còn kém ngẫu nhiên 3 lỗi và MCC âm nhẹ. Kết quả phủ định có giá trị: chỉ học từ hàng đạt chưa đủ để tự động loại hàng; cần báo cáo cả mặt yếu, không chỉ giữ mô hình đẹp. |
| Tại sao chọn Random Forest mà không thử Gradient Boosting hay One-Class SVM? | Đề cho phép RF hoặc GB và IF/LOF/OCSVM; nhóm chọn RF và IF/LOF. Chưa thử GB/OCSVM là giới hạn, đã ghi ở mục 8.3–8.4; không tuyên bố RF là tối ưu toàn cục. |
| Vì sao nói 10% nhãn đã đủ mà không thử mức thấp hơn? | Trong lưới đã thử, 412 nhãn là mức thấp nhất và đã vượt IF/LOF rất xa (Test 1%: 238 so với 20/12; Validation: 205 so với 14/16). Chưa thử dưới 10% nên không kết luận 412 là ngưỡng tối thiểu; đó là hướng phát triển. |
| Vì sao tăng nhãn lên 100% chỉ thêm 6 lỗi? | Lợi ích biên giảm nhanh: 10→25% thêm 619 nhãn được +61 lỗi Test 1%; 25→50% thêm 1.032 nhãn được +15 lỗi; 50→100% thêm 2.064 nhãn được +6 lỗi. Với RF100, 1→2% ngân sách thêm 2.367 lượt chỉ thêm 33 lỗi (precision biên 1,39%). Chưa có chi phí nên chưa kết luận mức tối ưu. |
| Tại 0,5% Test RF25 hơn RF100, sao không chọn RF25? | Đó là quan sát hậu kiểm trên Test; cấu hình đã khóa trước khi chấm Test, không được chọn lại theo Test. RF25 và RF100 cùng cấu hình, khác mức nhãn; tại 1% RF100 vẫn hơn (320 so với 299). Ghi nhận làm giả thuyết cho thí nghiệm tiền đăng ký sau, không đổi kết quả đã báo. |
| Vì sao LOF có AP/ROC-AUC cao hơn IF nhưng bắt ít lỗi hơn? | AP/ROC-AUC đo chất lượng xếp hạng toàn miền; quyết định vận hành dùng top-k. Tại top 1% Test, LOF bắt 12 lỗi, IF bắt 20; LOF có MCC −0,000981. Báo cáo cả hai loại chỉ số để thấy khác biệt giữa xếp hạng toàn miền và hiệu quả tại ngân sách. |
| Có thể dùng mô hình để tự động loại hàng không? | Không. Tại 1% Test, IF chỉ đúng 20/2.367 lượt (precision 0,845%, 2.347 báo giả), LOF 12/2.367 (0,507%), RF100 320/2.367 (13,52%, vẫn 2.047 báo giả và bỏ sót 1.056 lỗi). Chỉ nên dùng làm danh sách ưu tiên kiểm tra có con người; cần kiểm chứng ngoài phân phối và phân tích chi phí trước khi triển khai. |
| Vì sao nói quan hệ trạm/luật chỉ là tương quan? | Dữ liệu ẩn danh, không có thời gian, thứ tự công nghệ, lô, loại sản phẩm hay tình trạng cảm biến. `L3_S32` chỉ phủ 2,06% Validation và có 1 cảm biến; luật Apriori mạnh nhất chỉ khớp 27–50 lỗi Validation; lộ trình là tập trạm quan sát được. Cần đối chiếu phiếu kiểm tra cuối, lịch sử lô và hiệu chuẩn cảm biến trước khi can thiệp. |
| 20 hồ sơ được chọn thế nào, có đại diện không? | Chọn 5 hồ sơ cách đều theo hạng trong mỗi nhóm TP/FP/FN/TN của IF top 1% Test, theo quy tắc cố định trước; là mẫu có mục đích, không đại diện tỷ lệ lỗi toàn xưởng. Mẫu minh họa vì sao bất thường không đồng nghĩa lỗi (FP ID 2169985 đứng đầu) và vì sao lỗi có thể không bất thường (FN 1650602 hạng 2.537). |
| Test có còn là holdout “chưa từng thấy” không? | Theo nghĩa lịch sử thì không: vòng Tuần 2 ban đầu đã dùng Test để báo cáo. Cấu hình cuối kỳ không được chọn theo Test và chỉ chấm một lần sau khóa, nhưng muốn đánh giá triển khai thật cần tập tương lai theo thời gian hoặc nhà máy khác. |
| Vì sao chọn ba ngân sách 0,5%/1%/2%? | Theo yêu cầu M5 của đề cương; mỗi ngân sách cho `k = floor(N × b)` (Test: 1.183 / 2.367 / 4.734; Validation: 1.183 / 2.367 / 4.735). Do chưa có chi phí kiểm tra, xử lý và bỏ sót, đây là các kịch bản minh họa, không phải ngân sách tối ưu kinh tế. |
| Vì sao không báo cáo khoảng tin cậy hay kiểm định? | Chỉ có một lần chia seed 42; IF/LOF một mẫu tham chiếu; độ nhạy mới ở 3 seed cho mức chọn nhãn 10/25/50% và 1 tập cho 100%. Chưa có bootstrap/khoảng tin cậy hay lặp nhiều lần chia; đã ghi là giới hạn và hướng phát triển. |
| Thư mục tham khảo có đủ không? | Bản khóa có [1]–[4]; tài liệu này bổ sung [5] Apriori và [6] scikit-learn, đủ cho các thuật toán đã dùng. Ngày tải dữ liệu và câu chữ giấy phép/quy tắc Kaggle cần người nộp xác nhận, không tự bịa. |

**Gợi ý trả lời khi bị hỏi “đóng góp mới là gì?”:** không phải phát minh thuật toán mới, mà là quy trình đánh giá trung thực cho lớp lỗi cực hiếm: phân tầng trước lấy mẫu, tách rõ Train làm giàu với Validation/Test tự nhiên, công khai việc chọn tham số IF/LOF trên Validation có nhãn, so sánh 7 mô hình ở cùng 3 ngân sách, và nêu rõ giới hạn trước khi khuyến nghị.

---

## Tài liệu tham khảo

Các tài liệu dưới đây được trích dẫn theo số trong báo cáo. Bản khóa `reports/final/ban_nop/Bao_cao.docx` có danh mục [1]–[4]; báo cáo Tuần 1–3 bổ sung [5]–[6] cho Apriori và thư viện scikit-learn. Thông tin thư mục cần được người nộp đối chiếu lại trước khi nộp; riêng ngày tải dữ liệu và điều khoản sử dụng của nguồn [1] chưa được ghi trong repo nên để `[Bổ sung]`.

- **[1]** Bosch. *Bosch Production Line Performance* [Cuộc thi trên Kaggle]. 2016. https://www.kaggle.com/c/bosch-production-line-performance (tệp `train_numeric.csv` dùng trong báo cáo được lưu tại `data/raw/train_numeric.csv`; ngày tải thực tế: `[Bổ sung: ngày tải của nhóm]`; điều khoản sử dụng: xem quy tắc cuộc thi tại `/rules`).
- **[2]** Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. In *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM 2008)*, 413–422. https://doi.org/10.1109/ICDM.2008.17
- **[3]** Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying Density-Based Local Outliers. In *Proceedings of the ACM SIGMOD International Conference on Management of Data (SIGMOD '00)*, 93–104. https://doi.org/10.1145/342009.335388
- **[4]** Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- **[5]** Agrawal, R., & Srikant, R. (1994). Fast Algorithms for Mining Association Rules in Large Databases. In *Proceedings of the 20th International Conference on Very Large Data Bases (VLDB '94)*, 487–499.
- **[6]** Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## Phụ lục A. Lộ trình đầy đủ của 20 hồ sơ điển hình

Bảng A.1 chép đầy đủ 20 chuỗi lộ trình từ cột `route` của `results/study/final/cases.csv` (đã đối chiếu với `stations` và `rank`). Mỗi lộ trình là **tập trạm có ít nhất một cảm biến được quan sát**, không phải thứ tự công nghệ: dữ liệu không có dấu thời gian nên thứ tự trong chuỗi chỉ để hiển thị. Các dòng được xếp theo nhóm TP → FP → FN → TN, trong mỗi nhóm theo hạng tăng dần; dấu ` | ` trong CSV được đổi thành ` + ` cho giống bảng 4.2, dữ liệu gốc giữ nguyên trong tệp CSV.

**Bảng A.1.** Lộ trình đầy đủ của 20 hồ sơ bất thường điển hình (IF, ngân sách 1% trên Test).

| ID | Nhóm | Hạng | Điểm IF | Số trạm | Lộ trình đầy đủ (các trạm quan sát được) |
| ---: | --- | ---: | ---: | ---: | --- |
| 601871 | TP | 555 | 0,442534 | 7 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S32 + L3_S35 + L3_S37 |
| 5178 | TP | 1.049 | 0,435549 | 8 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |
| 1036058 | TP | 1.416 | 0,432090 | 16 | L0_S12 + L0_S13 + L0_S14 + L0_S17 + L0_S18 + L0_S20 + L0_S23 + L3_S39 + L3_S40 + L3_S41 + L3_S44 + L3_S45 + L3_S47 + L3_S48 + L3_S49 + L3_S51 |
| 1763393 | TP | 1.908 | 0,428273 | 13 | L0_S12 + L0_S13 + L0_S14 + L0_S16 + L0_S18 + L0_S20 + L0_S22 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 718242 | TP | 2.367 | 0,425348 | 13 | L0_S12 + L0_S13 + L0_S15 + L0_S16 + L0_S18 + L0_S20 + L0_S23 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |
| 2169985 | FP | 1 | 0,496428 | 18 | L0_S12 + L0_S13 + L0_S15 + L0_S17 + L0_S19 + L0_S20 + L0_S21 + L1_S24 + L2_S26 + L3_S39 + L3_S40 + L3_S41 + L3_S44 + L3_S45 + L3_S47 + L3_S48 + L3_S50 + L3_S51 |
| 1461646 | FP | 588 | 0,441874 | 16 | L0_S12 + L0_S13 + L0_S15 + L0_S17 + L0_S18 + L0_S20 + L0_S21 + L3_S39 + L3_S40 + L3_S41 + L3_S43 + L3_S45 + L3_S47 + L3_S48 + L3_S50 + L3_S51 |
| 2212875 | FP | 1.180 | 0,434180 | 16 | L0_S0 + L0_S1 + L0_S11 + L0_S2 + L0_S5 + L0_S7 + L0_S8 + L3_S39 + L3_S40 + L3_S41 + L3_S44 + L3_S45 + L3_S47 + L3_S48 + L3_S50 + L3_S51 |
| 1830605 | FP | 1.774 | 0,429204 | 16 | L0_S12 + L0_S13 + L0_S15 + L0_S16 + L0_S19 + L0_S20 + L0_S21 + L3_S39 + L3_S40 + L3_S41 + L3_S43 + L3_S45 + L3_S47 + L3_S48 + L3_S49 + L3_S51 |
| 1260540 | FP | 2.366 | 0,425352 | 10 | L1_S24 + L3_S39 + L3_S40 + L3_S41 + L3_S43 + L3_S45 + L3_S47 + L3_S48 + L3_S49 + L3_S51 |
| 1650602 | FN | 2.537 | 0,424346 | 9 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S32 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 456847 | FN | 53.415 | 0,372410 | 8 | L1_S24 + L2_S26 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |
| 1623926 | FN | 104.105 | 0,358149 | 13 | L0_S0 + L0_S1 + L0_S3 + L0_S5 + L0_S7 + L0_S8 + L0_S9 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 1360783 | FN | 166.265 | 0,346487 | 13 | L0_S0 + L0_S1 + L0_S11 + L0_S2 + L0_S4 + L0_S7 + L0_S8 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |
| 608285 | FN | 236.740 | 0,320823 | 7 | L1_S25 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 1774793 | TN | 2.368 | 0,425340 | 11 | L1_S24 + L2_S26 + L3_S39 + L3_S40 + L3_S41 + L3_S44 + L3_S45 + L3_S47 + L3_S48 + L3_S50 + L3_S51 |
| 1392885 | TN | 61.034 | 0,369651 | 13 | L0_S12 + L0_S13 + L0_S14 + L0_S16 + L0_S19 + L0_S20 + L0_S22 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |
| 734889 | TN | 119.646 | 0,354920 | 13 | L0_S0 + L0_S1 + L0_S10 + L0_S2 + L0_S5 + L0_S6 + L0_S8 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 1109631 | TN | 178.212 | 0,344429 | 13 | L0_S0 + L0_S1 + L0_S11 + L0_S2 + L0_S4 + L0_S7 + L0_S8 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S36 + L3_S37 |
| 1064847 | TN | 236.749 | 0,319526 | 7 | L1_S25 + L3_S29 + L3_S30 + L3_S33 + L3_S34 + L3_S35 + L3_S37 |

*Kiểm tra bảng A.1:* 20 dòng, 5 hồ sơ mỗi nhóm; số trạm trong lộ trình từ 7 đến 18; không có lộ trình nào rỗng. Cột “Hạng” khớp bảng 5.2; các hạng sát ngưỡng 2.366, 2.367 và 2.368 lần lượt thuộc FP 1260540, TP 718242 và TN 1774793.

---

## Phụ lục B. Bảng bổ sung, khai báo AI và mục cần xác nhận

### B.1. Vấn đề chất lượng dữ liệu và cách xử lý

Bảng B.1 tóm tắt các vấn đề đã gặp trong quá trình đọc, làm sạch và khai phá dữ liệu cùng cách đã xử lý thực tế. Nội dung tổng hợp từ các mục 1.3–1.5, 2.1, 3.6, 4.2–4.3 và 5.1; không bổ sung dữ liệu hay kết quả mới.

**Bảng B.1.** Vấn đề chất lượng dữ liệu, cách xử lý và giới hạn còn lại.

| Nhóm vấn đề | Bằng chứng định lượng (nguồn) | Cách đã xử lý | Hệ quả/điều còn phải xác nhận |
| --- | --- | --- | --- |
| Quy mô tệp lớn, chi phí bộ nhớ | `train_numeric.csv` 2.139.901.506 byte, 1.183.747 dòng × 970 cột (`data/processed/week1/summary.json`). | Đọc hai lượt theo khối 5.000 dòng (237 khối, khối lớn nhất 19.410.132 byte); lượt 1 chỉ đọc `Id`/`Response` để kiểm tra và chia tập; lượt 2 đọc đủ cột, ghi ba Parquet Snappy 237 row group. | Thời gian và peak RSS phụ thuộc máy, chỉ là bản ghi một lần chạy trong manifest; không phải benchmark. |
| Thiếu dữ liệu cực đoan | Trung vị độ thiếu 95,3291% trên 970 cột toàn tệp; 492/968 cảm biến thiếu >95%; 227/968 thiếu >99%; không cảm biến nào đủ 100% (`results/study/mining/descriptive.csv`). | Không xóa dòng; `MedianRoute` chỉ giữ 476/968 cảm biến có ≥5% quan sát trên **70.612 sản phẩm đạt** của Train; điền thiếu bằng trung vị học trên tập đạt; không điền 0. | 492 cảm biến bị loại có thể chứa tín hiệu hiếm; điền trung vị có thể làm mất tín hiệu cục bộ; giả định thiếu ngẫu nhiên (MCAR) không được chứng minh. |
| Thiếu có tính thông tin (hiện diện trạm) | Một sản phẩm có thể được ghi nhận ở 7–18 trạm; độ phủ `L3_S32` chỉ 2,07% toàn tệp; 25.458 dòng lặp dấu vân tay cảm biến 64-bit. | Tạo 50 cờ trạm, 4 cờ dây chuyền và 5 chỉ số tóm tắt từ 968 cảm biến gốc **trước khi điền**; `route_frequency` tính trên 2.289 mẫu trạm đạt của Train; mẫu trạm chưa gặp nhận tần suất 0. | “Có quan sát” không đồng nghĩa “đi qua trạm” hay thứ tự công nghệ; thiếu dữ liệu có thể phản ánh điều kiện ghi nhận, loại sản phẩm hoặc lô nên có thể là MNAR; cần đối chiếu nhật ký trạm. |
| Cột hằng số hoặc gần hằng số | 16 cột có độ lệch chuẩn bằng 0 trên Train lấy mẫu; nhiều cảm biến có IQR rất nhỏ; RF100 có 85 đặc trưng độ quan trọng Gini bằng 0. | Không xóa khỏi dữ liệu gốc; giữ trong ma trận để bảo toàn cấu trúc; LOF chuẩn hóa rồi PCA 8 chiều để giảm chiều và nhiễu. | Cột hằng số không tạo khả năng tách; tỷ lệ lệch IQR bị phóng đại khi IQR nhỏ; PCA có thể bỏ tín hiệu ở phương sai thấp. |
| Ngoại lệ nhiều | 291.648 ô ngoài khoảng Tukey 1,5 IQR trên 968 cảm biến Train lấy mẫu; trung vị khoảng 1,013% quan sát mỗi cảm biến; cao nhất `L3_S31_F3834` 43,25%. | Không xóa ngoại lệ; mô tả và giữ lại để mô hình học; dùng độ lệch IQR (bỏ qua IQR = 0) để nêu tín hiệu trong 20 hồ sơ. | Ngoại lệ có thể là lỗi thật, biến thiên hiếm hợp lệ hoặc lỗi cảm biến; chưa có đơn vị vật lý hay hồ sơ kỹ thuật để phân biệt. |
| Trùng dấu vân tay cảm biến | 25.458 dòng (phần dôi ra) có cùng dấu vân tay 64-bit trên véc-tơ cảm biến; 0 `Id` trùng, 0 `Id` giao tập (`audit.json`). | Giữ nguyên các dòng; chia tập theo `Id`; ghi nhận là vấn đề cần điều tra, không xóa tự động và không kết luận là trùng sản phẩm. | Chưa loại trùng; cần kiểm tra phân bố dấu vân tay giữa các tập và xác minh với dữ liệu gốc trước khi kết luận rò rỉ hoặc trùng sản phẩm. |
| Cảm biến trùng hoặc gần trùng | `L3_S30_F3494` và `L3_S30_F3499` có r = 1,000000 trên 70.747 dòng cùng quan sát; 28 cặp ít thiếu còn lại có trừ một cặp r = 0,023568, tất cả còn lại có trị tuyệt đối r ≤ 0,006632. | Không tự động gộp cột; giữ cả hai và nêu rõ trong phần tương quan; RF có thể chia sẻ độ quan trọng giữa cặp này. | Có thể là hai cảm biến đo cùng đại lượng hoặc một cột bị lặp; cần kiểm tra siêu dữ liệu cảm biến; tương quan Pearson chỉ đo quan hệ tuyến tính. |
| Lộ trình hiếm, cỡ mẫu nhỏ | Train lấy mẫu 2.482 lộ trình; Validation 4.061; 1.953 lộ trình chung; chỉ 108 lộ trình Validation có n ≥ 500 nhưng phủ 77,14% dòng. | Bảng lộ trình nêu riêng nhóm n ≥ 500; không xếp hạng “rủi ro cao” cho lộ trình nhỏ; `route_frequency` chỉ là tần suất mẫu Train đạt; không dùng Test cho khai phá. | Tỷ lệ lộ trình nhỏ rất nhiễu (ví dụ `L2_S28` Train 6,86% so với Validation 0,589% trên 1.868 sản phẩm); 0 lỗi trên 751–772 sản phẩm không đủ nói “an toàn”. |
| Mất cân bằng lớp và Train làm giàu | Toàn tệp 6.879/1.183.747 = 0,5811% lỗi; Train lấy mẫu 4.127/74.739 = 5,5219%; Validation/Test 1.376 mỗi tập ≈ 0,5812%. | Phân tầng 60/20/20 trước khi lấy mẫu; giữ toàn bộ lỗi Train và 10% sản phẩm đạt; chỉ báo Precision/Recall/AP/MCC trên Validation/Test; không dùng Accuracy. | Xác suất/confidence học trên Train bị lệch so với tỷ lệ thật; không dùng confidence Train của Apriori hay xác suất RF làm tỷ lệ lỗi nhà máy. |
| Nhãn lỗi và ngân sách nhãn | `Response` nhị phân 0/1; 4.127 lỗi Train; các mức nhãn 10/25/50/100% = 412/1.031/2.063/4.127; 1.376 lỗi Validation và 1.376 lỗi Test. | Dùng `Response` làm nhãn chuẩn; các tập lỗi lồng nhau theo hoán vị seed 42; giữ đủ sản phẩm đạt; độ nhạy 3 seed cho 10/25/50%, 100% chỉ một tập; công khai việc chọn IF/LOF trên Validation có nhãn. | Chưa kiểm định chất lượng nhãn hay nhiều người gán nhãn; chưa thử dưới 10%; kết quả một lần chia; Test đã từng dùng ở vòng Tuần 2 ban đầu. |
| Điểm không phải xác suất | IF/LOF trả điểm bất thường `−score_samples`; RF dùng `class_weight="balanced"` với trọng số lớp lỗi rất lớn. | Không dùng ngưỡng mặc định `contamination`; xếp hạng và cắt top-k theo ngân sách 0,5/1/2%; báo AP, PR-AUC, MCC; không hiệu chuẩn xác suất. | Không thể đọc điểm IF/LOF/RF như xác suất lỗi; muốn chọn ngưỡng theo chi phí cần hiệu chuẩn trên Validation hoặc tập mới, rồi kiểm chứng. |
| Chia tập ngẫu nhiên, không có thời gian/nhà máy | Một lần chia phân tầng seed 42; không có cột thời gian, nhà máy, ca hay lô. | Giữ Validation/Test riêng để chọn/chấm; không dùng Test để chọn tham số; ghi rõ Test từng được dùng trong báo cáo lịch sử Tuần 2 ban đầu. | Không đo được dịch chuyển phân phối hay suy rộng ra lô tương lai; cần tập kiểm tra theo thời gian/nhà máy cho triển khai thật. |
| Dữ liệu ẩn danh, thiếu chi phí và ngữ cảnh | Không có đơn vị vật lý, thứ tự công nghệ, loại sản phẩm, chi phí kiểm tra, chi phí xử lý, tổn thất bỏ sót hay mức độ nghiêm trọng. | Chỉ diễn giải là tương quan thống kê; không quy kết nhân quả, không tuyên bố ngân sách tối ưu kinh tế; ghi giới hạn trong từng mục và mục 8.3. | Muốn hành động kỹ thuật cần ghép thêm dữ liệu vận hành, phiếu kiểm tra cuối, lịch sử hiệu chuẩn cảm biến và chi phí thực tế. |
| Mẫu 20 hồ sơ có mục đích, ngưỡng sát nhau | 5 hồ sơ mỗi nhóm TP/FP/FN/TN chọn theo hạng cách đều; hạng 2.366/2.367/2.368 có điểm 0,425352/0,425348/0,425340. | Nêu rõ quy tắc chọn trước; dùng để giải thích cơ chế đúng/sai (M7, Q4), không ước lượng tỷ lệ; nêu giới hạn IQR bị phóng đại. | Không đại diện tỷ lệ lỗi toàn xưởng; gần ngưỡng top-k, vài phần triệu điểm quyết định gọi kiểm tra; cần đọc kèm chi phí và quy trình kiểm tra. |
| Apriori trên Train đã làm giàu lỗi | Nền Train 5,5219% so với Validation 0,5812%; 15 luật cuối có 27–50 lỗi Validation mỗi luật; support rất nhỏ. | Khai phá 1–3 trạm trên Train; chọn top 15 theo lift Train; kiểm chứng toàn bộ trên Validation; không dùng Test; không cộng hits giữa các luật. | Confidence Train cao hơn thực tế nhiều lần; luật chỉ phủ một phần nhỏ lỗi; luật có thể trùng sản phẩm; chưa kiểm soát lô/thời gian/cảm biến nên không phải nhân quả. |

### B.2. Khai báo sử dụng công cụ AI cho báo cáo Tuần 1–3

Bản khóa `reports/final/ban_nop/Bao_cao.docx` đã có mục “Khai báo sử dụng AI” ở phần phụ lục: “Trợ lý AI hỗ trợ rà soát mã, viết và chạy kiểm thử, xây dựng thực nghiệm, tổng hợp bảng biểu và soạn thảo báo cáo. Người thực hiện cần kiểm tra kết quả, nguồn tham khảo và phần diễn giải trước khi nộp.” Báo cáo Tuần 1–3 này là tài liệu bổ trợ, không sửa bản khóa, và khai báo cụ thể hơn như sau:

**Bảng B.2.** Khai báo sử dụng công cụ AI cho báo cáo Tuần 1–3.

| Hạng mục | Nội dung |
| --- | --- |
| Công cụ | Trợ lý AI **OpenCode**, mô hình **DeepSeek V4.1 Flash** (mã mô hình `deepseek-v4.1-flash-free`). |
| Thời điểm | Trong quá trình soạn báo cáo Tuần 1–3 (`[Bổ sung: ngày hoàn tất nếu cần]`). |
| Mục đích | Đọc mã nguồn, đọc các tệp CSV/manifest đã khóa trong `results/study/`, tổng hợp số liệu, soạn bản thảo báo cáo Tuần 1–3 và kiểm tra định dạng bảng. |
| Nội dung đã hỗ trợ | Rà soát cấu trúc báo cáo; đối chiếu số liệu từ CSV đã khóa; tạo bảng từ CSV; soạn thảo diễn giải; gợi ý câu hỏi và hướng trả lời vấn đáp. |
| Nội dung không thực hiện | Không tạo dữ liệu mới; không huấn luyện lại mô hình; không chọn hoặc tinh chỉnh tham số trên Test; không sửa `reports/final/ban_nop/`; không tự bịa tên thành viên, ngày tải, giấy phép hoặc điểm rubric. |
| Kiểm chứng và trách nhiệm | Người/nhóm thực hiện phải đọc lại toàn văn, kiểm tra số liệu, nguồn tham khảo và phần diễn giải trước khi nộp; người nộp chịu trách nhiệm cuối cùng về nội dung. Khai báo này không thay thế khai báo AI của bản nộp chính thức; nếu quy định yêu cầu cập nhật bản khóa, thực hiện qua quy trình nộp, không tự sửa tệp khóa. |

### B.3. Nhật ký thực hiện Tuần 1–3 (mẫu điền)

Bảng B.3 chỉ ghi công việc và bằng chứng kỹ thuật đã có trong repo; **không tự điền ngày, người thực hiện hay xác nhận**. Các ô `[Bổ sung: ...]` do nhóm/giảng viên điền. Mốc ngày chỉ ghi khi đã có trong `PROGRESS.md`; nơi không có thì để `[Bổ sung]`.

**Bảng B.3.** Nhật ký thực hiện theo tuần (phần việc và bằng chứng; ngày/người/xác nhận để trống có chủ đích).

| Tuần/phần | Công việc chính | Đầu ra và bằng chứng | Mốc kỹ thuật đã ghi | Ngày thực hiện | Người thực hiện | Xác nhận |
| --- | --- | --- | --- | --- | --- | --- |
| Tuần 1 (M1–M2 chuẩn bị) | Đọc lược đồ; đọc hai lượt theo khối 5.000 dòng; kiểm tra `Id`/`Response`; phân tầng 60/20/20 seed 42 trước khi lấy mẫu; giữ 70.612 sản phẩm đạt + 4.127 lỗi Train; xuất 3 Parquet và đối chiếu; EDA độ thiếu, ngoại lệ, tương quan. | `src/week1.py`; `data/processed/week1/{summary.json,train.parquet,validation.parquet,test.parquet,columns.csv,stations.csv,features.csv}`; `results/study/audit/audit.json`; `results/study/mining/{descriptive.csv,correlation.csv,coobserved.csv}`. | Nghiệm thu Tuần 1 ngày 14/12/2026 (`PROGRESS.md` mục 2). | `[Bổ sung: ngày thực hiện]` | `[Bổ sung: thành viên]` | `[Bổ sung: xác nhận]` |
| Tuần 2 (M2–M3) | `MedianRoute` + `RouteFeatures` (536 đặc trưng, 2.289 mẫu lộ trình); dò cấu hình IF/LOF trên Validation 1%; khóa cấu hình; chấm Test ba ngân sách; ghi manifest. | `src/study_data.py`; `src/feature_engineering.py`; `src/isolation_forest.py`; `src/lof.py`; `src/study_models.py`; `results/study/prepare/*`; `results/study/models/{trials.csv,validation.csv,lock.json,importance.csv}`; `results/study/final/{budgets.csv,scores.parquet}`. | Nghiệm thu ban đầu ngày 14/12/2026 (`PROGRESS.md` mục 3); kết quả cuối kỳ trong `results/study/` thay thế pipeline Tuần 2 ban đầu. | `[Bổ sung: ngày thực hiện]` | `[Bổ sung: thành viên]` | `[Bổ sung: xác nhận]` |
| Tuần 3 (M4–M6) | Chọn cấu hình RF A/B ở 10% nhãn; khóa cấu hình; huấn luyện bốn mức nhãn 10/25/50/100%; chấm Validation/Test; tính lợi ích biên; chạy độ nhạy seed 42–44. | `results/study/models/{trials.csv,validation.csv,lock.json,importance.csv}`; `results/study/final/budgets.csv`; `results/study/sensitivity/{validation_seeds.csv,README.md}`; `results/study/figures/labels.png`. | Chưa có ngày nghiệm thu riêng trong `PROGRESS.md`: `[Bổ sung: ngày nghiệm thu Tuần 3 nếu có]`. | `[Bổ sung: ngày thực hiện]` | `[Bổ sung: thành viên]` | `[Bổ sung: xác nhận]` |
| Tuần 4 / khai phá bổ sung (M7, Q3–Q4) | Thống kê trạm/lộ trình Train–Validation; Apriori 1–3 trạm chọn top 15 trên Train, kiểm chứng Validation; chọn 20 hồ sơ IF top 1% Test (5/nhóm); đối chiếu Gini. | `src/study_mining.py`; `results/study/mining/{train_stations.csv,validation_stations.csv,train_routes.csv,validation_routes.csv,rules.csv,support_grid.csv,by_class.csv}`; `results/study/final/cases.csv`; `results/study/models/importance.csv`. | Chưa có ngày nghiệm thu riêng trong `PROGRESS.md`: `[Bổ sung: ngày]`. Phần này được đưa vào báo cáo Tuần 1–3 để trả lời trọn M7/Q3–Q4, không tính là khối lượng Tuần 3. | `[Bổ sung: ngày thực hiện]` | `[Bổ sung: thành viên]` | `[Bổ sung: xác nhận]` |
| Tổng hợp báo cáo Tuần 1–3 | Đối chiếu số liệu từ `results/study/`, soạn báo cáo bổ trợ, tạo bảng từ CSV, kiểm tra định dạng và chú thích nguồn. | `reports/week1-3/BAO_CAO_TUAN_1_3.md` (và bản chuyển đổi nếu có); `PROGRESS.md`; `reports/final/VAN_DAP.md`. | Không có mốc ngày riêng: `[Bổ sung: ngày hoàn tất]`. | `[Bổ sung: ngày thực hiện]` | `[Bổ sung: thành viên]` | `[Bổ sung: xác nhận]` |

### B.4. Danh mục bằng chứng và manifest đã khóa

Tất cả tệp dưới đây thuộc bản cuối kỳ đã khóa trong `results/study/` (trừ ghi chú lịch sử); manifest lưu SHA-256 đầu vào/đầu ra, thời gian và peak RSS. Báo cáo Tuần 1–3 chỉ đọc, không sửa các tệp này.

**Bảng B.4.** Danh mục nguồn và bằng chứng chính.

| Nhóm | Đường dẫn chính | Nội dung chính/kiểm chứng | Ghi chú |
| --- | --- | --- | --- |
| Dữ liệu đầu vào | `data/raw/train_numeric.csv`; `data/processed/week1/` | 1.183.747 dòng × 970 cột; `summary.json`; 3 Parquet; `columns.csv`, `features.csv`, `stations.csv`, `label_distribution.csv`. | Đầu vào gốc; ngày tải/giấy phép cần `[Bổ sung]` ở bản nộp. |
| Đối chiếu chia tập | `results/study/audit/audit.json` | 237 row group mỗi tệp; 0 `Id` trùng; 0 `Id` giao tập; số dòng 74.739 / 236.750 / 236.749. | Thời gian 41,774 s; peak RSS 508,49 MiB (mục 1.2.3). |
| Tiền xử lý cuối kỳ | `results/study/prepare/` | `schema.csv` (70.612; 968; 476; 2.289; 536); `features.csv`; `before.csv`/`after.csv`; `processor.joblib`; `train.npy`; `validation.npy`; `manifest.json`. | 45,499 s; 1.109,80 MiB; chỉ fit trên Train đạt. |
| Chọn mô hình | `results/study/models/` | `trials.csv` (9 dòng tham số); `validation.csv` (21 dòng Validation); `lock.json` (cấu hình IF/LOF/RF đã khóa); `importance.csv` (536 Gini); `*.joblib`; `validation_scores.parquet`; `manifest.json`. | 135,506 s; 1.012,86 MiB. |
| Chấm Test cuối kỳ | `results/study/final/` | `budgets.csv` (21 dòng Test); `scores.parquet`; `test.npy`; `cases.csv` (20 hồ sơ); `manifest.json`. | 46,071 s; 1.211,35 MiB; không dùng để chọn lại tham số. |
| Khai phá trạm/lộ trình/Apriori | `results/study/mining/` | `train_stations.csv`, `validation_stations.csv`; `train_routes.csv`, `validation_routes.csv`; `rules.csv` (15 luật); `support_grid.csv`; `descriptive.csv`; `correlation.csv`; `coobserved.csv`; `by_class.csv`; `manifest.json`. | 65,396 s; 804,00 MiB; Validation dùng kiểm chứng, không chọn lại luật. |
| Độ nhạy mẫu nhãn | `results/study/sensitivity/` | `validation_seeds.csv` (10 dòng: 3 seed cho 10/25/50%, 1 dòng cho 100%); `README.md`; `manifest.json`. | 109,077 s; 985,32 MiB. |
| Biểu đồ nguồn | `results/study/figures/` | 16 tệp PNG; `captions.json`; `manifest.json`. | 6,762 s; 299,16 MiB; bản khóa chỉ dùng 9 hình theo bố cục 20 trang. |
| Mã nguồn | `src/week1.py`, `src/study_data.py`, `src/feature_engineering.py`, `src/isolation_forest.py`, `src/lof.py`, `src/study_models.py`, `src/evaluation.py`, `src/baseline.py`, `src/study_mining.py` | Logic đọc/chia tập, `MedianRoute`/`RouteFeatures`, IF/LOF, RF, chỉ số đánh giá, Apriori, chọn hồ sơ. | `src/study_models.py::assess` xác định công thức top-k. |
| Sổ tay và lịch sử | `notebooks/01–11`; `results/study/notebooks_manifest.json`; `results/metrics/`; `results/tables/` | Notebook minh họa; `results/metrics/` và `results/tables/` là pipeline Tuần 2 **ban đầu**. | Chỉ dùng để truy vết lịch sử (mục 2.6); không phải kết quả cuối kỳ. |
| Bản nộp khóa | `reports/final/ban_nop/{Bao_cao.docx,Bao_cao.pdf,Thuyet_trinh.pptx,manifest.json}`; `reports/final/VAN_DAP.md` | Báo cáo 7 chương, 20 trang A4, 7 bảng, 9 hình; 60 câu vấn đáp. | **Không sửa** trong phạm vi báo cáo Tuần 1–3. |
| Trạng thái xác minh | `PROGRESS.md` | Nghiệm thu kỹ thuật M1–M4 và Apriori; TC1–TC8 **NOT VERIFIED**; xác nhận cá nhân **BLOCKED**; bảng phân công/nhật ký còn `[Bổ sung]`. | Không tự quy đổi điểm rubric. |

### B.5. Mẫu bảng phân công và xác nhận

Bảng B.5 là biểu mẫu để thay phần đang để `[Bổ sung]` trong bản khóa khi có thông tin xác nhận. Báo cáo Tuần 1–3 **không tự điền** tên, mã số, tỷ lệ hay chữ ký. `PROGRESS.md` ghi: “BLOCKED · Xác nhận cá nhân. Danh sách nhóm, giảng viên, chữ ký, nhật ký và tỷ lệ đóng góp trong hồ sơ nộp cần người có trách nhiệm xác nhận.”

**Bảng B.5.** Mẫu bảng phân công, đóng góp và xác nhận (điền sau khi có xác nhận).

| Vai trò/thành viên | Họ và tên | MSSV/lớp | Nội dung đóng góp chính | Tỷ lệ (%) | Ngày xác nhận | Chữ ký |
| --- | --- | --- | --- | --- | --- | --- |
| Thành viên 1 | `[Bổ sung: họ tên]` | `[Bổ sung: MSSV/lớp]` | `[Bổ sung: công việc, sản phẩm]` | `[Bổ sung: %]` | `[Bổ sung: ngày]` | `[Bổ sung: ký]` |
| Thành viên 2 | `[Bổ sung: họ tên]` | `[Bổ sung: MSSV/lớp]` | `[Bổ sung: công việc, sản phẩm]` | `[Bổ sung: %]` | `[Bổ sung: ngày]` | `[Bổ sung: ký]` |
| Thành viên khác (nếu có) | `[Bổ sung: họ tên]` | `[Bổ sung: MSSV/lớp]` | `[Bổ sung: công việc, sản phẩm]` | `[Bổ sung: %]` | `[Bổ sung: ngày]` | `[Bổ sung: ký]` |
| Giảng viên/người xác nhận | `[Bổ sung: họ tên]` | — | Xác nhận nhật ký, phân công và tỷ lệ đóng góp | — | `[Bổ sung: ngày]` | `[Bổ sung: ký]` |
| Tổng | — | — | — | `[Bổ sung: 100% khi đủ xác nhận]` | — | — |

### B.6. Các mục cần xác nhận trước khi nộp

**Bảng B.6.** Hạng mục còn mở và việc cần làm trước khi nộp.

| Hạng mục | Hiện trạng trong repo/tài liệu | Việc cần làm trước khi nộp |
| --- | --- | --- |
| Phân công, họ tên, MSSV, tỷ lệ đóng góp, chữ ký, ngày xác nhận | Bản khóa để `[Bổ sung]`; `PROGRESS.md`: xác nhận cá nhân **BLOCKED**. | Nhóm điền theo mẫu B.5 sau khi có xác nhận của người có trách nhiệm; không tự bịa. |
| Ngày tải dữ liệu, phiên bản dữ liệu, câu chữ giấy phép/quy tắc sử dụng Kaggle | Bản khóa trích nguồn [1] và nhắc `/rules`; repo không ghi ngày tải cụ thể. | Ghi ngày tải thực tế và trích điều khoản sử dụng phù hợp; không mặc định dữ liệu là công cộng không điều kiện. |
| Ngày nghiệm thu Tuần 3 và các mốc Tuần 4 (nếu cần trong nhật ký) | `PROGRESS.md` chỉ ghi ngày nghiệm thu Tuần 1 và Tuần 2 ban đầu 14/12/2026. | Bổ sung ngày thực tế từ nhật ký nhóm nếu biểu mẫu yêu cầu. |
| Điểm rubric TC1–TC8 và quy đổi điểm | `PROGRESS.md`: **NOT VERIFIED**; chưa có mô tả/trọng số chính thức. | Chờ giảng viên xác nhận; không tự quy đổi điểm trong báo cáo. |
| Khai báo AI ở bản khóa | Bản khóa ghi “Trợ lý AI” chung; báo cáo Tuần 1–3 khai báo cụ thể OpenCode/DeepSeek V4.1 Flash ở B.2. | Kiểm tra quy định môn học xem có cần ghi tên công cụ/phiên bản trong bản khóa không; nếu có, cập nhật qua quy trình nộp, không sửa tệp khóa trực tiếp trong phạm vi này. |
| Thư mục tham khảo và trích dẫn | Bản khóa có [1]–[4]; báo cáo bổ sung [5]–[6]. | Đối chiếu lại năm, trang, DOI, tên hội nghị/tạp chí và ngày tải [1]; thống nhất định dạng trích dẫn giữa các bản. |
| Môi trường tái lập và thời gian chạy | `PROGRESS.md` ghi Python 3.11.18 trong Conda `dm12`; manifest ghi thời gian và RSS của một lần chạy. | Nếu yêu cầu nộp môi trường, ghi rõ phiên bản scikit-learn/pandas/NumPy và phần cứng; không dùng thời gian làm chỉ tiêu so sánh. |
| Đồng bộ bản khóa Word/PDF/PPTX | Báo cáo Tuần 1–3 là tài liệu bổ trợ; `reports/final/ban_nop/` không bị sửa. | Nếu cần cập nhật bản khóa, thực hiện ở quy trình riêng và kiểm tra manifest/SHA-256; không sửa trực tiếp trong `reports/final/ban_nop/`. |

---

## Phụ lục C. Công thức chính và quy ước tính

Phụ lục này ghi lại các công thức chính đã dùng trong mã nguồn và cách đọc số trong báo cáo. Ký hiệu chung: `N` là số sản phẩm của tập đang xét; `D` là số sản phẩm lỗi (`Response = 1`); `π = D/N` là tỷ lệ lỗi nền; `k` là số lượt kiểm tra tại một ngân sách.

### C.1. Ngân sách kiểm tra, kỳ vọng ngẫu nhiên và Accuracy

- Với ngân sách `b ∈ {0,005; 0,01; 0,02}`, số lượt kiểm tra là `k = floor(N × b)`. Trong mã `src/study_models.py::assess`, ngân sách được biểu diễn bằng phần nghìn `budget ∈ {5, 10, 20}` và tính `k = len(y) × budget // 1000`.
- Test: `N = 236.749`, `D = 1.376`, `π = 0,581206%`; `k = 1.183 / 2.367 / 4.734` lần lượt tại `0,5% / 1% / 2%`.
- Validation: `N = 236.750`, `D = 1.376`, `π = 0,581204%`; `k = 1.183 / 2.367 / 4.735`.
- Kỳ vọng số lỗi bắt được của xếp hạng ngẫu nhiên tại top-k: `E[TP] = k × D/N = kπ`. Với 1%: Test `13,757152` lỗi; Validation `13,757094` lỗi (báo cáo làm tròn 13,757).
- `Accuracy = (TP + TN) / N`. Nếu dự đoán tất cả là hàng đạt thì `Accuracy = 1 − π`, tức **99,4188%** trên Test và **99,4189%** trên toàn CSV, nhưng `TP = 0`. Vì vậy báo cáo không dùng Accuracy để so sánh mô hình.

### C.2. Chia tập, lấy mẫu nhãn và tiền xử lý `MedianRoute`

- **Phân tầng:** chia 60/20/20 theo từng lớp `Response`, seed 42, phân bổ phần dư lớn nhất; thực hiện trước khi lấy mẫu. Kết quả: Train đầy đủ 706.121 đạt + 4.127 lỗi; Validation 235.374 đạt + 1.376 lỗi; Test 235.373 đạt + 1.376 lỗi. Train sau lấy mẫu còn 70.612 đạt + 4.127 lỗi = 74.739 dòng.
- **Lấy mẫu mức nhãn:** với `p ∈ {0,10; 0,25; 0,50; 1,00}`, số lỗi Train được giữ là `n(p) = max(1, floor(4.127 × p))`, tức **412 / 1.031 / 2.063 / 4.127**. Mã hoán vị các chỉ số lỗi Train bằng `numpy.random.default_rng(42)`, lấy tiền tố `n(p)` (các tập lồng nhau) và luôn giữ toàn bộ 70.612 hàng đạt. Validation/Test vẫn giữ đủ 1.376 lỗi.
- **Chọn cảm biến:** với cảm biến `j`, đếm `count_j` là số sản phẩm **đạt** trong 70.612 hàng đạt Train có giá trị không thiếu. Giữ cảm biến nếu `count_j × 20 ≥ 70.612`, tương đương `count_j / 70.612 ≥ 0,05` (ít nhất 5% quan sát trên tập đạt). Có **476/968** cảm biến được giữ.
- **Điền thiếu:** với mỗi cảm biến được giữ, `x̃_ij = x_ij` nếu `x_ij` không thiếu; ngược lại `x̃_ij = median_j({x_kj : k ∈ Train, Response_k = 0})`. Trung vị được tính trên đúng 70.612 hàng đạt, theo từng nhóm 32 cột, lưu trong `processor.joblib`. Không điền `0` vì `0` là giá trị đo hợp lệ.
- **Cờ trạm và cờ dây chuyền:** tính trên đủ 968 cảm biến gốc, **trước khi điền**. Với trạm `s`, `O_s(x) = 1` nếu tồn tại cảm biến `j` thuộc trạm `s` mà `x_j` không thiếu; ngược lại `O_s(x) = 0`. Với dây chuyền `l ∈ {L0, L1, L2, L3}`, `O_l(x) = 1` nếu tồn tại trạm `s` thuộc `l` có `O_s(x) = 1`.
- **Năm chỉ số tóm tắt:** `station_count = Σ_{s=1}^{50} O_s(x)`; `line_count = Σ_{l=0}^{3} O_l(x)`; `measurement_count = Σ_{j=1}^{968} 1[x_j quan sát được]`; `missing_count = 968 − measurement_count`; `missing_fraction = 1 − measurement_count / 968`.
- **Tần suất lộ trình:** gói 50 bit `O_s(x)` thành mã `mask(x)`; `route_frequency(x) = số hàng đạt Train có cùng mask(x) / 70.612`. Nếu mẫu trạm chưa từng gặp trong 70.612 hàng đạt Train thì `route_frequency(x) = 0`. Có **2.289** mẫu trạm phân biệt trong tập tham chiếu này.
- **Tổng số đặc trưng:** `476` cảm biến đã điền + `50` cờ trạm + `5` chỉ số tóm tắt + `4` cờ dây chuyền + `1` `route_frequency` = **536**.
- **Ngoại lệ Tukey:** một ô `x_ij` bị đánh dấu ngoại lệ nếu `x_ij < Q1_j − 1,5·IQR_j` hoặc `x_ij > Q3_j + 1,5·IQR_j`, với `IQR_j = Q3_j − Q1_j` tính trên Train lấy mẫu. Có **291.648** ô bị đánh dấu trên 968 cảm biến; không xóa các ô này.
- **Độ lệch tín hiệu cho 20 hồ sơ:** `dev_j(x) = |x_j − median_j| / IQR_j` nếu `IQR_j > 0`, bỏ qua cảm biến có `IQR_j = 0`. `median_j` và `IQR_j` lấy từ `results/study/mining/descriptive.csv` trên **74.739 dòng Train lấy mẫu** (không phải 70.612 hàng đạt). Mỗi hồ sơ nêu hai `dev_j` lớn nhất trong bảng 5.2.

### C.3. Isolation Forest (IF)

- Với cây `t` trong rừng (`T = 64` cây), `h_t(x)` là độ dài đường đi từ gốc đến lá cô lập `x` (số cạnh). Độ dài trung bình: `E[h(x)] = (1/T) Σ_{t=1}^{T} h_t(x)`.
- Hàm chuẩn hóa độ dài đường đi của cây tìm kiếm nhị phân: `c(n) = 2H(n − 1) − 2(n − 1)/n` với `n > 1`, `c(1) = 0`, trong đó `H(i) = ln(i) + γ` và `γ ≈ 0,5772156649` là hằng số Euler–Mascheroni.
- Điểm bất thường lý thuyết: `s_IF(x) = 2^{−E[h(x)] / c(n)}`, nhận giá trị trong `(0, 1]`; `s_IF(x)` càng gần 1 thì `x` càng bị cô lập nhanh và càng bất thường.
- Trong scikit-learn, `score_samples_IF(x)` trả về giá trị đối của điểm trên cùng thang, nên báo cáo dùng `z_IF(x) = −score_samples_IF(x)` và xếp hạng giảm dần `z_IF`. Không dùng `decision_function`/`contamination` để cắt ngưỡng; mọi so sánh dùng top-k theo ngân sách.
- Cấu hình đã khóa: `IsolationForest(n_estimators=64, max_samples=512, n_jobs=1, random_state=42)`, học từ **16.384 sản phẩm đạt** rút ngẫu nhiên từ 70.612 hàng đạt Train (`default_rng(42)`).
- Dò tham số trên Validation 1%: `max_samples=128` được 14 lỗi, AP 0,006166; `max_samples=512` được 14 lỗi, AP 0,006224. Tiêu chí `(Precision@1%, AP)` chọn 512.

### C.4. Local Outlier Factor (LOF)

- Pipeline: `StandardScaler → PCA(n_components=8, svd_solver="randomized", random_state=42) → LocalOutlierFactor(n_neighbors=35, novelty=True, algorithm="kd_tree", n_jobs=1)`, fit trên **2.048 sản phẩm đạt** rút từ 70.612 hàng đạt Train. Chuẩn hóa và PCA đều fit bên trong pipeline trên mẫu đạt này.
- Trong không gian 8 chiều sau PCA, dùng khoảng cách Euclid. Với điểm `p`, `N_k(p)` là tập `k` láng giềng gần nhất của `p` trong tập tham chiếu, `d(p, o)` là khoảng cách giữa `p` và `o`.
- Khoảng cách tiếp cận (reachability distance): `reach_k(p, o) = max{d_k(o), d(p, o)}`, trong đó `d_k(o)` là khoảng cách từ `o` tới láng giềng thứ `k` của `o`.
- Mật độ tiếp cận cục bộ: `lrd_k(p) = 1 / [ (1/|N_k(p)|) Σ_{o ∈ N_k(p)} reach_k(p, o) ]`.
- Hệ số ngoại lệ cục bộ: `LOF_k(p) = [ (1/|N_k(p)|) Σ_{o ∈ N_k(p)} lrd_k(o) ] / lrd_k(p)`. `LOF_k(p) ≈ 1` nghĩa là mật độ địa phương tương tự láng giềng; `LOF_k(p) > 1` là bất thường cục bộ.
- Với `novelty=True`, `score_samples_LOF(x)` trả giá trị đối của LOF để điểm càng cao càng bình thường; báo cáo dùng `z_LOF(x) = −score_samples_LOF(x)` (càng cao càng bất thường). Không dùng `contamination`.
- Dò tham số trên Validation 1%: `k=15` được 13 lỗi, AP 0,008113; `k=35` được 16 lỗi, AP 0,007562. Tiêu chí ưu tiên `Precision@1%` (số lỗi tại top 1%) chọn `k=35`; AP/PR-AUC/ROC-AUC vẫn được báo cáo đầy đủ.

### C.5. Random Forest (RF) và `class_weight`

- Với nút `t`, gọi `p_{t,c}` là tỷ lệ mẫu (có trọng số lớp) thuộc lớp `c` tại nút. Độ tạp chất Gini: `Gini(t) = 1 − Σ_c p_{t,c}²`; với bài toán nhị phân, `Gini(t) = 2p(1 − p)` nếu `p = p_{t,1}`.
- Khi chia nút `t` theo đặc trưng `j` tại ngưỡng `s`: `ΔGini(t, j, s) = Gini(t) − (W_L/W_t) Gini(t_L) − (W_R/W_t) Gini(t_R)`, trong đó `W_L`, `W_R`, `W_t` là tổng trọng số mẫu tại nút con trái, nút con phải và nút cha. Cây chọn `(j, s)` làm `ΔGini` lớn nhất.
- `class_weight="balanced"` gán trọng số lớp `w_c = N / (2 N_c)`, với `N = N_0 + N_1`. Ở mức 10% nhãn: `N = 70.612 + 412 = 71.024`, `N_0 = 70.612`, `N_1 = 412`, suy ra `w_0 = 0,502917`, `w_1 = 86,194175`; tỷ số `w_1/w_0 ≈ 171,39`. Ở mức 100% nhãn, `w_0 = 0,529223`, `w_1 = 9,054882` (tỷ số ≈ 17,11). Trọng số làm xác suất dự đoán lệch khỏi tần suất thực nên chỉ dùng để xếp hạng, không đọc như xác suất hiệu chuẩn.
- Dự đoán của rừng: `p̂_1(x) = (1/T) Σ_{t=1}^{T} p_{t,1}(x)`; báo cáo dùng `z_RF(x) = p̂_1(x)`. Cấu hình đã khóa: `T = 48`, `max_depth = 10`, `min_samples_leaf = 6`, `class_weight="balanced"`, `criterion="gini"`, `bootstrap=True`, `random_state=42`. Cấu hình B đã thử nhưng không chọn: `T = 72`, `max_depth = 16`, `min_samples_leaf = 3`, `class_weight="balanced_subsample"`.
- Độ quan trọng Gini (mean decrease in impurity): `Imp(j) = (1/T) Σ_{t=1}^{T} Σ_{nút t chia theo j} (W_t/W) ΔGini(t)`, sau đó chuẩn hóa để tổng trên 536 đặc trưng bằng 1. Trong `importance.csv` của RF100 có **85 đặc trưng** có độ quan trọng bằng 0.

### C.6. Apriori cho tập trạm và nhãn lỗi

- Mỗi sản phẩm Train lấy mẫu `i` (`N = 74.739`) có tập trạm quan sát được `x_i ⊆ {1, …, 50}` lấy từ 50 cờ trạm; nhãn `Y_i = 1` nếu `Response = 1`. Có `D = 4.127` lỗi, nền `p = D/N = 5,5219%`.
- Với tập tiền đề `A` gồm 1–3 trạm:
  - `count(A) = |{i : A ⊆ x_i}|` (số sản phẩm có mặt mọi trạm trong `A`);
  - `hits(A) = |{i : A ⊆ x_i và Y_i = 1}|`;
  - `support(A→Y) = hits(A) / N = P(A và Y = 1)`;
  - `confidence(A→Y) = hits(A) / count(A) = P(Y = 1 | A)`;
  - `lift(A→Y) = confidence(A→Y) / p`;
  - `leverage(A→Y) = hits(A)/N − (count(A)/N)·(D/N)`.
- Điều kiện để một tập mục được xét là `hits(A) ≥ max(10, ceil(0,001 × 74.739)) = 75` (tức `support(A→Y) ≥ 75/74.739 ≈ 0,1003%`). Thuật toán dựa vào tính chất đóng xuống: nếu `A` không đạt thì mọi tập cha của `A` cũng không được xét.
- Lọc luật: `count(A) ≥ 100`; `lift(A→Y) > 1`; `confidence(A→Y) > max(p, max_{B ⊊ A} confidence(B→Y)) + 0,002`. Nghĩa là thêm trạm phải cải thiện confidence ít nhất 0,2 điểm phần trăm so với nền và mọi tiền đề con.
- Sắp xếp luật đã lọc theo khóa `(−lift, −hits)` trên Train, lấy **tối đa 15 luật**; sau đó tính toàn bộ chỉ số trên **Validation** (`N = 236.750`, `D = 1.376`, nền `p = 0,5812%`) mà không chọn lại luật. Không dùng Test cho Apriori.
- `support_grid.csv` đếm với `s ∈ {0,001; 0,002; 0,005}` số tập mục 1–3 trạm có `support(A→Y) ≥ s` (2.701 / 1.973 / 995) và số luật đã lọc có support `≥ s` (57 / 21 / 6). Đây là thống kê trên các tập đã qua điều kiện `hits ≥ 75`, không phải chạy lại Apriori với ngưỡng khác.
- Không cộng `hits` giữa các luật vì một sản phẩm có thể khớp nhiều tiền đề; không suy ra quan hệ nhân quả.

### C.7. Chỉ số đánh giá tại top-k

- Với điểm số được xếp giảm dần (hòa giữ thứ tự dòng theo `np.argsort(-scores, kind="stable")`), gọi `top-k` là `k` sản phẩm đầu. Ma trận nhầm lẫn tại ngân sách:
  - `TP = số lỗi trong top-k`;
  - `FP = k − TP` (hàng đạt bị gọi kiểm tra);
  - `FN = D − TP` (lỗi bị bỏ sót);
  - `TN = (N − D) − FP = N − D − k + TP`.
- `Precision@k = TP / k`; `Recall@k = TP / D`.
- `Lift@k = Precision@k / π = TP / (kπ) = TP / E[TP]`; với xếp hạng ngẫu nhiên kỳ vọng lift bằng 1.
- `MCC = (TP·TN − FP·FN) / sqrt((TP + FP)(TP + FN)(TN + FP)(TN + FN))`; MCC bằng 0 khi mô hình không tốt hơn ngẫu nhiên, âm khi xếp hạng kém ngẫu nhiên tại top-k.
- `AP = Σ_{n=1}^{D} (R_n − R_{n−1}) P_n`, với `R_0 = 0`, `P_n = TP_n/(TP_n + FP_n)`, `R_n = TP_n/D` tại ngưỡng của lỗi dương thứ `n`; tương đương `sklearn.metrics.average_precision_score`.
- `PR-AUC` là diện tích hình thang dưới đường precision–recall do `precision_recall_curve` trả về: `PR-AUC = Σ_i (R_i − R_{i−1})(P_i + P_{i−1})/2`; tương đương `sklearn.metrics.auc(recall, precision)`. AP và PR-AUC gần nhau nhưng không đồng nhất vì AP dùng tổng theo bước recall còn PR-AUC nội suy hình thang.
- `ROC-AUC = P(điểm của một lỗi ngẫu nhiên > điểm của một hàng đạt ngẫu nhiên) + 0,5·P(hòa)`, tính bằng `sklearn.metrics.roc_auc_score`; đo chất lượng xếp hạng toàn miền nên dễ lạc quan khi lớp lỗi chỉ chiếm 0,5812%.
- Xếp hạng ngẫu nhiên: `s_i ~ Uniform(0, 1)` bằng `numpy.random.default_rng(42).random(N)`, không học từ dữ liệu; `E[TP] = kπ`.

### C.8. Quy ước hiển thị và làm tròn

- Tỷ lệ phần trăm = `100 × tỷ số`; báo cáo dùng dấu chấm hàng nghìn, dấu phẩy thập phân theo cách viết số Việt Nam; riêng ID sản phẩm giữ nguyên dạng số không tách hàng nghìn (ví dụ `2169985`).
- Precision/Recall/Lift hiển thị theo % hoặc số lần tùy cột; AP/PR-AUC/ROC-AUC/MCC giữ 6 chữ số sau dấu phẩy; Lift làm tròn 2 chữ số; một số bảng hiển thị % với 2–4 chữ số thập phân.
- Số liệu trong báo cáo lấy từ các tệp đã khóa; nếu có chênh lệch ở chữ số cuối do làm tròn hiển thị, giá trị trong CSV là chuẩn.
- Ký hiệu `−` trong báo cáo là dấu âm toán học (U+2212), không phải dấu gạch nối.
