# DM26-12 — Phát hiện sản phẩm lỗi trên dây chuyền Bosch

**Nhóm 2 | Đồ án Khai phá dữ liệu | Phiên bản V3**

Trường Đại học Thủy Lợi – Phân hiệu TP.HCM, ngành Trí tuệ nhân tạo.

## 1. Thành viên

| STT | Họ và tên | Vai trò đề xuất |
|---|---|---|
| 1 | **Trần Anh Hải** | Tích hợp pipeline, khai phá đặc trưng nâng cao, huấn luyện và đánh giá mô hình |
| 2 | Lê Trung Hiếu | Khảo sát dữ liệu, tiền xử lý, trực quan hóa và phối hợp kiểm thử |

## 2. Giới thiệu

Đồ án sử dụng bộ dữ liệu [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data) để phát hiện sản phẩm lỗi dựa trên dữ liệu cảm biến, thuộc tính phân loại và thời gian tại các trạm sản xuất. Nhãn `Response = 1` biểu thị sản phẩm lỗi; `Response = 0` biểu thị sản phẩm không lỗi.

Dữ liệu huấn luyện gốc gồm 1.183.747 sản phẩm, trong đó 6.879 sản phẩm lỗi (khoảng 0,58%). Các thách thức chính là mất cân bằng nhãn, dữ liệu thiếu do tuyến sản xuất khác nhau, số chiều lớn và quan hệ thời gian giữa các sản phẩm.

**Phạm vi kiểm chứng chỉ gồm mẫu 1:1.** Mốc 70% cho Precision, Recall và F1 là mục tiêu nội bộ của nhóm. Final đạt mốc này khi phân tích hồi cứu. Tại thời điểm sản phẩm vừa hoàn tất, 25/30 biến không bảo đảm có sẵn. Past-only dùng năm biến còn lại và đạt F1 47,09%.

Xem [báo cáo nghiệm thu](BAO_CAO_NGHIEM_THU_DM12_V3.md), [kiểm tra dữ liệu](results/acceptance/v3_audit/balanced/checks.json) và [kết quả 1:1](results/acceptance/v3_audit/balanced/results.json).

## 3. Cài đặt và mở dự án

### 3.1. Tải mã nguồn

Yêu cầu: Git, Anaconda hoặc Miniconda, Python 3.11 và VS Code (khuyến nghị cài extension Python và Jupyter).

```powershell
git clone https://github.com/trananhhai2006/DM26-12-Bosch-Defect-Detection.git
cd DM26-12-Bosch-Defect-Detection
```

Nếu đã tải ZIP, giải nén và mở terminal tại thư mục chứa `src/`, `notebooks/` và `environment.yml`.

### 3.2. Cài đặt môi trường dm12

Ưu tiên sử dụng môi trường Conda đã xuất từ máy thực nghiệm:

```powershell
conda env create -f environment.yml
conda activate dm12
```

Nếu môi trường đã tồn tại, có thể dùng `conda env update -n dm12 -f environment.yml` hoặc kích hoạt môi trường hiện có. Phương án thay thế bằng pip (không cần thực hiện cả hai cách):

```powershell
conda create -n dm12 python=3.11 -y
conda activate dm12
python -m pip install -r requirements.txt
```

Các tệp môi trường được xuất trên Windows; nếu có gói hoặc đường dẫn riêng của máy thực nghiệm, cần điều chỉnh tương ứng. Kiểm tra môi trường:

```powershell
python --version
python -m pip check
python -c "import pandas, numpy, sklearn, lightgbm, pyarrow; print('IMPORT OK')"
```

### 3.3. Chuẩn bị dữ liệu

Tải dữ liệu từ Kaggle sau khi chấp nhận điều khoản cuộc thi. Giải nén các tệp `train_numeric.csv`, `train_categorical.csv`, `train_date.csv`, `test_numeric.csv`, `test_categorical.csv`, `test_date.csv` và `sample_submission.csv` vào `data/raw/` theo cấu trúc pipeline.

Dữ liệu gốc và các tệp trung gian lớn không được đưa lên GitHub. Cần tái tạo hoặc khôi phục các tệp trung gian mà notebook yêu cầu trước khi chạy lại toàn bộ. Tập Test có nhãn trong đồ án là holdout trích từ dữ liệu train gốc, không phải tập test chính thức không nhãn của Kaggle.

### 3.4. Mở notebook

```powershell
code .
```

Trong VS Code, mở thư mục `notebooks/`, chọn [notebook chính](notebooks/DM12_V3_FINAL.ipynb), chọn **Select Kernel → Python Environments → dm12**. Xem các output đã lưu nếu có; chỉ chạy lại các cell khi đã chuẩn bị đầy đủ dữ liệu và tệp phụ thuộc. Không huấn luyện lại mô hình chỉ để xem kết quả nghiệm thu.

Có thể mở bằng Jupyter nếu đã cài đặt:

```powershell
python -m jupyter notebook
```

## 4. Cấu trúc dự án

```text
DM26-12-Bosch-Defect-Detection/
├── README.md
├── requirements.txt
├── environment.yml
├── BAO_CAO_NGHIEM_THU_DM12_V3.md
├── notebooks/       # Notebook tổng hợp quy trình và hình ảnh
├── src/             # Mã nguồn xử lý, khai phá, chọn đặc trưng và mô hình
├── tests/           # Kiểm thử
├── results/         # Kết quả, hình ảnh và mô hình được lưu
└── data/raw/        # Dữ liệu tải riêng, không đưa lên GitHub
```

## 5. Quy trình thực hiện

| Giai đoạn | Nội dung | Đầu ra |
|---|---|---|
| 1. Hiểu dữ liệu | Phân tích nhãn, Numeric/Categorical/Date, missing values, phân bố cảm biến, dây chuyền và trạm | Bảng thống kê, biểu đồ EDA |
| 2. Tiền xử lý | Bảo toàn missing mask, kiểm tra chất lượng, chuyển đổi Parquet, chia theo thời gian và Random Undersampling | Train/Validation/Test cân bằng |
| 3. Khai phá | Đặc trưng trạm, tuyến, chuỗi, đồ thị, cảm biến, lịch sử và quan hệ liên sản phẩm | Các nhóm đặc trưng ứng viên |
| 4. Khai phá nâng cao | Tái lập/tham khảo nhóm R1–R6, R1stations, R2csr, R3sort2, R3neighbor và các nhóm liên quan; kiểm tra phạm vi sử dụng dữ liệu | 675 đặc trưng bổ sung sau bước làm sạch ban đầu |
| 5. Sàng lọc | Hợp nhất 2.875 ứng viên, loại toàn NaN, hằng và trùng lặp trên Fit | 2.315 đặc trưng |
| 6. Xếp hạng | Mutual Information, LightGBM Gain, Temporal Lift, Temporal AUC và Outside S32 Temporal AUC | Các tập đặc trưng xếp hạng |
| 7. Huấn luyện | So sánh 22 cấu hình cuối, lựa chọn `no_membership_top30` trên Validation | LightGBM 30 đặc trưng, 140 cây |
| 8. Kiểm thử | Tái lập 25 đặc trưng liên sản phẩm, 4 History và 1 Route; dùng mô hình đã khóa | Kết quả holdout và ma trận nhầm lẫn |

### Phân chia dữ liệu thực nghiệm

| Tập | Không lỗi | Có lỗi | Tổng |
|---|---:|---:|---:|
| Train | 5.091 | 5.091 | 10.182 |
| Validation | 712 | 712 | 1.424 |
| Test | 964 | 964 | 1.928 |

### Sàng lọc đặc trưng

Từ 2.200 ứng viên ban đầu, bổ sung 675 đặc trưng để có 2.875 ứng viên. Loại 11 đặc trưng toàn NaN, 121 đặc trưng hằng và 428 đặc trưng trùng lặp, còn 2.315 đặc trưng để xếp hạng. Mô hình cuối sử dụng 30 đặc trưng, ngưỡng 0,5 và seed 42.

## 6. Kết quả thực nghiệm chính thức

| Chỉ số | Validation 1:1 | Test 1:1 |
|---|---:|---:|
| Precision | 93,80% | 90,67% |
| Recall | 78,65% | 76,66% |
| F1-score | 85,56% | 83,08% |
| Accuracy | 86,73% | 84,39% |
| ROC-AUC | 0,900545 | 0,864015 |
| AP | 0,925001 | 0,884884 |
| MCC | 0,7443 | 0,696125 |

Ma trận nhầm lẫn Test (hàng là nhãn thực, cột là nhãn dự đoán):

| | Dự đoán không lỗi | Dự đoán lỗi |
|---|---:|---:|
| Thực tế không lỗi | 888 | 76 |
| Thực tế lỗi | 225 | 739 |

Mô hình phát hiện đúng 739/964 sản phẩm lỗi. Cả ba chỉ số Precision, Recall và F1-score đều vượt mục tiêu 70% trong giao thức cân bằng. Kết quả cuối được lưu tại `results/modeling/competition_holdout/`; mô hình đã khóa tại `results/modeling/competition_fixed/no_membership_top30.txt` (nếu các tệp này được giữ trong bản phân phối).

### Đối chứng cùng Test 1:1, ngưỡng 0,5

| LightGBM | Cột | Precision | Recall | F1 | MCC | ROC-AUC | AP | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Final hồi cứu | 30 | 90,67% | 76,66% | 83,08% | 0,696125 | 0,864015 | 0,884884 | 888 / 76 / 225 / 739 |
| Bỏ 25 biến, giữ History cũ | 5 | 55,14% | 41,18% | 47,15% | 0,07935 | 0,53616 | 0,55661 | 641 / 323 / 567 / 397 |
| Past-only | 5 | 54,99% | 41,18% | 47,09% | 0,077160 | 0,535154 | 0,556171 | 639 / 325 / 567 / 397 |

Past-only tính các trung bình F3857, F3865, F3855 trong một đơn vị Date và F3865 trong năm đơn vị Date. Chỉ lấy sản phẩm kết thúc sớm hơn, không lấy hàng đồng thời, yêu cầu ít nhất năm quan sát và cảm biến hiện tại có giá trị. Biến thứ năm là thời gian từ phép đo đầu tiên đến S33. Trong 20 lượt kiểm tra theo thứ hạng, Final tìm được 20 lỗi, Past-only tìm được 12. Trong nhóm 842 lỗi thiếu F3850, hai mô hình phát hiện lần lượt 624 và 286.

## 7. Phân công nhiệm vụ nhóm 2

> Bảng phân công đề xuất để hai thành viên xác nhận và điều chỉnh theo công việc thực tế trước khi nộp báo cáo.

| Giai đoạn | **Trần Anh Hải** | Lê Trung Hiếu |
|---|---|---|
| Hiểu bài toán | **Xác định mục tiêu, thiết kế giao thức đánh giá** | Tìm hiểu bộ dữ liệu, thống kê thuộc tính và nhãn |
| EDA | **Phân tích quan hệ liên sản phẩm và luồng sản xuất** | Phân tích missing values, cảm biến, trạm và trực quan hóa |
| Tiền xử lý | **Thiết kế chia tập theo thời gian, kiểm tra rò rỉ dữ liệu** | Kiểm tra chất lượng, chuyển đổi định dạng và hỗ trợ cân bằng dữ liệu |
| Khai phá đặc trưng | **Phát triển History, đặc trưng liên sản phẩm, tái lập R1–R6 và tích hợp các nhóm đặc trưng** | Khai phá đặc trưng Missing, Station, Route; kiểm tra và giải thích kết quả |
| Chọn đặc trưng | **Hợp nhất, sàng lọc, xếp hạng và chọn 30 đặc trưng** | Hỗ trợ đối chiếu thống kê, bảng biểu và chất lượng đặc trưng |
| Mô hình | **Huấn luyện, so sánh cấu hình và khóa LightGBM cuối cùng** | Đối chứng Isolation Forest và LOF, phân tích ngân sách kiểm tra |
| Đánh giá | **Tái lập đặc trưng Test, kiểm tra mô hình và đánh giá holdout** | Đối chiếu F3850, 225 FN và 76 FP, trực quan hóa SHAP |
| Bàn giao | **Tích hợp notebook, mã nguồn, môi trường và GitHub** | Tổng hợp nội dung báo cáo, rà soát hình ảnh và chuẩn bị thuyết trình |

Cả hai thành viên phối hợp kiểm tra kết quả, hoàn thiện báo cáo và chuẩn bị vấn đáp.

## 8. Tái lập và kiểm thử 1:1

Chạy trong môi trường dm12 từ gốc repo. Đường kiểm toán V3 cần bốn CSV Numeric và Date của train và test Kaggle. Hai tệp test Kaggle không nhãn chỉ dùng để dựng lại các hàng lân cận của Final. Không có bước chấm điểm theo tỷ lệ thật trong hai lệnh audit.

```powershell
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "2"
python src/acceptance.py --audit-raw --out results/acceptance/replay_1_1
if ($LASTEXITCODE -ne 0) { throw "Audit failed" }
python src/acceptance.py --audit-run --out results/acceptance/replay_1_1
python -m pytest tests -q -p no:cacheprovider
```

Bước đầu kiểm tra nguồn, chia tập, tái tạo 30 biến và đối soát điểm khóa. Bước hai chỉ nhận bản chiếu đã khớp mã băm, kiểm tra lại tỷ lệ 1:1 và huấn luyện đối chứng. Kết quả phát lại ở `results/acceptance/replay_1_1/`. Để chạy notebook khi thiếu Parquet cũ, dùng bản chiếu ở thư mục này. Các lệnh không sửa `competition_fixed` hay `competition_holdout`.

Bộ kiểm thử trên máy có đủ dữ liệu cũ cho **40 đạt, 1 thất bại**. `test_fixed_manifest_lineage` phát hiện V5 tham chiếu mã băm V4 khác bản đang có. Xem mục 8 báo cáo. Một số kiểm thử chức năng V4/V5 cần Parquet không được đưa lên Git.

## 9. Giới hạn diễn giải

- Có rò rỉ thời gian nếu dùng Final để cảnh báo ngay khi hoàn tất. 24 biến dùng hàng kế tiếp và một biến dùng cả chuỗi. Theo thứ tự tệp, 7 dòng Fit có hàng kế tiếp thuộc Test 1:1. Chưa phát hiện nhãn Test trực tiếp trong công thức.
- Holdout từng được khảo sát. Cần chấm trên lô mới chưa xem với dữ liệu ghi nhận đúng thời điểm để kiểm định độc lập.
- Mẫu 1:1 không thể dùng để dự báo Precision ở nhà máy. Không kết luận vượt các nghiên cứu Bosch có điều kiện chấm khác.

## 10. Tài liệu và nguồn dữ liệu

- [Bosch Production Line Performance — Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Báo cáo nghiệm thu V3](BAO_CAO_NGHIEM_THU_DM12_V3.md)

**Trần Anh Hải & Lê Trung Hiếu**
