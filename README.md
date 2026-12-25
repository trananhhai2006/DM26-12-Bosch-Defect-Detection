
[![DM26-12 · Bosch Defect Detection · Industrial Machine Learning](https://raw.githubusercontent.com/trananhhai2006/trananhhai2006/main/assets/banners/DM26-12-Bosch-Defect-Detection-v3.svg)](https://github.com/trananhhai2006)

# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền sản xuất Bosch

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Industrial_AI-6366F1)
![XGBoost](https://img.shields.io/badge/XGBoost-CUDA-76B900)
![Notebooks](https://img.shields.io/badge/Notebooks-15%2F15-success)

> Nếu chỉ có khả năng kiểm tra 1% sản phẩm trên dây chuyền, doanh nghiệp nên ưu tiên kiểm tra những sản phẩm nào để phát hiện được nhiều lỗi nhất?

Đồ án môn **Khai phá dữ liệu (Data Mining)** nghiên cứu các phương pháp phát hiện bất thường, phân lớp, xếp hạng rủi ro và khai phá luật kết hợp trên dữ liệu sản xuất công nghiệp của Bosch.

## 1. Thông tin nhóm

| Nội dung | Thông tin |
|---|---|
| Mã đề tài | DM26-12 |
| Môn học | Khai phá dữ liệu |
| Trường | Đại học Thủy Lợi – Phân hiệu TP.HCM |
| Ngành | Trí tuệ nhân tạo |
| Thành viên 1 | [Trần Anh Hải](https://github.com/trananhhai2006) |
| Thành viên 2 | Lê Trung Hiếu |

## 2. Mục tiêu nghiên cứu

- Phân tích dữ liệu sản xuất có số chiều lớn, tỷ lệ thiếu cao và mất cân bằng nghiêm trọng.
- Xây dựng quy trình tiền xử lý và kiểm soát rò rỉ dữ liệu.
- So sánh phương pháp phát hiện bất thường với phương pháp phân lớp có giám sát.
- Đánh giá ảnh hưởng của các bộ đặc trưng đến khả năng phát hiện lỗi.
- Tối ưu mô hình và ngân sách kiểm tra sản phẩm.
- Phân tích hiệu quả sử dụng nhãn lỗi.
- Giải thích dự đoán và khai phá các tổ hợp trạm sản xuất có liên hệ với lỗi.

## 3. Bộ dữ liệu

Nguồn: [Bosch Production Line Performance – Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/data).

| Thông số | Giá trị |
|---|---:|
| Tổng số sản phẩm | 1.183.747 |
| Sản phẩm đạt | 1.176.868 |
| Sản phẩm lỗi | 6.879 |
| Tỷ lệ sản phẩm lỗi | 0,581% |
| Đặc trưng cảm biến | 968 |
| Tổng số cột | 970 |
| Dây chuyền sản xuất | 4 |
| Trạm sản xuất | 50 |
| Tỷ lệ dữ liệu thiếu trung bình | Khoảng 81,1% |
| Dung lượng dữ liệu gốc | Khoảng 2,14 GB |

Nhãn mục tiêu `Response`:

- `0`: Sản phẩm đạt.
- `1`: Sản phẩm lỗi.

Do dữ liệu mất cân bằng nghiêm trọng, mô hình luôn dự đoán sản phẩm đạt có thể đạt Accuracy (độ chính xác tổng thể) khoảng 99,42% nhưng không phát hiện được bất kỳ sản phẩm lỗi nào.

Vì vậy, nghiên cứu tập trung vào khả năng xếp hạng và phát hiện lỗi trong ngân sách kiểm tra giới hạn.

## 4. Quy trình nghiên cứu

```mermaid
flowchart TD
    A[Bosch Production Line Dataset] --> B[Khám phá dữ liệu - EDA]
    B --> C[Chia tập phân tầng theo nhóm]
    C --> D[Tiền xử lý và tạo đặc trưng]
    D --> E[Sáu bộ đặc trưng F1-F6]
    E --> F[Phát hiện bất thường]
    E --> G[Phân lớp có giám sát]
    F --> H[Sàng lọc và đánh giá]
    G --> H
    H --> I[Tối ưu siêu tham số]
    I --> J[Thí nghiệm ngân sách nhãn]
    J --> K[Khóa mô hình]
    K --> L[Đánh giá trên tập Test]
    L --> M[Phân tích lỗi và giải thích mô hình]
    D --> N[Khai phá luật kết hợp]
    M --> O[Kết luận nghiệp vụ]
    N --> O
```

### Phân chia dữ liệu

Sử dụng Stratified Group K-Fold (chia tập phân tầng theo nhóm) nhằm hạn chế rò rỉ dữ liệu giữa các sản phẩm có dấu vân tay cảm biến giống nhau.

| Tập dữ liệu | Sản phẩm đạt | Sản phẩm lỗi | Tổng cộng |
|---|---:|---:|---:|
| Train – Huấn luyện sau lấy mẫu | 70.612 | 4.127 | 74.739 |
| Validation – Xác thực | 235.373 | 1.376 | 236.749 |
| Test – Kiểm thử | 235.374 | 1.376 | 236.750 |

Chỉ giảm mẫu sản phẩm đạt trong tập Train. Validation và Test giữ nguyên tỷ lệ lỗi tự nhiên.

Tập Test không được sử dụng để lựa chọn đặc trưng, tối ưu siêu tham số hoặc lựa chọn mô hình.

## 5. Thiết kế đặc trưng

Nghiên cứu xây dựng sáu bộ đặc trưng để đánh giá ảnh hưởng của phương pháp xử lý dữ liệu thiếu và thông tin tuyến sản xuất.

| Bộ đặc trưng | Thành phần | Số chiều |
|---|---|---:|
| F1 | Cảm biến điền trung vị và đặc trưng tuyến | 536 |
| F2 | F1 và đặc trưng mở rộng | 603 |
| F3 | Cảm biến gốc, giữ nguyên giá trị thiếu | 968 |
| F4 | Cảm biến gốc và đặc trưng tuyến | 1.028 |
| F5 | Cảm biến gốc, tuyến và đặc trưng mở rộng | 1.095 |
| F6 | Đặc trưng tuyến và đặc trưng mở rộng | 127 |

Các phương pháp xử lý bao gồm:

- Median Imputation – Điền giá trị thiếu bằng trung vị.
- Missingness Features – Đặc trưng biểu diễn tình trạng thiếu dữ liệu.
- Route Features – Đặc trưng tuyến sản xuất.
- IQR (Interquartile Range) – Khoảng tứ phân vị.
- Native Missing Value Handling – Xử lý trực tiếp giá trị thiếu trong mô hình cây tăng cường.

Kết quả thực nghiệm cho thấy bộ F3 phù hợp nhất với XGBoost và LightGBM, trong khi Random Forest đạt kết quả tốt với F1.

## 6. Các phương pháp nghiên cứu

| Phương pháp | Nhóm phương pháp | Vai trò |
|---|---|---|
| Random Baseline | Mốc ngẫu nhiên | Cơ sở so sánh |
| Isolation Forest | Phát hiện bất thường | Phát hiện sản phẩm dễ bị cô lập |
| LOF – Local Outlier Factor | Phát hiện bất thường | Đánh giá mật độ cục bộ |
| Random Forest | Phân lớp có giám sát | Kết hợp nhiều cây quyết định |
| LightGBM | Gradient Boosting | Tăng cường cây quyết định hiệu quả |
| XGBoost | Gradient Boosting | Tối ưu dự đoán và xếp hạng rủi ro |
| Apriori | Luật kết hợp | Khai phá tập mục phổ biến |
| FP-Growth | Luật kết hợp | Khai phá bằng cây mẫu phổ biến |
| SHAP | Giải thích mô hình | Phân tích đóng góp của đặc trưng |

## 7. Kết quả thực nghiệm

### Kết quả đánh giá trên tập Test

Tập kiểm thử gồm **236.750 sản phẩm**, trong đó có **1.376 sản phẩm lỗi**.

Với ngân sách kiểm tra 1%, mỗi phương pháp được phép lựa chọn 2.367 sản phẩm có mức độ rủi ro cao nhất.

| Mô hình | Nhãn lỗi huấn luyện | Lỗi phát hiện | Precision | Recall | AP |
|---|---:|---:|---:|---:|---:|
| Random Baseline | 0 | 13 | 0,55% | 0,94% | 0,0059 |
| Isolation Forest | 0 | 9 | 0,38% | 0,65% | 0,0062 |
| LOF | 0 | 51 | 2,15% | 3,71% | 0,0106 |
| Random Forest | 4.127 | 277 | 11,70% | 20,13% | 0,0654 |
| **LightGBM** | 4.127 | **296** | **12,51%** | **21,51%** | 0,0966 |
| **XGBoost** | 4.127 | 292 | 12,34% | 21,22% | **0,1006** |
| LightGBM – 10% nhãn lỗi | 412 | 268 | 11,32% | 19,48% | 0,0716 |
| XGBoost – 50% nhãn lỗi | 2.063 | 259 | 10,94% | 18,82% | 0,0868 |

Trong đó:

- Precision: Tỷ lệ sản phẩm lỗi thực sự trong nhóm được chọn kiểm tra.
- Recall: Tỷ lệ sản phẩm lỗi được phát hiện trên tổng số lỗi thực tế.
- AP (Average Precision): Độ chính xác dương trung bình trên các mức thu hồi.

### Mô hình được lựa chọn

**XGBoost – F3** được lựa chọn trên tập Validation và khóa trước khi đánh giá Test.

| Chỉ số | Kết quả Test |
|---|---:|
| Sản phẩm được kiểm tra | 2.367 |
| Sản phẩm lỗi phát hiện | 292 |
| Sản phẩm lỗi chưa phát hiện | 1.084 |
| Precision | 12,34% |
| Recall | 21,22% |
| Average Precision | 0,100575 |
| PR-AUC | 0,100290 |
| ROC-AUC | 0,701680 |
| Lift | 21,23 lần |

LightGBM phát hiện nhiều hơn XGBoost 4 sản phẩm lỗi tại ngân sách 1% trên Test. Tuy nhiên, XGBoost có Average Precision cao nhất và vẫn là mô hình được lựa chọn chính thức từ Validation.

## 8. Hiệu quả sử dụng nhãn lỗi

Thí nghiệm đánh giá bốn mức ngân sách nhãn lỗi: 10%, 25%, 50% và 100%.

Kết quả trên tập Validation tại ngân sách kiểm tra 1%:

| Ngân sách nhãn | Số nhãn lỗi | Random Forest | LightGBM | XGBoost |
|---|---:|---:|---:|---:|
| 10% | 412 | 146 | 269 | 235 |
| 25% | 1.031 | 258 | 274 | 266 |
| 50% | 2.063 | 267 | 285 | 286 |
| 100% | 4.127 | 275 | 298 | 298 |

LightGBM chỉ sử dụng 412 nhãn lỗi nhưng vẫn duy trì được khoảng 90,27% số lỗi phát hiện so với khi sử dụng đầy đủ nhãn lỗi trên Validation.

Kết quả cho thấy tiềm năng giảm chi phí thu thập nhãn lỗi trong môi trường sản xuất.

## 9. Khai phá luật kết hợp

Sử dụng Apriori và FP-Growth để tìm các tổ hợp trạm sản xuất có liên hệ với nguy cơ xuất hiện lỗi.

| Tổ hợp trạm | Confidence | Lift |
|---|---:|---:|
| S26 + S32 + S35 | 7,31% | 12,58 |
| S26 + S32 | 7,24% | 12,47 |
| S24 + S26 + S32 | 7,14% | 12,29 |
| S24 + S32 | 6,71% | 11,54 |
| S32 | 4,39% | 7,56 |

- Support: Độ hỗ trợ.
- Confidence: Độ tin cậy.
- Lift: Mức độ liên hệ so với tỷ lệ lỗi nền.

Trạm S32 xuất hiện trong nhiều luật có Lift cao, là một khu vực đáng ưu tiên điều tra.

Các luật phản ánh mối liên hệ thống kê, không khẳng định quan hệ nhân quả.

## 10. Hệ thống Notebook

Dự án gồm 15 notebook phục vụ phân tích, thực nghiệm và trình bày kết quả.

| Notebook | Nội dung |
|---|---|
| [01_load_data](notebooks/01_load_data.ipynb) | Đọc và khảo sát dữ liệu |
| [01_week1_bosch](notebooks/01_week1_bosch.ipynb) | Phân tích khám phá dữ liệu |
| [02_preprocessing](notebooks/02_preprocessing.ipynb) | Tiền xử lý dữ liệu |
| [03_feature_engineering](notebooks/03_feature_engineering.ipynb) | Xây dựng đặc trưng |
| [04_baseline](notebooks/04_baseline.ipynb) | Mô hình cơ sở |
| [05_isolation_forest](notebooks/05_isolation_forest.ipynb) | Rừng cô lập |
| [06_lof](notebooks/06_lof.ipynb) | Hệ số ngoại lệ cục bộ |
| [07_evaluation](notebooks/07_evaluation.ipynb) | Đánh giá mô hình |
| [08_random_forest](notebooks/08_random_forest.ipynb) | Rừng ngẫu nhiên |
| [09_label_budget](notebooks/09_label_budget.ipynb) | Ngân sách nhãn lỗi |
| [10_cases](notebooks/10_cases.ipynb) | Phân tích trường hợp dự đoán |
| [11_rules](notebooks/11_rules.ipynb) | Khai phá luật kết hợp |
| [12_lightgbm](notebooks/12_lightgbm.ipynb) | Mô hình cây tăng cường |
| [13_feature_ablation](notebooks/13_feature_ablation.ipynb) | So sánh các bộ đặc trưng |
| [14_data_integrity](notebooks/14_data_integrity.ipynb) | Kiểm tra tính toàn vẹn dữ liệu |

## 11. Cài đặt môi trường

Yêu cầu Python 3.11 và Conda.

```bash
git clone https://github.com/trananhhai2006/DM26-12-Bosch-Defect-Detection.git
cd DM26-12-Bosch-Defect-Detection

conda env create -f environment.yml
conda activate dm12
```

Tải dữ liệu Bosch sau khi chấp nhận điều khoản của cuộc thi Kaggle:

```bash
python -m src.download
```

Hoặc tải thủ công `train_numeric.csv` và đặt trong thư mục `data/raw/`.

Mở hệ thống notebook:

```bash
jupyter notebook
```

Kiểm tra mã nguồn:

```bash
python -m pytest -q
```

Xác minh kết quả thực nghiệm đã lưu:

```bash
python run_all.py --final --skip-tests
```

Kiểm tra chuyên sâu:

```bash
python run_all.py --final --deep
```

Các lệnh xác minh yêu cầu dữ liệu và kết quả thực nghiệm tương ứng đã được chuẩn bị. Chúng không tự động huấn luyện lại toàn bộ mô hình.

## 12. Kết quả nghiệm thu

| Hạng mục | Kết quả |
|---|---:|
| Bộ đặc trưng nghiên cứu | 6 |
| Kiểm tra ma trận đặc trưng | 12/12 PASS |
| Thí nghiệm sàng lọc | 21/21 PASS |
| Thí nghiệm tối ưu | 64/64 PASS |
| Thí nghiệm ngân sách nhãn | 12 |
| Mô hình được khóa | 7 |
| Notebook thực thi thành công | 15/15 |
| Bản ghi đánh giá cuối | 24 |
| Giá trị chỉ số được xác minh | 288 |

## 13. Tài liệu và kết quả

- [Hệ thống Notebook](notebooks/)
- [Mã nguồn nghiên cứu](src/)
- [Thư mục báo cáo](reports/)
- [Kết quả thực nghiệm](results/study_v2/)
- [Kết quả đánh giá cuối](results/study_v2/final/budgets.csv)
- [Cấu hình môi trường](environment.yml)
- [Danh sách thư viện](requirements.txt)

Dữ liệu gốc, mô hình dung lượng lớn và các tệp trung gian có thể không được lưu trên GitHub do giới hạn dung lượng.

## 14. Kết luận

Các phương pháp phân lớp có giám sát đạt hiệu quả phát hiện lỗi cao hơn các phương pháp phát hiện bất thường trong phạm vi thực nghiệm.

XGBoost và LightGBM cho thấy khả năng khai thác dữ liệu cảm biến có tỷ lệ thiếu cao, đồng thời hỗ trợ xếp hạng sản phẩm theo mức độ rủi ro.

Nghiên cứu hướng đến hỗ trợ doanh nghiệp ưu tiên kiểm tra chất lượng, giảm chi phí kiểm tra và khai thác hiệu quả nguồn nhãn lỗi giới hạn.

Hệ thống chưa thay thế quy trình kiểm định chất lượng thực tế và cần được xác thực thêm trên dữ liệu sản xuất độc lập.

---

<div align="center">

**DM26-12 · BOSCH DEFECT DETECTION**

Industrial Machine Learning · Data Mining · Quality Control

**Trần Anh Hải · Lê Trung Hiếu**

Đại học Thủy Lợi – Phân hiệu TP.HCM

</div>
