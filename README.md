[![TAH · Bosch Defect Detection · Industrial ML](https://raw.githubusercontent.com/trananhhai2006/trananhhai2006/main/assets/banners/DM26-12-Bosch-Defect-Detection-v3.svg)](https://github.com/trananhhai2006)

# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

**Nếu chỉ kiểm tra được 1% sản phẩm, nên kiểm tra những sản phẩm nào trước?** Đồ án Khai phá dữ liệu so sánh hai cách xếp hạng rủi ro. Một cách học từ hàng đạt để phát hiện bất thường. Cách còn lại dùng thêm nhãn lỗi để học phân lớp.

[Báo cáo PDF](reports/final/ban_nop/Bao_cao.pdf) · [Bản Word](reports/final/ban_nop/Bao_cao.docx) · [Slide](reports/final/ban_nop/Thuyet_trinh.pptx) · [Notebook](notebooks/) · [Tiến độ và nghiệm thu M1–M7](PROGRESS.md) · [60 câu vấn đáp](reports/final/VAN_DAP.md)

## Kết quả nổi bật

Trên tập kiểm tra nội bộ có 236.749 sản phẩm và 1.376 lỗi, mỗi phương án được gọi kiểm **2.367 sản phẩm**. Kết quả dưới đây thuộc thí nghiệm cuối kỳ.

| Phương án | Lỗi tìm thấy | Tỷ lệ đúng trong hàng chờ | Tỷ lệ lỗi thu hồi |
| --- | ---: | ---: | ---: |
| Xếp ngẫu nhiên | 15 | 0,63% | 1,09% |
| Isolation Forest · Rừng cô lập | 20 | 0,84% | 1,45% |
| LOF · Hệ số ngoại lệ cục bộ | 12 | 0,51% | 0,87% |
| Random Forest · Rừng ngẫu nhiên, 412 nhãn lỗi | 238 | 10,05% | 17,30% |
| **Random Forest, đủ 4.127 nhãn lỗi** | **320** | **13,52%** | **23,26%** |

Ngay tại mức nhãn thấp nhất đã thử, phân lớp tìm được nhiều lỗi hơn cả hai bộ phát hiện bất thường. Khi dùng đủ nhãn, vẫn còn **1.056 lỗi ngoài hàng chờ**. Kết quả hỗ trợ ưu tiên kiểm tra, chưa đủ để quyết định xuất xưởng tự động.

[Bảng kết quả ở ba ngân sách](results/study/final/budgets.csv) · [Hiệu quả khi tăng số nhãn](notebooks/09_label_budget.ipynb) · [20 hồ sơ sản phẩm](notebooks/10_cases.ipynb) · [Luật kết hợp giữa các trạm](notebooks/11_rules.ipynb)

## Dữ liệu và quy trình

Dự án dùng `train_numeric.csv` từ [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Trong 1.183.747 sản phẩm có 6.879 lỗi (0,581%). Mỗi dòng gồm mã `Id`, nhãn `Response` và 968 phép đo ẩn danh từ 50 trạm trên 4 dây chuyền.

1. [Khảo sát dữ liệu](notebooks/01_load_data.ipynb) theo khối. Chia phân tầng 60/20/20 trước khi lấy mẫu hàng đạt trong tập huấn luyện.
2. [Tạo đặc trưng tuyến](notebooks/03_feature_engineering.ipynb) trước khi điền thiếu. [Bộ tiền xử lý](notebooks/02_preprocessing.ipynb) cuối kỳ học trên hàng đạt, tạo 536 đặc trưng.
3. Chọn cấu hình trên tập xác thực, khóa mô hình rồi [so sánh ở ngân sách 0,5%, 1% và 2%](notebooks/07_evaluation.ipynb). Phân tích lỗi lọt, chi phí nhãn và các tổ hợp trạm đáng điều tra.

## Cài đặt và chạy

Từ thư mục gốc, tạo môi trường Python 3.11 nếu chưa có. [Cấu hình Conda](environment.yml) đã bao gồm [các thư viện cần thiết](requirements.txt).

```powershell
conda env create -f environment.yml
conda activate dm12
python -m pytest -q
python run_all.py --smoke
```

Chế độ `--smoke` kiểm tra quy trình với 10.500 dòng nhân tạo. Để chạy trên Bosch, chấp nhận [quy tắc Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/rules) và đặt CSV vào `data/raw/` hoặc cấu hình Kaggle để tải bằng lệnh dưới. Dùng tên lần chạy mới để tách kết quả khỏi bản đã khóa.

```powershell
python -m src.download
python run_all.py --run tai_lap
```

Lần chạy mới dừng trước Test. Chỉ sau khi chốt cấu hình, chạy `python run_all.py --run tai_lap --final` một lần để đánh giá cuối. Xem [điều kiện tái lập và phạm vi đã kiểm chứng](PROGRESS.md#kiem-thu) trước khi chạy. Dữ liệu gốc, mô hình lớn và thông tin xác thực nằm ngoài Git.

**Tác giả** · [Tran Anh Hai](https://github.com/trananhhai2006) · Đồ án DM26-12, môn Khai phá dữ liệu.
