# Tái lập DM12 V3 từ ZIP

## 1. Kiểm tra ngoại tuyến

Giải nén vào thư mục mới. Dùng PowerShell ở thư mục chứa MANIFEST.md. Xác minh trước khi sửa hay chạy lại. SHA256SUMS.txt không tự băm. Mã kiểm tra bên dưới yêu cầu các tệp còn nguyên byte.

```powershell
$entries = Get-Content -Encoding UTF8 SHA256SUMS.txt
foreach ($entry in $entries) {
    $hash, $name = $entry -split '  ', 2
    if ((Get-FileHash -LiteralPath $name -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hash) { throw $name }
}
$entries.Count
```

Python 3.11.9 x64, Windows CPU. Cài trong môi trường riêng với phiên bản của lần chạy. Không dùng -O.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy==2.4.6 pandas==2.3.3 pyarrow==26.0.1 scikit-learn==1.9.1 lightgbm==4.7.0 psutil==7.2.2 matplotlib==3.11.2 threadpoolctl==3.8.0 pytest==9.2.0 nbclient==0.11.0 nbformat==5.11.1 ipykernel==7.4.0
$env:OMP_NUM_THREADS="3"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
& $py -X utf8 -m pytest tests/test_stage4.py tests/test_delivery.py -v -p no:cacheprovider
```

Dự kiến 6 + 2 kiểm thử mới. Không cần dữ liệu gốc. Mở notebooks/DM12_V3_FINAL.ipynb bằng kernel của môi trường trên. Có thể đọc ngay output lưu sẵn. Để chạy 91 ô mã trong bộ nhớ, từ gốc thư mục dùng

```powershell
& $py -X utf8 -c "import nbformat,nbclient; n=nbformat.read('notebooks/DM12_V3_FINAL.ipynb',4); nbclient.NotebookClient(n,kernel_name='python3',timeout=120).execute()"
```

Chỉ chạy script dưới đây trên bản sao nếu muốn tạo lại hai hình và bảng giải thích từ điểm đã lưu. Phiên bản kết xuất ảnh có thể làm thay đổi checksum.

```powershell
& $py -X utf8 src/stage6_summary.py
```

## 2. Tái lập đầy đủ trên dữ liệu được cấp quyền

Cần sáu CSV nguyên byte train/test × numeric/date/categorical từ [Bosch](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Đặt tại data/raw hoặc truyền thư mục ngoài. Hỗ trợ cả tên.csv/tên.csv. Chạy từ bản **giải nén**, chọn đích mới chưa tồn tại. Không chạy trong cây kết quả cũ.

```powershell
& $py -X utf8 src/rebuild_final.py data/raw ../DM12_reproduction
```

Trình điều phối kiểm tra SHA sáu nguồn, sao chép mã và minh chứng cần thiết đã kiểm băm. Nó tạo riêng bảng tra Id và Response từ train_numeric thay cho hai cột tương ứng của missing_per_product.csv lịch sử. Bước này không cung cấp đối chứng nhãn độc lập như khi có snapshot gốc. File 05_source_manifest.csv trong ZIP đã bỏ đường dẫn máy cũ. Bảng phân tập 01_split_manifest.csv chỉ gồm Id, split và nguồn. Không có số đo thô trong ZIP.

Trình tự sau tương ứng tên script trong src và log riêng dưới thư mục đích.

1. stage3_source, past_only, stage3_replay tạo lại cache từ đầu khi không có cache. Dùng đúng past_lock.json và Final 30 có sẵn. Chỉ replay lịch sử.
2. stage4 khóa 25 mô hình trên Fit/Validation. stage4_evaluate kiểm khóa, chấm Test một lần rồi xuất điểm và bảng. stage4_ci tính khoảng từ điểm lưu. Không đổi ngưỡng sau khi chấm.
3. course_data, course_benchmark tạo và khóa đối chứng học phần riêng. stage6_summary tạo hình. So sánh các CSV metrics, budget và intervals với gói. Thời gian, RAM, băm tệp theo phiên bản và dấu thời gian có thể khác.
4. Nếu lệnh dừng, đọc log cuối, xác minh dữ liệu, phiên bản Parquet và khóa. Không sửa khóa để vượt kiểm tra. Dùng đích mới khi chạy lượt khác.

Các script thành phần đã chạy trên dữ liệu thực trong dự án, có tái sử dụng cache. Trình điều phối mới được kiểm tra giao diện, chưa chạy lại toàn chuỗi từ đầu. ZIP chỉ bao gồm phụ thuộc phục vụ nhánh hiện hành và minh chứng lịch sử chọn lọc. Không đủ cache V4/V5, ma trận lịch sử hay lô sản xuất mới để xác minh các mục BLOCKED. Không chạy toàn bộ pytest như điều kiện nghiệm thu gói.

