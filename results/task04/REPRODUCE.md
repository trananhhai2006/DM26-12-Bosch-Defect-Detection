# Tái lập Nhiệm vụ 04

Giải nén vào thư mục mới, giữ nguyên tên và đường dẫn. Dùng Windows, Python 3.11.9 64 bit. Xem [RUNBOOK V3](../../RUNBOOK.md) để kiểm SHA256SUMS.txt ở gốc ZIP trước khi chạy bất kỳ mã nào. Không chạy Python với -O. Không mở tệp joblib từ nguồn chưa xác thực. Phiên bản chính ở requirements.txt trong thư mục này.

## Đọc và kiểm tra không cần CSV Bosch

Chạy từ gốc giải nén bằng PowerShell. Notebook đã có kết quả, các lệnh dưới không fit mô hình.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r results/task04/requirements.txt
$env:OMP_NUM_THREADS="3"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
& $py -X utf8 -m pytest tests/test_task04.py tests/test_stage4.py tests/test_delivery.py -v -p no:cacheprovider
```

Mở notebooks/DM12_V3_NV04.ipynb trong môi trường này. Bản 04 có 95 ô mã, giữ bản V3 riêng. Muốn sinh lại notebook trên bản sao, dùng python src/t04_notebook.py. Hai Parquet dẫn xuất trong data/task04/audit là minh chứng kiểm toán. Chúng chứa 11.606 hàng theo Id và 2.875 hoặc 2.315 cột sau biến đổi, không kèm Response. Không dùng làm đầu vào dự báo trực tuyến.

## Chạy lại từ dữ liệu gốc

1. Vào [Bosch trên Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/data), đăng nhập bằng tài khoản được phép, xem và chấp thuận điều khoản nếu cần. Tải train_numeric, train_date, train_categorical cùng ba tệp test tương ứng. Giữ nguyên byte sau giải nén. Chưa có bằng chứng về ngày tải đầu tiên hoặc quyền tái phân phối. Ghi ngày tải và căn cứ sử dụng cho bản tải của mình.
2. Đặt sáu CSV trong data/raw hoặc chỉ định một thư mục ngoài. Hỗ trợ cấu trúc tên.csv/tên.csv. Kiểm băm tại results/stage3/sources.csv. Chuẩn bị dung lượng cho khoảng 15,4 GB dữ liệu và vài GB trung gian. Nên có 16 GB RAM. Máy đã dùng CPU 3 luồng. Lượt dựng V3 đo từ lúc chạy đến hoàn thành mô hình học phần khoảng 22 phút khi máy đang chạy thêm tác vụ khác. Có thể dự trù 45–90 phút cho toàn bộ chuỗi, tùy tốc độ đĩa và CPU.
3. Chọn một trong hai lệnh bên dưới. Lệnh thứ hai gọi luôn lệnh thứ nhất bên trong và chạy thêm các bước 04. Đích phải mới. Không xóa kết quả cũ để chạy lại.

```powershell
& $py -X utf8 src/rebuild_final.py data/raw ../DM12_v3_check
# Hoặc
& $py -X utf8 src/t04_pipeline.py data/raw ../DM12_nv04_check
```

Lượt thực hiện đã chạy rebuild_final.py từ gói V3 nghiệm thu rồi chạy từng script 04 với cache nguồn. Đã đối chiếu 37/37 tệp giống byte. Trình điều phối t04_pipeline.py mới tập hợp các script đó, đã kiểm tra giao diện, chưa chạy lặp toàn bộ lần nữa. Một số kết quả phụ thuộc phiên bản số học và bộ ghi Parquet. Không chép băm mới đè khóa nếu thấy khác.

## Thứ tự và nguồn minh chứng

- t04_data đọc Numeric theo khối. t04_fit lọc, chạy ba cửa sổ, lưu mô hình và khóa. t04_control chỉ tính ngưỡng đối chứng trên Validation của baseline 17. Phải chạy cả hai trước t04_evaluate. t04_results tạo đối chiếu cùng quy tắc và đồ thị.
- t04_audit trích mẫu cố định. t04_history khôi phục lịch sử. t04_retro chiếu dữ liệu hồi cứu. t04_reference chuyển các hàm R1–R6 sang nguồn đã phục hồi. t04_assemble ghép và thử float32. t04_precision giữ kiểu số gốc của các nhóm R. t04_rank chỉ chuyển nguồn đầu vào cho hàm xếp hạng gốc trong tiến trình riêng. t04_replay đọc 22 mô hình. Không huấn luyện lại Final.
- Nếu cần kiểm tra bổ sung sau khi có dữ liệu, chạy src/t04_verify.py với đường dẫn đích V3 từ thư mục giải nén. Lệnh ghi lại bảng so sánh và log nên dùng bản sao. Thử nghiệm fixture áp dụng cho repo đầy đủ có kho lưu V4/V5, chạy t04_fixture.py với đường dẫn thư mục raw rồi t04_legacy.py sau khi dựng đủ cache kiểm toán. Chúng chỉ ghi vào thư mục riêng. Kết quả đã lưu tại verified_artifacts.csv, isolation.log, archive.log. Không có đủ tệp để chạy nguyên chuỗi kiểm thử lịch sử từ ZIP.
- Chạy toàn bộ ở repo bằng python -m pytest tests -v -ra --tb=short -p no:cacheprovider. Lần chạy đầy đủ có 59 đạt, 1 bỏ qua và 8 lỗi thiết lập. Ca bỏ qua được chạy lại trên quần thể tái dựng và đạt. Xem pytest_full.log để biết lỗi gốc. Không dùng kết quả 14 kiểm thử gói để thay thế kết luận về bộ đầy đủ.
- Tài liệu được tạo bằng t04_word.py và t04_pdf.py với Times New Roman của Windows. Tệp PDF dàn riêng từ DOCX, 19 trang. Mã slide t04_deck.mjs cần môi trường Node của Codex có @oai/artifact-tool và bộ kiểm tra Presentation. Đặt SKILL_DIR, RUNTIME_NODE_MODULES và RUNTIME_PYTHON, dùng bản sao script tại data/build04 có liên kết node_modules tới gói runtime. Không cần công cụ soạn tài liệu để đọc tệp đã tạo.
- Nhật ký, SHA trong lock, thời điểm và tài nguyên thuộc lần đo thực tế. Năm seed là năm lần lấy mẫu âm trong Fit. Bộ IF, LOF và GB của học phần giữ seed 42. Không suy độ ổn định nhiều seed cho các phương án chỉ có một lần fit.

