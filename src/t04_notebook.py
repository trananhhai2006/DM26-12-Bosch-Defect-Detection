"""Append a results-only chapter in a new notebook, leave the V3 source intact."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path("notebooks")
b=nb.read(p/"DM12_V3_FINAL.ipynb",as_version=4)
b.cells[0].source="# Phát hiện sản phẩm lỗi trên dây chuyền Bosch\n\n**DM26-12 · Nhiệm vụ 04 · Trần Anh Hải và Lê Trung Hiếu**\n\nChương 1–13 giữ minh chứng và hạn chế tại thời điểm V3. Xem chương 14 để đọc kết quả mới, gồm cả hiệu chỉnh cho câu hỏi sàng lọc và mức đạt của mô hình. Các phép tính dưới đây dùng kết quả đã khóa."
def code(s):b.cells.append(nb.v4.new_code_cell(s))
def md(s):b.cells.append(nb.v4.new_markdown_cell(s))
md("""## Chương 14. Kiểm toán bổ sung và phương án 99 biến
Các CSV báo cáo đã lưu cho phép tra lại số liệu mà không chạy lại mô hình. Các máy chưa có dữ liệu gốc vẫn có thể chạy notebook này. Áp dụng cùng Id và tỷ lệ lớp cho hai nhánh trong mỗi phép so sánh. Kết quả chỉ có giá trị kiểm định nội bộ.""")
code("""task=ROOT/'results/task04'
def read04(stem):
    return pd.read_csv(task/(stem+'.csv'))
def figure04(stem):
    display(Image(filename=str(task/(stem+'.png')),width=700))
print('Số tệp tái lập khớp byte',read04('reproducibility').bytes_identical.sum())
display(read04('precision_matrices'))
audit=read04('precision_audit')
display(audit.groupby(['decision','match','coverage_ok']).size())
print('So sánh trước khi mã hóa biến phân loại',audit.variance_ok.sum())
print('Kết quả sau khi mã hóa theo Fit')
display(read04('ranking_checks').set_index('feature').sum())
display(read04('replay22'))""")
md("""Hai biến R3 dùng độ chính xác cao hơn float32. Việc ép kiểu quá sớm làm biến đổi kết quả loại cột trùng. Sau khi giữ kiểu số, xếp hạng dùng mã danh mục học trên 10.182 dòng Fit. Ma trận được tái dựng phục vụ đối chiếu hồi cứu. Xem §25 về các artifact V4/V5 còn thiếu.""")
code("""for file in ['data_understanding/20261226_211436/dataset_summary','data_understanding/station_analysis/02_station_missing_summary','data_understanding/station_analysis/03_station_summary','data_preparation/balanced_1_1/balance_summary','course/routes','course/rules','course/metrics','course/budget']:
    display(pd.read_csv(ROOT/('results/'+file+'.csv')).head(55))
for k in ['prevalence','missing','coverage','station','routes','labels','methods']:
    figure04(k)""")
md("""### 14.1. Lựa chọn chỉ dựa trên Fit và Validation
Ba cửa sổ với thời gian kết thúc của phần học nhỏ hơn thời gian bắt đầu của phần đánh giá. Sáu cấu hình, mỗi cấu hình thăm dò bằng seed 42. Dùng trung bình 0,5 ROC-AUC + 0,4 min(P,R) quy đổi 1:1 + 0,1 AP. Năm seed cho cấu hình đã chọn. Quy tắc equal cân bằng P và R theo tỷ lệ lớp giả định, val_mcc tối ưu MCC trên Validation tự nhiên.""")
code("""display(read04('rolling'))
display(read04('selection'))
lock04=json.loads((task/'lock.json').read_text())
print(lock04['selected'],lock04['utc'],len(lock04['models']['upgrade_42']['columns']))
display(pd.DataFrame({key:m['cuts'] for key,m in lock04['models'].items()}))
display(read04('train_cost'),read04('projection_cost'),read04('test_cost'))""")
code("""with pd.option_context('display.max_rows',220):
    display(read04('metrics'),read04('metrics_summary'),read04('budget'),read04('budget_summary'))
display(read04('matched'),read04('matched_ci'))
display(read04('intervals').query("protocol=='natural' and model=='upgrade_mean' and rule=='val_mcc' and contrast=='minus_full_val_mcc'"))
figure04('mcc')
figure04('cohort')""")
md("""### 14.2. Kết luận
Cùng quy tắc equal trên Test 1:1, F1 của 17 biến là 50,10% và 99 biến là 42,51%. Nhánh mở rộng không đạt 70%. Ở ngân sách 1%, trung bình 112 lỗi được bắt, khoảng chênh lệch Recall với 17 biến chứa 0. Ngưỡng MCC của nhánh mới bỏ sót 842 lỗi ở nhóm thiếu F3850. Không thay thế baseline bằng kết quả này. Cần lô mới và thời gian nhận dữ liệu thực tế.

Xem [báo cáo §25](../BAO_CAO_NGHIEM_THU_DM12_V3.md#task04), [đối chiếu học phần](../results/task04/course_check.md) và [nguồn bổ sung](../results/task04/research.md). AI hỗ trợ mã, phân tích và trình bày. Trách nhiệm cá nhân và chữ ký cần nhóm xác nhận.""")
NotebookClient(b,kernel_name="python3",timeout=150).execute(cwd=str(p.resolve()))
print("PASS",len(b.cells),sum(c.cell_type=="code" for c in b.cells))
nb.write(b,p/"DM12_V3_NV04.ipynb")
