"""Typeset the course manuscript from reviewed text and frozen charts."""
from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT

R=Path("results/task04")
doc=Document()
doc.core_properties.author="DM26-12"
doc.core_properties.title="Phát hiện sản phẩm lỗi trên dây chuyền Bosch"
s=doc.sections[0]
s.page_width,s.page_height=Cm(21),Cm(29.7)
s.left_margin,s.right_margin,s.top_margin,s.bottom_margin=Cm(2.6),Cm(2.1),Cm(2.25),Cm(2.2)
s.header_distance=s.footer_distance=Cm(1.1)
navy="163659"
teal="006B63"
def style(run,sz=13,bold=False,color="172535"):
    run.font.name="Times New Roman"
    run.font.size=Pt(sz)
    run.bold=bold
    run.font.color.rgb=RGBColor.from_string(color)
    return run
normal=doc.styles["Normal"]
normal.font.name="Times New Roman"
normal.font.size=Pt(13)
normal.paragraph_format.line_spacing=1.3
normal.paragraph_format.space_after=Pt(7)
style(s.header.paragraphs[0].add_run("KHAI PHÁ DỮ LIỆU     /     DM26-12                                         NHÓM 2"),10,True,teal)
ft=s.footer.paragraphs[0]
ft.alignment=Align.RIGHT
style(ft.add_run("Đối chứng nội bộ theo Date     /     "),10,False,navy)
fld=OxmlElement("w:fldSimple")
fld.set(qn("w:instr"),"PAGE")
ft._p.append(fld)
def para(t):
    p=doc.add_paragraph()
    p.alignment=Align.JUSTIFY
    style(p.add_run(t))
    return p
def title(t):
    p=doc.add_paragraph(style="Title")
    p.paragraph_format.space_before=Pt(30)
    style(p.add_run(t),28,True,"000000")
def page(unit,heading):
    p=doc.add_paragraph()
    p.paragraph_format.page_break_before=True
    style(p.add_run(unit),12,True,teal)
    p=doc.add_paragraph(style="Heading 1" if unit.startswith("Chương") else "Heading 2")
    p.paragraph_format.space_before=Pt(0)
    p.paragraph_format.space_after=Pt(12)
    style(p.add_run(heading),19,True,navy)
def table(s):
    lines=[k.split("|") for k in s.splitlines()]
    t=doc.add_table(rows=0,cols=len(lines[0]))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,row in enumerate(lines):
        cells=t.add_row().cells
        assert len(row)==len(cells)
        for j,(c,v) in enumerate(zip(cells,row)):
            fill=OxmlElement("w:shd")
            fill.set(qn("w:fill"),navy if not i else ("EBF4F2" if i%2 else "F6F8FB"))
            c._tc.get_or_add_tcPr().append(fill)
            p=c.paragraphs[0]
            p.paragraph_format.space_after=Pt(3)
            p.paragraph_format.space_before=Pt(3)
            style(p.add_run(v),13,i==0,"FFFFFF" if not i else navy)
    doc.add_paragraph().paragraph_format.line_spacing=Pt(3)
def fig(key,caption):
    p=doc.add_paragraph()
    p.alignment=Align.CENTER
    p.paragraph_format.space_after=Pt(0)
    p.add_run().add_picture(str(R/(key+".png")),width=Cm(15.3))
    p=doc.add_paragraph()
    style(p.add_run(caption),12,True,teal)
def source(t,url):
    p=doc.add_paragraph()
    link=OxmlElement("w:hyperlink")
    link.set(qn("r:id"),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=style(p.add_run(t),13,False,teal)
    r.underline=True
    link.append(r._r)
    p._p.append(link)

para("Trường Đại học Thủy Lợi • Phân hiệu TP.HCM")
para("Ngành Trí tuệ nhân tạo  /  Học phần Khai phá dữ liệu")
title("Phát hiện sản phẩm lỗi trên dây chuyền Bosch")
style(doc.add_paragraph().add_run("So sánh phát hiện bất thường và phân lớp có giám sát"),17,True,teal)
para("Trần Anh Hải và Lê Trung Hiếu")
para("Bản đối chiếu ngày 31 tháng 12 năm 2026")
fig("methods","Kết quả trên 236.634 sản phẩm của tập kiểm tra nội bộ")
para("Với 2.366 lượt kiểm tra, LightGBM học từ 509 nhãn lỗi phát hiện 93 sản phẩm lỗi. LOF phát hiện 30 và Isolation Forest phát hiện 5. Các con số này chưa đại diện cho lô sản xuất mới.")
para("Mã sinh viên, lớp, giảng viên và xác nhận đóng góp chờ sinh viên bổ sung.")

page("Chương 1","Giới thiệu bài toán")
para("Kỹ sư chất lượng phải quyết định kiểm tra sản phẩm nào khi số lượt kiểm tra ít hơn nhiều so với sản lượng. Một mô hình luôn trả về kết quả đạt sẽ có độ chính xác trên 99% ở lô đang xét nhưng bỏ sót cả 964 sản phẩm lỗi. Vì thế, quyết định chính là chọn một danh sách có giới hạn và đo số lỗi thực sự trong danh sách.")
para("Đề tài xem xét bốn câu hỏi. Khi chỉ học từ mẫu đạt, có thể tìm bao nhiêu lỗi trong 1% sản phẩm có điểm cao nhất? Ở mức nhãn nào phân lớp vượt phát hiện bất thường? Những tập trạm nào đi kèm tỷ lệ lỗi cao? Vì sao một sản phẩm khác thường vẫn có thể đạt và một lỗi có thể trông bình thường?")
para("Người dùng thứ hai là quản lý sản xuất. Họ có thể so sánh lợi ích của việc tăng công suất kiểm tra từ 0,5% lên 2%, hoặc đầu tư thêm vào nhãn. Chi phí tiền tệ và tổn thất bỏ sót chưa có trong dữ liệu. Báo cáo chỉ lượng hóa số lượt và số lỗi.")
para("Thời điểm dự báo giả định là cuối bản ghi Date của từng sản phẩm. Điểm được xếp sau khi nhận đủ lô. Lựa chọn theo ngưỡng là phép thử khác, với số lượt kiểm tra có thể thay đổi. Cả hai phụ thuộc giả định rằng phép đo đã tới hệ thống.")
para("Chương 2 và 3 trình bày nguồn, phạm vi và chất lượng dữ liệu. Chương 4 mô tả phương pháp. Chương 5 và 6 trình bày kết quả cùng tình huống sai. Chương 7 nêu các điều kiện cần kiểm tra tiếp.")

page("Chương 2","Tổng quan bộ dữ liệu và nghiên cứu liên quan")
para("Bosch công bố dữ liệu thông qua cuộc thi Bosch Production Line Performance trên Kaggle năm 2016 [1]. Dữ liệu có bốn dây chuyền và 52 trạm theo các cột Date. Tên L3_S32_F3850 biểu thị dây chuyền 3, trạm 32 và mã phép đo 3850. Tên cột không cho biết đơn vị hay chức năng vật lý.")
table("""Nhóm|Số biến|Ý nghĩa
Numeric|968|Giá trị đo
Categorical|2.140|Token phân loại
Date|1.156|Mốc ghi nhận
Id|1|Khóa ghép
Response|1|1 lỗi, 0 đạt""")
para("Quan hệ của ba bảng trong mỗi phần là Numeric ↔ Id ↔ Date và Numeric ↔ Id ↔ Categorical. Mỗi bảng train có 1.183.747 Id. Chỉ train_numeric có Response. Ba bảng test có 1.183.748 Id chưa biết nhãn. Không coi các sản phẩm đó là mẫu đạt.")
para("Nguồn được đối chiếu ngày 31/12/2026 với sáu SHA-256. Chưa có chứng từ ngày tải gốc hoặc giấy phép phân phối lại. Người tái lập cần dùng tài khoản có quyền theo điều khoản Kaggle. Gói bàn giao không chứa sáu CSV.")
para("Các bảng thống kê sử dụng toàn bộ train để mô tả. Việc học tham số, chọn mô hình và đánh giá dùng các tập tách theo thời gian.")

page("2.1  /  Nghiên cứu liên quan","Các kết quả Bosch đo những nhiệm vụ khác nhau")
para("Mangal và Kumar [2] dùng XGBoost với biến số, thời gian và mã hóa xác suất theo fold. Kiểm định chéo ngẫu nhiên ba phần cho AUC 0,718 và MCC 0,227. Trộn thời gian giữa các phần có thể cho phép quan sát những sản phẩm cùng lô ở hai phía của phép chia.")
para("Pavlyshenko [3] ghép ba bảng và bổ sung thời lượng. Tác giả giảm số mẫu âm, mã hóa one-hot, xếp hạng hơn 4.000 biến và giữ 500. Trên phần xác thực 25%, AUC là 0,753. Khi thêm thông tin dựa trên Id, AUC tăng lên 0,91. Ở đây Id chỉ phục vụ ghép hàng trong nhánh dự báo mới.")
para("Ferraro và cộng sự [4] khai thác sự tương đồng của giải thích SHAP để kết hợp mô hình theo từng mẫu. Tóm tắt công khai báo MCC 0,521 trên Bosch. Chưa xác minh đủ tỷ lệ lớp và cách chia nên không so hạng với kết quả nội bộ.")
para("Culligan [5] mô tả cách sắp xếp sản phẩm, đặc trưng đường đi và xếp tầng mô hình. Biến dùng hàng kế tiếp hữu ích khi phân tích hồi cứu cả lô. Tại thời điểm cần ra quyết định, hàng kế tiếp có thể chưa tồn tại. Vấn đề này phù hợp với cách Kaufman và cộng sự [6] mô tả thông tin vượt phạm vi dự báo.")
para("Mỗi kết quả cần gắn với tỷ lệ lỗi, cách chia và thời điểm thông tin sẵn có. Giao thức cân bằng nhân tạo đặc biệt nhạy với mẫu âm. Chương 5 báo cáo riêng hai phân bố.")

page("Chương 3","Tiền xử lý và phân tích khám phá")
fig("prevalence","Hình 1. Tỷ lệ sản phẩm lỗi trên bốn quần thể")
para("Có 6.879 sản phẩm lỗi trong train, tương ứng 0,581%. Tỷ lệ lỗi ở Fit cao hơn Validation và Holdout. Mô hình học trên tập cân bằng không thể diễn giải trực tiếp điểm đầu ra là xác suất lỗi ở nhà máy.")
fig("missing","Hình 2. Tỷ lệ thiếu theo loại dữ liệu")
para("Khoảng 97,33% ô phân loại và 81,08% ô Numeric bị thiếu. Thay đồng loạt bằng trung bình sẽ làm mất tín hiệu một trạm có hay không có số đo. Nhánh học phần giữ thêm cờ trạm.")

page("3.1  /  Trạm sản xuất","Mức thiếu và mức rủi ro theo trạm")
fig("coverage","Hình 3. Ba trạm ở mỗi đầu phân bố ô thiếu Numeric")
para("Tỷ lệ thiếu dao động từ 5,35% ở L3_S37 tới 99,19% ở L2_S28. Ngưỡng thiếu 95% giúp giảm chiều trong thí nghiệm học phần nhưng có thể loại tín hiệu hiếm. Nhánh mở rộng đo cả số ô hiện diện trên từng trạm.")
fig("station","Hình 4. Tỷ lệ lỗi trong nhóm sản phẩm có ghi nhận tại trạm")
para("L3_S32 ghi nhận 1.106 lỗi trong 24.543 sản phẩm. Tỷ lệ 4,51% cần được điều tra cùng lý do sản phẩm đi qua trạm. Dữ liệu ẩn danh không cho phép quy lỗi cho thiết bị.")

page("3.2  /  Tính đại diện","Rủi ro cao tại S32 vẫn chỉ bao phủ một phần nhỏ số lỗi")
fig("cohort","Hình 5. Số lỗi theo trạng thái hiện diện của F3850")
para("Trên Holdout tự nhiên, 842 trong 964 lỗi thiếu F3850. Nếu chỉ dựa vào nhóm có phép đo này, ngay cả việc tìm được cả 122 lỗi trong nhóm cũng chỉ đạt Recall 12,66%. Vì vậy cần báo cáo riêng nhóm thiếu F3850.")
table("""Vấn đề|Cách xử lý|Kiểm tra
Thiếu thời gian|Tách khỏi luồng Date|582 hàng
Trùng Id|Kiểm tra khóa ghép|Mỗi Id một hàng
Cắt qua mốc chia|Tách khỏi fit và chấm|22.196 hàng
Tỷ lệ lớp lệch|Giảm âm sau chia|Giữ Test tự nhiên
Cột trùng|So trên Fit|Lưu tên cột gốc""")
para("Chỉ sử dụng lịch sử của các sản phẩm kết thúc trước mốc đang xét. Hai sản phẩm cùng thời điểm kết thúc không cung cấp thông tin cho nhau. Việc giữ cờ thiếu chỉ mô tả dữ liệu quan sát được.")

page("Chương 4","Phương pháp khai phá dữ liệu")
para("Luồng xử lý của thí nghiệm học phần đi từ CSV → chia theo Date → chọn cột theo Fit → gộp theo trạm và dây chuyền → chuẩn hóa, PCA → học mô hình → khóa ngưỡng → xếp hạng lô.")
para("Đọc Numeric theo khối 12.000 hàng. Trong 968 cột, 428 đạt điều kiện tỷ lệ thiếu Fit không quá 95%. Từ đó tạo 35 cờ trạm và 12 thống kê của bốn dây chuyền. Mỗi dây chuyền có số đo hiện diện, giá trị trung bình và cực đại trị tuyệt đối. Khi số đếm bằng 0, hai đại lượng còn lại được điền 0.")
para("Chuẩn hóa từng biến bằng z = (x − μ) / σ. PCA chiếu z lên các hướng có phương sai lớn. Ước lượng trung bình, độ lệch chuẩn và trục chiếu chỉ dùng 50.000 sản phẩm đạt từ Fit. Mười thành phần giữ 71,23% phương sai. Hai phương pháp bất thường và mô hình phân lớp sử dụng chung phép chiếu.")
para("Isolation Forest [7] tách mẫu bằng ngưỡng và thuộc tính ngẫu nhiên. Mẫu tách được sau ít bước nhận điểm bất thường cao. Điểm tỷ lệ với 2 mũ −E(h)/c, trong đó h là độ dài đường đi và c chuẩn hóa theo cỡ mẫu. Dùng 100 cây, mỗi cây lấy 256 hàng.")
para("LOF so sánh mật độ cục bộ. LOF(x) là trung bình của lrd(o)/lrd(x) trên 20 láng giềng o, với lrd là nghịch đảo khoảng cách tiếp cận trung bình. Dùng chế độ novelty nên mẫu cần chấm không tham gia fit.")

page("4.1  /  Phân lớp","LightGBM và kiểm soát rò rỉ theo thời gian")
para("LightGBM [8] cộng các cây quyết định để giảm mất mát. Sau vòng m, điểm thô Fₘ(x) bằng F của vòng trước cộng tốc độ học nhân dự báo của cây mới. Mô hình học phần dùng trọng số lớp cân bằng để các lỗi hiếm có tác động lớn hơn vào hàm mất mát.")
para("Nhánh 17 biến lấy các độ lệch cảm biến, lịch sử trong cửa sổ trước E và thông tin đường đi hiện có. Nhánh mở rộng thêm 9 giá trị cảm biến hiện tại, 9 cờ thiếu, thời lượng, 50 số đếm trạm và 16 thống kê dây chuyền. Tổng 102 ứng viên. Lọc trên Fit loại bốn cờ trùng. Điểm Isolation Forest học trên mẫu đạt trong mỗi cửa sổ đưa số biến lên 99.")
para("Ở mỗi cửa sổ, chỉ các sản phẩm đã kết thúc trước thời điểm bắt đầu của tập đánh giá mới được dùng để fit. So sáu phương án, gồm giới hạn nhóm biến, giảm mẫu âm 1:1 hoặc 8:1, chọn 40 biến theo gain và thêm điểm bất thường. Mức 8:1 dùng trọng số dương 8. Không dùng Id, nhãn hàng xóm hoặc thông tin tập Test để dự đoán.")
para("Final 30 giữ nguyên để đo hồi cứu. Có 24 biến dùng quan sát kế tiếp và một biến phụ thuộc độ dài toàn chuỗi. Vì vậy thông tin của Final có thể vượt quá những gì kỹ sư biết tại E. Việc dựng lại biến lịch sử được tiến hành riêng sau khi đã quy định nhánh mới.")

page("Chương 5","Thực nghiệm và đánh giá")
table("""Tập|Số hàng|Lỗi|Tỷ lệ lỗi
Fit|690.157|5.091|0,738%
Validation|234.178|712|0,304%
Test tự nhiên|236.634|964|0,407%
Test 1:1|1.928|964|50%""")
para("Mẫu Test 1:1 là tập con cố định của Holdout có cùng 964 lỗi. Chỉ thay mẫu âm. Với K = floor(b × N), Precision@K là số lỗi trong K lượt chia K, Recall@K chia số lỗi toàn lô. Khi điểm hòa, dùng hoán vị cố định độc lập nhãn.")
para("Ở ngưỡng xác định, P = TP/(TP + FP), R = TP/(TP + FN) và F1 = 2PR/(P + R). MCC lấy TP × TN − FP × FN chia căn bậc hai của tích bốn tổng biên. AP tóm tắt Precision theo từng bước tăng Recall. PR-AUC hình thang được tính riêng [9].")
para("Môi trường Windows, Python 3.11.9, LightGBM 4.7.0, scikit-learn 1.9.1 và ba luồng CPU. Năm seed lấy mẫu 42, 73, 101, 137 và 211 dùng chung thuật toán. Các đối chứng học phần dùng seed 42.")
para("Bootstrap lấy lại đồng thời 12 khối Date, mỗi khối dài 30 đơn vị. Dùng 2.000 lượt và khoảng phân vị 95%. Chỉ biến thiên lô được mô phỏng, không huấn luyện lại từng lượt.")

page("5.1  /  Học phần","Hiệu quả khi giới hạn số lượt kiểm tra")
table("""Mô hình|0,5%|1%|2%|MCC
IF|2|5|17|0,0140
LOF|17|30|52|0,0151
GB 10%|58|93|117|0,0523
GB 25%|63|103|112|0,0467
GB 50%|81|106|117|0,0640
GB 100%|74|107|119|0,0704""")
para("Ba cột ngân sách là số lỗi bắt được trong 1.183, 2.366 và 4.732 lượt. MCC sử dụng ngưỡng chọn trên Validation. Ở 1%, GB dùng đủ nhãn có Precision 4,52% và Recall 11,10%. Trong cùng ngân sách, LOF đạt 1,27% và 3,11%.")
fig("labels","Hình 6. Số lỗi tìm được khi tăng tỷ lệ nhãn lỗi Fit")
para("Từ 509 lên 5.091 nhãn, số lỗi phát hiện ở 1% tăng từ 93 lên 107. Ở mức 0,5%, phương án 50% nhãn bắt 81 lỗi và phương án đủ nhãn bắt 74. Một seed chưa đủ để kết luận nên giảm số nhãn.")

page("5.2  /  Kiểm định cuốn chiếu","Lựa chọn cấu hình trước khi mở Test")
para("Hai cửa sổ trong Fit lấy mốc 550 và 770, đánh giá sản phẩm bắt đầu từ mốc và kết thúc trước 770 hoặc 992. Cửa sổ cuối dùng Fit và Validation đầy đủ. Tiêu chí là 0,5 AUC + 0,4 min(P,R) quy đổi về 1:1 + 0,1 AP, lấy trung bình ba cửa sổ. Trọng số là lựa chọn thiết kế của thí nghiệm.")
table("""Phương án|AUC|min(P,R)|Điểm
Giới hạn 36|0,588|0,551|0,51885
Mở rộng 1:1|0,599|0,561|0,52902
Trọng số 8|0,592|0,552|0,52197
Chọn 40|0,596|0,559|0,52640
Giảm lá|0,601|0,561|0,53009
Thêm IF|0,600|0,564|0,53051""")
para("Mỗi cửa sổ dùng chính kết quả đánh giá của nó để tìm điểm cân bằng giữa P và R. Đây là thống kê phục vụ chọn cấu hình, có thể lạc quan. Chỉ dùng ngưỡng của Validation cuối để chấm Test. Phương án thêm IF hơn phương án giảm lá khoảng 0,00042 điểm, chưa cho thấy khác biệt chắc chắn.")
para("Mỗi lần fit cuối dùng 45.819 sản phẩm, gồm 5.091 lỗi. Isolation Forest dùng 50 cây, 256 mẫu mỗi cây. LightGBM dùng 110 cây, 15 lá, tốc độ học 0,06. Giữ cả năm seed và ngưỡng khóa riêng.")

page("5.3  /  Kết quả theo ngưỡng","Bộ mở rộng chưa đạt mục tiêu 70 phần trăm")
table("""Test và nhánh|P %|R %|F1 %|MCC
1:1 Final|90,67|76,66|83,08|0,696
1:1 Past 17|56,64|44,96|50,10|0,108
1:1 Mới 99|58,27|33,55|42,51|0,104
Gốc Final|3,84|76,66|7,31|0,160
Gốc Past 17|8,83|10,68|9,66|0,093
Gốc Mới 99|9,21|8,92|9,03|0,087""")
para("Final giữ 0,5. Hai nhánh theo quá khứ dùng cùng quy tắc tối đa hóa min(P,R) quy đổi tỷ lệ 1:1 trên Validation cho bảng cân bằng và tối đa MCC Validation cho phân bố gốc. Mốc 50,10% là đối chứng bổ sung bằng ngưỡng mới cho mô hình 17 biến đã khóa. Kết quả 19,17% theo ngưỡng MCC trước đây vẫn được giữ.")
fig("mcc","Hình 7. MCC trên cùng các Id của Holdout tự nhiên")
para("Ở ngưỡng cố định 0,5 trên 1:1, F1 của 17 và 99 biến là 43,86% và 31,36%. Chênh lệch giữa các quy tắc cho thấy cần báo cáo cả ngưỡng và cách lấy mẫu.")

page("Chương 6","Phân tích kết quả và các câu hỏi khai phá")
para("Câu hỏi 1. Khi học từ mẫu đạt, IF tìm 5 lỗi và LOF tìm 30 lỗi ở ngân sách 1%. Chọn ngẫu nhiên 2.366 sản phẩm có kỳ vọng xấp xỉ 9,64 lỗi. IF thấp hơn kỳ vọng này trong lượt quan sát. LOF đạt khoảng 3,11 lần kỳ vọng.")
para("Câu hỏi 2. Ngay ở 509 nhãn lỗi Fit, GB đã bắt 93 lỗi. Đây là mức thấp nhất đã thử. Để xác định điểm giao cần định trước các mức nhỏ hơn, lặp nhiều seed và dành lô khác để đánh giá. Chi phí thu thập nhãn để xác định mẫu đạt và chọn ngưỡng Validation chưa được tính vào 509.")
para("Câu hỏi 3. Trong những tập trạm có tối thiểu 1.000 sản phẩm Fit, nhóm R1 có L1_S24 và các trạm S29, S30, S33, S34, S35, S37 của L3. Có 72 lỗi trên 4.466 sản phẩm, tỷ lệ 1,61% và lift 2,19. R2 thay S35 bằng S36, có 60 lỗi trên 4.475 sản phẩm.")
fig("routes","Hình 8. R1 đến R5 theo thứ tự trong results/course/routes.csv")
para("Tổ hợp L0_S21 và L2_S26 có 21 lỗi trong 1.658 trường hợp. Có thể dùng để đặt câu hỏi kiểm tra quy trình, chưa chứng minh hai trạm là nguyên nhân.")

page("6.1  /  Phân tích sai số","Vì sao bất thường có thể là sản phẩm đạt")
para("Câu hỏi 4. Chọn trước 10 sản phẩm có điểm IF cao nhất rồi 10 sản phẩm LOF cao nhất chưa trùng. Cả 20 có nhãn đạt. Trong số này, 11 tập trạm chưa xuất hiện ở Fit và 9 tập còn lại có dưới 1.000 mẫu. Những nhóm nhỏ dễ bị tách sớm trong cây hoặc có mật độ thấp so với láng giềng.")
para("Ví dụ sản phẩm 1253637 mang tổ hợp trạm chỉ gặp 10 lần trong Fit. Giá trị trung bình L2 lệch hơn 6,28 độ lệch chuẩn so với nhóm đạt. Mẫu đó nổi bật về thống kê nhưng Response bằng 0. Không thể quy một cảm biến là nguyên nhân chỉ từ độ lệch này.")
table("""Mô hình|Id lỗi|Hạng|Trong 1%
IF|1582365|241|Có
IF|401241|236.086|Không
LOF|628130|71|Có
LOF|1028354|236.446|Không""")
para("Bốn ví dụ được xem sau khi khóa, chỉ nhằm giải thích. Theo LOF, một lỗi nằm trong 71 sản phẩm đầu, trong khi một lỗi khác gần cuối bảng. Các thống kê gộp và PCA có thể làm mờ thay đổi nhỏ tại một phép đo. Cũng có thể phép đo liên quan đến lỗi không nằm trong dữ liệu cung cấp.")
para("Với nhánh 99 biến ở ngưỡng MCC, cả năm seed không bắt được lỗi nào trong 842 lỗi thiếu F3850. ROC-AUC của nhóm này chỉ khoảng 0,540. Đây là nhược điểm lớn nhất với nhu cầu kiểm tra rộng.")

page("6.2  /  Tính bất định","Phân biệt cải thiện xếp hạng với thay đổi ngưỡng")
para("Dùng cùng quy tắc ngưỡng cân bằng, thay 17 bằng 99 biến làm F1 giảm 7,59 điểm phần trăm. Khoảng ghép cặp 95% từ −12,89 tới −2,79. Precision trung bình tăng 1,63 điểm nhưng Recall giảm 11,41 điểm. Bộ mở rộng không đạt đồng thời ba chỉ tiêu.")
para("Trên phân bố tự nhiên, ROC-AUC tăng từ 0,5777 lên 0,5875. Khoảng chênh lệch từ −0,0212 tới +0,0383. AP giảm từ 0,01618 xuống 0,01593. Tại 1%, số lỗi bắt được tăng từ 111,4 lên 112,0. Chênh lệch Recall có khoảng chứa 0. Không có cơ sở thay thế mô hình cũ.")
para("Final phát hiện 213 lỗi trong cùng ngân sách. Hồi cứu toàn lô có thêm thông tin hàng kế tiếp. Mô hình khóa vẫn nhận diện được 739 lỗi ở ngưỡng 0,5, nhưng số báo động giả tăng từ 76 trên mẫu cân bằng lên 18.528 trên phân bố tự nhiên.")
para("Trung vị thời gian fit nhánh mới là 10,31 giây. Tạo đặc trưng từ toàn bộ train_numeric mất gần 283 giây, RSS đỉnh 831 MiB. Các tiến trình tái lập chạy đồng thời có thể làm tăng độ trễ. Thời gian này không bao gồm độ trễ truyền dữ liệu hay quy trình kiểm tra thực.")
para("Holdout cũ đã xuất hiện trong các vòng phân tích trước. Khóa mới kiểm soát lựa chọn trong lượt hiện tại. Khoảng bootstrap 12 khối không loại bỏ được thiên lệch do tái sử dụng lô.")

page("Chương 7","Kết luận và hướng phát triển")
para("Trong thí nghiệm học phần cùng đầu vào, một bộ phân lớp học với 509 lỗi tìm được 93 lỗi ở ngân sách 1%. Hai mô hình bất thường tìm được 5 và 30. Cần phân biệt năng lực phát hiện mẫu hiếm với khả năng xác định đúng lỗi sản xuất.")
para("Tín hiệu đường đi hỗ trợ điều tra. Nhóm có F3850 có tỷ lệ lỗi cao, nhưng phần lớn lỗi nằm ngoài nhóm đó. Kết quả nhánh mở rộng cho thấy thêm điểm bất thường, cảm biến hiện tại và nhiều mẫu âm chưa cải thiện nhất quán. Không lựa chọn lại theo kết quả Holdout.")
para("Bước nghiên cứu tiếp theo cần kiểm tra trước khả năng tiếp nhận phép đo, đặc biệt ở nhóm thiếu F3850. Kỹ sư nên xác minh các trạm gắn với tái kiểm và xác định liệu việc đi qua trạm đã biết tại thời điểm dự báo. Cần đặt ngân sách theo lô và thống nhất chi phí báo động giả với bộ phận chất lượng.")
para("Trước khi nhận một lô mới, cần khóa nguồn dữ liệu, bộ biến, cách xử lý trường hợp thiếu, mô hình và ngưỡng. Lưu giờ tới của phép đo, giờ hoàn thành và giờ có kết quả QA. Chỉ so sánh sau khi đã có nhãn của toàn lô và kiểm tra độ trễ.")
para("Tài liệu đi kèm bao gồm notebook đã chạy, mã nguồn, bảng điểm, khóa mô hình và hướng dẫn tái lập. Chưa có lô độc lập, xác nhận thời điểm nhận dữ liệu và đầy đủ minh chứng cá nhân để tuyên bố hoàn tất triển khai hoặc nghiệm thu hồ sơ học phần.")

page("Phụ lục A","Tài liệu tham khảo")
for row in [
("1. Bosch và Kaggle (2016). Bosch Production Line Performance. Dữ liệu và điều khoản cuộc thi.","https://www.kaggle.com/competitions/bosch-production-line-performance/data"),
("2. Mangal và Kumar (2016). Using Big Data to Enhance the Bosch Production Line Performance. IEEE Big Data, DOI 10.1109/BigData.2016.7840826.","https://arxiv.org/pdf/1701.00705"),
("3. Pavlyshenko (2016). Machine Learning, Linear and Bayesian Models for Logistic Regression in Failure Detection Problems. IEEE Big Data, DOI 10.1109/BigData.2016.7840828.","https://arxiv.org/pdf/1612.05740"),
("4. Ferraro và cộng sự (2026). ExpLusion. Computers & Industrial Engineering 217, 112101. DOI 10.1016/j.cie.2026.112101.","https://doi.org/10.1016/j.cie.2026.112101"),
("5. Culligan. Bosch Production Line Performance. Mã nguồn và mô tả lời giải Kaggle.","https://github.com/liamculligan/bosch-production-line-performance"),
("6. Kaufman, Rosset và Perlich (2011). Leakage in Data Mining. KDD.","https://cris.tau.ac.il/en/publications/leakage-in-data-mining-formulation-detection-and-avoidance-2/"),
("7. Liu, Ting và Zhou (2008). Isolation Forest. IEEE ICDM.","https://ieeexplore.ieee.org/document/4781136"),
("8. Ke và cộng sự (2017). LightGBM, NeurIPS 30.","https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
("9. Saito và Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than the ROC Plot. PLOS ONE 10(3), e0118432.","https://doi.org/10.1371/journal.pone.0118432")]:source(*row)
para("Đề cương nội bộ năm 2026–2027, đề DM26-12, phần 3 và 4. Chi tiết đối chiếu trong gói nghiệm thu.")

page("Phụ lục B","Phân công và khai báo sử dụng AI")
table("""Sinh viên|Phạm vi đề xuất|Tỷ lệ và ký tên
Trần Anh Hải|Tích hợp, đặc trưng, huấn luyện|Chờ xác nhận
Lê Trung Hiếu|EDA, tiền xử lý, hình và kiểm thử|Chờ xác nhận""")
para("Tài liệu tuần 1–3 có tên Trần Anh Hải ở báo cáo nghiệp vụ và kịch bản báo cáo. Chưa đủ bằng chứng để quy tác giả từng phần, xác nhận số giờ hoặc đồng nhất tài khoản Git với từng sinh viên. Bảng trên giữ phạm vi đề xuất trong README.")
table("""Giai đoạn|Minh chứng hiện có|Cần bổ sung
Tuần 1–3|Báo cáo và kịch bản tổng hợp|Nhật ký từng tuần
Tuần 4|Bản thực nghiệm và tài liệu kỹ thuật|Xác nhận nhóm
Đánh giá chéo|Chưa có phiếu ký|Mỗi người tự đánh giá""")
para("Codex hỗ trợ đọc yêu cầu, viết và chạy mã, kiểm toán, tra cứu công trình, dựng biểu đồ, soạn bản thảo báo cáo, notebook và slide. Sinh viên cần đối chiếu mã, kiểm chứng số liệu, ghi rõ phần tự thực hiện và tự trình bày được các lựa chọn.")
para("Cần bổ sung mã sinh viên, thông tin lớp, tỷ lệ đóng góp thống nhất, chữ ký, nhật ký thật và phiếu đánh giá chéo trước khi nộp. Tài liệu này chưa có chữ ký xác nhận.")
doc.save(R/"Bao_cao_DM26_12.docx")
