"""Xuất bản cùng nội dung thành DOCX, PDF A4 và bài trình bày chỉnh sửa được."""
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pptx import Presentation
from pptx.util import Inches,Pt as SlidePt
from pptx.dml.color import RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image as PDFImage

from src.report_content import chapters

BOOK = ["Giới thiệu bài toán","Dataset và nghiên cứu liên quan","Tiền xử lý và EDA","Phương pháp khai phá dữ liệu",
        "Thực nghiệm và đánh giá","Phân tích kết quả","Kết luận và hướng phát triển"]
REFS = ["[1] Bosch. Bosch Production Line Performance. Kaggle, 2016. https://www.kaggle.com/competitions/bosch-production-line-performance/data và /rules.",
        "[2] Liu, F. T., Ting, K. M., Zhou, Z.-H. Isolation Forest. ICDM, 2008, tr. 413–422. DOI 10.1109/ICDM.2008.17.",
        "[3] Breunig, M. M., Kriegel, H.-P., Ng, R. T., Sander, J. LOF: Identifying Density-Based Local Outliers. SIGMOD, 2000, tr. 93–104. DOI 10.1145/335191.335388.",
        "[4] Breiman, L. Random Forests. Machine Learning 45, 2001, tr. 5–32. DOI 10.1023/A:1010933404324."]


def documents(study,data,out):
    sections=chapters(study,data)
    captions=json.loads((study/"figures/captions.json").read_text(encoding="utf8"))
    font_dir=Path(os.environ.get("BOSCH_FONTS",Path(os.environ.get("WINDIR","."))/"Fonts"))
    for alias,file in [("TNR","times.ttf"),("TNRB","timesbd.ttf")]:
        pdfmetrics.registerFont(TTFont(alias,str(font_dir/file)))
    doc=Document()
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Cm(21),Cm(29.7)
    sec.top_margin,sec.bottom_margin,sec.left_margin,sec.right_margin=Cm(1.9),Cm(1.9),Cm(2.2),Cm(2.2)
    for style in ("Normal","Title","Heading 1","Heading 2"):
        s=doc.styles[style]
        s.font.name="Times New Roman"
        s.font.size=Pt(13 if style=="Normal" else 18)
        s.paragraph_format.line_spacing=1.3
        s.paragraph_format.space_after=Pt(5)
    footer=sec.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("DM26-12   ·   ")
    page_field=OxmlElement("w:fldSimple")
    page_field.set(qn("w:instr"),"PAGE")
    footer._p.append(page_field)
    pdf=SimpleDocTemplate(str(out/"Bao_cao.pdf"),pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,topMargin=19*mm,bottomMargin=19*mm)
    story=[]
    normal=ParagraphStyle("body",fontName="TNR",fontSize=13,leading=16.9,spaceAfter=5)
    head=ParagraphStyle("head",fontName="TNRB",fontSize=17,leading=22,spaceAfter=9,textColor=colors.HexColor("#174b5c"))
    small=ParagraphStyle("table",fontName="TNR",fontSize=11,leading=14)
    def para(value,heading=False):
        doc.add_paragraph(value,style="Heading 1" if heading else "Normal")
        story.append(Paragraph(escape(value),head if heading else normal))
    def table(rows):
        grid=doc.add_table(rows=0,cols=len(rows[0]))
        grid.style="Light Shading Accent 1"
        for row in rows:
            for cell,value in zip(grid.add_row().cells,row):
                cell.text=str(value)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(1)
                    for r in p.runs:
                        r.font.name="Times New Roman"
                        r.font.size=Pt(11)
        grid_pdf=Table([[Paragraph(escape(str(v)),small) for v in row] for row in rows],
                       colWidths=[162*mm/len(rows[0])]*len(rows[0]),repeatRows=1)
        grid_pdf.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#d4e7e8")),
                                    ("GRID",(0,0),(-1,-1),.35,colors.grey),("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.extend([grid_pdf,Spacer(1,5)])
    def newpage():
        doc.add_page_break()
        story.append(PageBreak())
    def chart(path):
        with Image.open(path) as im:
            scale=min(156*mm/im.width,64*mm/im.height)
            w,h=im.width*scale,im.height*scale
        doc.add_picture(str(path),width=Pt(w),height=Pt(h))
        story.append(PDFImage(str(path),width=w,height=h))
    para("ĐỒ ÁN KHAI PHÁ DỮ LIỆU   /   DM26-12")
    para("Phát hiện sản phẩm lỗi trên dây chuyền Bosch",True)
    para("So sánh xếp hạng ngoại lệ với phân lớp có giám sát khi năng lực kiểm tra bị giới hạn")
    para("Nhóm thực hiện, lớp, giảng viên hướng dẫn và ngày xác nhận: [người dùng bổ sung].")
    para("Tóm tắt",True)
    para("Thí nghiệm trên 1.183.747 sản phẩm đánh giá bốn phương án tại ba ngân sách kiểm tra. Ở 1%, rừng cô lập phát hiện 20 lỗi, LOF phát hiện 12 và rừng phân lớp dùng toàn bộ nhãn Train phát hiện 320. Chỉ 412 nhãn lỗi Train đã giúp phân lớp phát hiện 238 lỗi. Kết quả hỗ trợ ưu tiên kiểm tra; quan hệ trạm và lỗi cần đối chiếu với hồ sơ sản xuất.")
    newpage()
    para("Mục lục",True)
    for ch,title in enumerate(BOOK,1):
        i=next(i for i,s in enumerate(sections) if s["ch"]==ch)
        para(f"Chương {ch}. {title}   ·   {i+4}")
    para("Tài liệu tham khảo và thông tin xác nhận   ·   20")
    newpage()
    para("Danh mục bảng và hình",True)
    ti=fi=0
    for i,s in enumerate(sections,4):
        if s["table"]:
            ti+=1
            para(f"Bảng {ti}. {s['title']}   ·   trang {i}")
    for i,s in enumerate(sections,4):
        if s["figure"]:
            fi+=1
            para(f"Hình {fi}. {s['title']}   ·   trang {i}")
    ti=fi=0
    for s in sections:
        newpage()
        para(f"CHƯƠNG {s['ch']}   /   {BOOK[s['ch']-1]}")
        para(s["title"],True)
        for paragraph in s["paragraphs"]:
            para(paragraph)
        if s["table"]:
            ti+=1
            para(f"Bảng {ti}. {s['title']}")
            table(s["table"])
        if s["figure"]:
            fi+=1
            chart(study/"figures"/(s["figure"]+".png"))
            para(f"Hình {fi}. "+captions[s["figure"]])
        para("Notebook đối chiếu: "+s["source"]+".")
    newpage()
    para("Tài liệu tham khảo",True)
    for ref in REFS:
        para(ref)
    para("Phụ lục · Khai báo sử dụng AI",True)
    para("Trợ lý AI hỗ trợ rà soát mã, viết và chạy kiểm thử, xây dựng thực nghiệm, tổng hợp bảng biểu và soạn thảo báo cáo. Người thực hiện cần kiểm tra kết quả, nguồn tham khảo và phần diễn giải trước khi nộp.")
    para("Phân công và nhật ký xác nhận",True)
    table([["Thành viên","Nhiệm vụ","Đóng góp / xác nhận"],["[Bổ sung]","[Bổ sung]","[Bổ sung]"]])
    para("Dấu vết thực thi nằm trong manifest.json của từng công đoạn và log của run_all.py. Nhật ký cá nhân, ngày thực hiện và chữ ký do từng thành viên bổ sung.")
    table([["Ngày","Thành viên / nội dung thực tế","Xác nhận"],["[Bổ sung]","[Bổ sung]","[Bổ sung]"]])
    doc.save(out/"Bao_cao.docx")
    def footer_pdf(canvas,doc):
        canvas.setFont("TNR",10)
        canvas.drawRightString(A4[0]-22*mm,12*mm,f"DM26-12   ·   {doc.page}")
    pdf.build(story,onFirstPage=footer_pdf,onLaterPages=footer_pdf)
    slides(study,out)


def slides(study,out):
    deck=Presentation()
    deck.slide_width,deck.slide_height=Inches(13.33),Inches(7.5)
    entries=[
        ("Bosch · Ưu tiên kiểm tra sản phẩm","Trong 2.367 lượt kiểm tra, mô hình nào tìm được nhiều lỗi nhất?",None,"Mở đầu bằng giới hạn nhân lực kiểm tra. Nêu rõ một cảnh báo cần bước xác minh."),
        ("Bốn câu hỏi khai phá","Học từ hàng đạt bắt được bao nhiêu lỗi?\nBao nhiêu nhãn giúp phân lớp vượt phát hiện ngoại lệ?\nTrạm và tuyến nào gắn với lỗi?\nVì sao ngoại lệ và lỗi không trùng nhau?",None,"Giới thiệu mục tiêu chính ở ngân sách 1% và hai ngân sách phụ."),
        ("1.183.747 sản phẩm · 6.879 lỗi","968 phép đo ẩn danh tại 50 trạm thuộc 4 dây chuyền. Tỷ lệ lỗi 0,581%. Chia phân tầng trước khi giữ 10% Train đạt. Validation và Test giữ tỷ lệ tự nhiên.","lines","Giải thích vì sao không báo độ chính xác tổng thể làm tiêu chí chính."),
        ("Giữ thông tin tuyến trước khi điền thiếu","Bộ xử lý học trên 70.612 sản phẩm đạt. Giữ 476 phép đo và thêm 60 biến tuyến. Điền trung vị. Một sản phẩm có thể có số đo ở nhiều trạm.","missing","Chỉ có tập trạm quan sát, chưa có thứ tự thời gian."),
        ("Bốn phương án, một hàng chờ","Ngẫu nhiên làm mốc. IF cô lập bằng phép cắt. LOF so mật độ hàng xóm sau chuẩn hóa và PCA. RF có trọng số học từ nhãn lỗi. Cùng ma trận 536 cột trước biến đổi riêng của LOF.",None,"Nêu seed, tiêu chí Validation và việc khóa cấu hình trước Test."),
        ("Chỉ học mẫu đạt · IF tìm 20 lỗi, LOF tìm 12","Trong 2.367 lượt, ngẫu nhiên tìm 15 lỗi. IF và LOF đều bỏ sót trên 1.350 lỗi. Một cấu hình có AP tốt vẫn có thể kém ở đầu bảng.","score_IF","Khoảng 45 giây. Phân biệt độ hiếm của dữ liệu với nhãn lỗi."),
        ("Học có nhãn · 320 lỗi ở ngân sách 1%","RF100 đạt precision 13,52% và recall 23,26%. Cờ L3_S32 đứng đầu về giảm Gini. Biến quan trọng gợi ý nơi kiểm tra thêm.","importance","So sánh với cùng 2.367 lượt, không thay đổi mẫu số."),
        ("412 nhãn lỗi đã vượt cả IF và LOF","RF10 tìm 238 lỗi. RF25 tìm 299, RF50 tìm 314 và RF100 tìm 320. Ngưỡng thấp hơn 412 chưa được thử.","labels","Giải thích mẫu nhãn lồng nhau, tập đạt cố định và chi phí nhãn Validation."),
        ("Chi phí biên tăng khi mở rộng hàng chờ","0,5% bắt 252 lỗi. 1% bắt 320 lỗi. 2% bắt 353 lỗi. Thêm 2.367 lượt sau mức 1% chỉ bắt thêm 33 lỗi.","budgets","Đề nghị so chi phí kiểm tra biên với chi phí bỏ sót."),
        ("Luật trạm phải kiểm chứng ngoài Train","L1_S24 + L2_S26 + L3_S32 gặp 50 lỗi trong 518 sản phẩm Validation. Tỷ lệ 9,65%, lift 16,61. Kiểm tra hồ sơ lô trước can thiệp.","stations","Nhấn mạnh tiền đề có thể là tập con của nhiều tuyến hoàn chỉnh."),
        ("Hạng 1 vẫn đạt; hạng 236.740 vẫn lỗi","Id 2169985 đạt dù đứng đầu IF. Id 608285 lỗi dù gần cuối. 20 hồ sơ đã lưu đủ trạm, tỷ lệ thiếu, điểm và phép đo lệch.",None,"Đối chiếu giả thuyết tuyến hiếm với bằng chứng; tránh suy diễn nguyên nhân."),
        ("Đề xuất thử nghiệm ở lô sản xuất kế tiếp","Ưu tiên RF cho hàng chờ kiểm tra. Giữ mẫu đối chứng ngẫu nhiên để ước lượng lỗi lọt. Ghi nhận chi phí và mức độ nghiêm trọng. Kiểm chứng qua thời gian trước khi triển khai.",None,"Kết luận trong khoảng 45 giây. Chỉ một seed, cùng Test lịch sử, chưa có chi phí thực địa.")
    ]
    for i,(title,body,fig,notes) in enumerate(entries,1):
        slide=deck.slides.add_slide(deck.slide_layouts[6])
        def box(x,y,w,h,txt,size,color,bold=False):
            shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
            frame=shape.text_frame
            frame.word_wrap=True
            frame.text=txt
            for p in frame.paragraphs:
                p.font.name="Calibri"
                p.font.size=SlidePt(size)
                p.font.bold=bold
                p.font.color.rgb=RGBColor.from_string(color)
        box(.65,.35,12,.4,f"DM26-12  /  KHAI PHÁ DỮ LIỆU                                  {i:02d} / 12",14,"34777A")
        box(.65,1,12,1.3,title,33,"183747",True)
        box(.65,2.55,5 if fig else 11.7,4.2,body,23 if fig else 28,"284555")
        if fig:
            path=study/"figures"/(fig+".png")
            with Image.open(path) as im:
                ratio=min(6.5/im.width,4.45/im.height)
                slide.shapes.add_picture(str(path),Inches(6.1),Inches(2.25),width=Inches(im.width*ratio),height=Inches(im.height*ratio))
        slide.notes_slide.notes_text_frame.text=notes
    deck.save(out/"Thuyet_trinh.pptx")
