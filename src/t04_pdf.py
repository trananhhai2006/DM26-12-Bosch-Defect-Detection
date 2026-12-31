"""Generate a separate PDF edition using the paragraphs, artwork and tables in the manuscript."""
from pathlib import Path
from xml.sax.saxutils import escape
import io
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table as DT
from docx.text.paragraph import Paragraph as DP
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
R=Path("results/task04")
d=Document(R/"Bao_cao_DM26_12.docx")
for font,file in [("T","times.ttf"),("B","timesbd.ttf")]:
    pdfmetrics.registerFont(TTFont(font,"C:/Windows/Fonts/"+file))
pdfmetrics.registerFontFamily("T",normal="T",bold="B")
w,h=A4
left=69
width=w-128
c=Canvas(str(R/"Bao_cao_DM26_12.pdf"),pagesize=A4)
c.setTitle("Phát hiện sản phẩm lỗi trên dây chuyền Bosch")
c.setAuthor("DM26-12")
navy="#163659"
teal="#006B63"
def text(t,sz=13,b=False,col=navy):
    return Paragraph(t,ParagraphStyle("print",fontName="B" if b else "T",fontSize=sz,leading=1.3*sz,textColor=HexColor(col)))
def page(n):
    c.setFillColor(HexColor(teal))
    c.setFont("B",10)
    c.drawString(left,h-39,"KHAI PHÁ DỮ LIỆU     /     DM26-12")
    c.drawRightString(w-59,h-39,"NHÓM 2")
    c.drawRightString(w-59,32,"Đối chứng nội bộ theo Date     /     "+str(n))
    return h-69
n=1
y=page(n)
for e in d.element.body:
    if e.tag==qn("w:p"):
        p=DP(e,d)
        if p.paragraph_format.page_break_before:
            print(n,round(y))
            assert y>44
            c.showPage()
            n+=1
            y=page(n)
        pic=e.xpath(".//a:blip")
        if pic:
            a=ImageReader(io.BytesIO(d.part.related_parts[pic[0].get(qn("r:embed"))].blob))
            x0,y0=a.getSize()
            size=417
            ht=y0*size/x0
            y-=ht
            c.drawImage(a,left+(width-size)/2,y,size,ht,mask="auto")
            y-=6
            continue
        links=e.xpath(".//w:hyperlink")
        if links:
            link=links[0]
            t=escape("".join(link.itertext()) if False else "".join(i.text for i in link.xpath(".//w:t")))
            url=d.part.rels[link.get(qn("r:id"))].target_ref
            o=text(f'<link href="{url}">{t}</link>',13,False,teal)
        elif not p.text:continue
        else:
            r=p.runs[0]
            o=text(escape(p.text),r.font.size.pt,bool(r.bold),"#"+str(r.font.color.rgb))
            if p.style.name.startswith("Heading"):
                c.bookmarkPage(str(n))
                c.addOutlineEntry(p.text,str(n))
    elif e.tag==qn("w:tbl"):
        data=[[text(escape(v.text),13,not i,navy if i else "#FFFFFF") for v in row.cells] for i,row in enumerate(DT(e,d).rows)]
        o=Table(data,colWidths=[width/len(data[0])]*len(data[0]))
        o.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),HexColor(navy)),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#EAF3F2"),HexColor("#F4F7FB")]),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    else:continue
    ht=o.wrap(width,h)[1]
    y-=ht
    o.drawOn(c,left,y)
    y-=11
print(n,round(y))
assert n==19 and y>44
c.save()
