"""Create editable journal review documents from the canonical generated text."""
from pathlib import Path
import json,re
from docx import Document
from revision_numbers import revision_tables
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
P=Path(__file__).resolve().parent
def newdoc():
    d=Document(); s=d.sections[0]
    s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
    for name in ['Normal','Title','Heading 1','Heading 2','Heading 3']:
        st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0);st.font.size=Pt(12)
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=2
    d.styles['Title'].font.size=Pt(18); d.styles['Title'].font.bold=True
    d.styles['Title'].paragraph_format.line_spacing=1.1
    for st in d.styles:
        for border in list(st.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    for name in ['Normal','Title','Heading 1','Heading 2','Heading 3']:
        fonts=d.styles[name].element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if 'Theme' in key:del fonts.attrib[key]
        for key in ['ascii','hAnsi','cs','eastAsia']:fonts.set(qn('w:'+key),'Times New Roman')
    for name in ['Heading 1','Heading 2','Heading 3']: d.styles[name].font.bold=True
    ln=OxmlElement('w:lnNumType');ln.set(qn('w:countBy'),'1');ln.set(qn('w:restart'),'continuous');ln.set(qn('w:distance'),'240');s._sectPr.append(ln)
    f=s.footer.paragraphs[0];f.alignment=2
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
    d.core_properties.title=(P/'manuscript.md').read_text(encoding='utf8').splitlines()[0][2:]
    d.core_properties.author='';d.core_properties.last_modified_by=''
    return d
def prose(d,s):
    p=d.add_paragraph()
    for i,part in enumerate(re.split(r'\*\*(.*?)\*\*',s)):
        r=p.add_run(part);r.bold=bool(i%2)
    return p
def addtable(d,t,label):
    cap=d.add_paragraph(label+' '+t['title']);cap.runs[0].bold=True;cap.paragraph_format.keep_with_next=True
    cap.paragraph_format.line_spacing=1.15
    tab=d.add_table(rows=1,cols=len(t['headers']));tab.style='Table Grid';tab.autofit=False
    widths=([1.65,4.85] if len(t['headers'])==2 else [1.35]+[(6.5-1.35)/(len(t['headers'])-1)]*(len(t['headers'])-1))
    for c,w in zip(tab.columns,widths):c.width=Inches(w)
    for i,h in enumerate(t['headers']):tab.rows[0].cells[i].text=h
    repeat=OxmlElement('w:tblHeader');tab.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in t['rows']:
        cells=tab.add_row().cells
        for c,txt in zip(cells,row):c.text=str(txt)
    for ir,row in enumerate(tab.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for c,w in zip(row.cells,widths):
            c.width=Inches(w)
            for p in c.paragraphs:
                p.paragraph_format.line_spacing=1.08;p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                for r in p.runs:r.font.size=Pt(9);r.bold=(ir==0)
            if ir==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EEEEEE');c._tc.get_or_add_tcPr().append(shade)
    p=d.add_paragraph(t['note']);p.paragraph_format.line_spacing=1.1
    for r in p.runs:r.font.size=Pt(9)
def main():
    s=(P/'manuscript.md').read_text(encoding='utf8'); d=newdoc()
    core=s.split('## Tables')[0]
    for block in core.split('\n\n'):
        block=block.strip()
        if not block:continue
        if block.startswith('# '):d.add_paragraph(block[2:],'Title')
        elif block.startswith('### '):d.add_paragraph(block[4:],'Heading 2')
        elif block.startswith('## '):
            h=d.add_paragraph(block[3:],'Heading 1')
            if block.startswith('## Abstract') or block.startswith('## 1 Introduction') or block.startswith('## References'):h.paragraph_format.page_break_before=True
        else:prose(d,block)
    tables=json.loads((P/'data/tables.json').read_text(encoding='utf8'))+revision_tables()
    for i,t in enumerate(tables):
        d.add_page_break();addtable(d,t,f'Table {i+1}')
    order=json.loads((P/'figure_order.json').read_text(encoding='utf8'))['order']
    # Only the captions section: a body paragraph may legitimately begin
    # "Figure 1 shows ...", and matching the whole document counted it once.
    captions=re.findall(r'^Fig\. \d+ .*$',s.split('## Figure captions')[1],re.M)
    assert len(captions)==len(order),'%d captions for %d figures'%(len(captions),len(order))
    for i,(caption,stem) in enumerate(zip(captions,order),1):
        d.add_page_break();p=d.add_paragraph();p.paragraph_format.line_spacing=1;p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(P/('figures/%s.png'%stem)),width=Inches(6.5))
        p=d.add_paragraph();p.paragraph_format.line_spacing=1.1
        head,rest=caption.split(' ',2)[0:2],caption.split(' ',2)[2]
        p.add_run(f'Fig. {i} ').bold=True;p.add_run(rest).italic=True
        for r in p.runs:r.font.size=Pt(10)
    d.save(P/'manuscript.docx')
    d=newdoc();d.add_paragraph('Online Resource 1 Supplementary information','Title');prose(d,s.splitlines()[0][2:])
    p=d.add_paragraph('Ultrasonics | Shuji Yamamoto\nInstitute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan\nCorresponding author: yamamoto@lisit.jp')
    p.paragraph_format.line_spacing=1
    for r in p.runs:r.font.size=Pt(10)
    prose(d,'Complete saved-output endpoints for the same 90 held-out phantoms in each acquisition condition. No additional model inference or training was performed for these tables.')
    for i,t in enumerate(json.loads((P/'data/supplement-tables.json').read_text(encoding='utf8'))):
        if i:d.add_page_break()
        addtable(d,t,f'Table S{i+1}')
    d.save(P/'supplement.docx')
if __name__=='__main__':main()
