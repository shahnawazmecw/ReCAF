"""Build the manuscript (.docx) from content.py and refs.py.

Times New Roman 12 pt, 1.5 line spacing, A4, numbered citations in order of first appearance (Elsevier
numbered style, as used by Information Fusion). Usage: python build_paper.py
"""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
import latex2mathml.converter
from lxml import etree

import content as C
from refs import REFS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'ReCAF_InformationFusion.docx')
FONT = 'Times New Roman'
CITE = re.compile(r'\{([a-z0-9_,]+)\}')

order = []


def number_citations(text):
    def rep(m):
        keys = m.group(1).split(',')
        if not all(k in REFS for k in keys):
            return m.group(0)  # not a citation (e.g. set notation)
        nums = []
        for k in keys:
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(set(nums))
        parts, i = [], 0  # compress runs: [3-5]
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            parts.append(f'{nums[i]}–{nums[j]}' if j - i >= 2 else ', '.join(str(n) for n in nums[i:j + 1]))
            i = j + 1
        return '[' + ', '.join(parts) + ']'
    return CITE.sub(rep, text)


def set_font(run, size=12, bold=False, italic=False, color=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic
    if color:
        run.font.color.rgb = RGBColor(*color)


MML2OMML = etree.XSLT(etree.parse(r'C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL'))


def omml(latex):
    """LaTeX -> MathML (latex2mathml) -> native Word equation (Office's MML2OMML.XSL)."""
    return MML2OMML(etree.fromstring(latex2mathml.converter.convert(latex).encode('utf8'))).getroot()


def add_text(p, text, size=12, bold=False, italic=False, color=None):
    """Plain text with inline ⟦LaTeX⟧ spans turned into Word equations."""
    for i, part in enumerate(re.split(r'⟦([^⟧]*)⟧', text)):
        if i % 2:
            p._p.append(omml(part))
        elif part:
            set_font(p.add_run(part), size, bold, italic, color)


def para(doc, text, size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6,
         indent=True, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after); pf.space_before = Pt(0); pf.line_spacing = 1.5
    if indent:
        pf.first_line_indent = Cm(0.6)
    add_text(p, number_citations(text), size, bold, italic, color)
    return p


def heading(doc, text, level):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12 if level == 1 else 8); pf.space_after = Pt(6); pf.keep_with_next = True
    pf.line_spacing = 1.5
    p.style = doc.styles[f'Heading {level}']
    r = p.add_run(text)
    set_font(r, 12, bold=True, italic=(level == 2), color=(0, 0, 0))
    return p


def equation(doc, text, num):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(4); pf.space_after = Pt(4); pf.line_spacing = 1.5
    sec = doc.sections[0]
    width = sec.page_width - sec.left_margin - sec.right_margin
    pf.tab_stops.add_tab_stop(int(width / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
    add_text(p, '\t⟦' + text + '⟧\t')
    set_font(p.add_run(f'({num})'), 12)


def shade(cell, hex_fill):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement('w:shd'); shd.set(qn('w:val'), 'clear'); shd.set(qn('w:color'), 'auto'); shd.set(qn('w:fill'), hex_fill)
    tcPr.append(shd)


def table(doc, caption, header, rows):
    cap = para(doc, caption, size=10, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, space_after=3)
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; c.text = ''
        set_font(c.paragraphs[0].add_run(h), 9.5, bold=True); shade(c, 'E7E6E6')
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]; c.text = ''
            set_font(c.paragraphs[0].add_run(number_citations(v)), 9.5, bold=(row[0].startswith(('ReCAF', 'Total'))))
    sec = doc.sections[0]
    full = sec.page_width - sec.left_margin - sec.right_margin
    first = {'Method': Cm(3.9), 'Variant': Cm(4.6), 'Work': Cm(2.9)}.get(header[0], int(full / len(header)))
    fixed = {'W/L': 1.45, 'p': 1.4, 'Core model': 3.6, 'Input': 1.35, 'Rank': 1.25, 'Gain': 1.35}
    if 'Core model' in header:
        fixed.update({'Overall': 1.55, 'Worst': 1.5})
    narrow = {j: Cm(fixed[h]) for j, h in enumerate(header) if h in fixed}
    n_rest = len(header) - 1 - len(narrow)
    rest = int((full - first - sum(narrow.values())) / n_rest) if n_rest else 0
    if not n_rest:  # every column has a fixed width: give the slack to the first column
        first = full - sum(narrow.values())
    t.autofit = False
    for i, r in enumerate(t.rows):
        trPr = r._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))   # never break a row across pages
        if i == 0:
            trPr.append(OxmlElement('w:tblHeader'))  # repeat the header row on every page
        for j, c in enumerate(r.cells):
            c.width = first if j == 0 else narrow.get(j, rest)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
            c.paragraphs[0].paragraph_format.keep_with_next = len(rows) <= 12  # keep short tables on one page
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(doc, path, caption):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    widths = {'cost_curve': 11, 'radar': 13.5, 'fault_flags': 12.5}
    w = next((cm for key, cm in widths.items() if key in path), 16)
    p.add_run().add_picture(os.path.join(HERE, path), width=Cm(w))
    p.paragraph_format.keep_with_next = True  # keep each figure with its caption
    para(doc, caption, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=False)


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
        setattr(sec, m, Cm(2.5))
    st = doc.styles['Normal']; st.font.name = FONT; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    for lvl in (1, 2):
        hs = doc.styles[f'Heading {lvl}']; hs.font.name = FONT; hs.font.color.rgb = RGBColor(0, 0, 0)
        rf = hs.element.rPr.rFonts  # drop theme fonts (Calibri) so paragraph marks are Times New Roman too
        for att in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
            rf.attrib.pop(qn(att), None)
        for att in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
            rf.set(qn(att), FONT)

    para(doc, C.TITLE, size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=12)
    para(doc, C.AUTHORS, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=12)
    heading(doc, 'Highlights', 1)
    for h in C.HIGHLIGHTS:
        assert len(h) <= 85, (len(h), h)
        para(doc, '• ' + h, indent=False, space_after=2)
    heading(doc, 'Abstract', 1)
    para(doc, C.ABSTRACT, indent=False)
    p = para(doc, '', indent=False)
    set_font(p.add_run('Keywords: '), 12, bold=True); set_font(p.add_run('; '.join(C.KEYWORDS)), 12)

    for b in C.BLOCKS:
        kind = b[0]
        if kind == 'h1':
            heading(doc, b[1], 1)
        elif kind == 'h2':
            heading(doc, b[1], 2)
        elif kind == 'p':
            para(doc, b[1])
        elif kind == 'list':
            for i, item in enumerate(b[1], 1):
                p = para(doc, f'({i}) ' + item, indent=False, space_after=4)
                p.paragraph_format.left_indent = Cm(0.6)
        elif kind == 'eq':
            equation(doc, b[1], b[2])
        elif kind == 'fig':
            figure(doc, b[1], b[2])
        elif kind == 'table':
            table(doc, b[1], b[2], b[3])
        elif kind == 'pending':
            para(doc, '[PENDING] ' + b[1], italic=True, color=(0xC0, 0x00, 0x00))

    heading(doc, 'References', 1)
    for i, k in enumerate(order, 1):
        p = para(doc, f'[{i}] {REFS[k]}', size=10, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, space_after=2)
        p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.line_spacing = 1.15
    unused = [k for k in REFS if k not in order]
    doc.save(OUT)
    words = sum(len(b[1].split()) for b in C.BLOCKS if b[0] in ('p', 'pending')) + len(C.ABSTRACT.split())
    print(f'saved {OUT}\n  references cited: {len(order)} (limit 50); unused in refs.py: {unused}\n  ~words in text: {words}; '
          f'abstract words: {len(C.ABSTRACT.split())}')


if __name__ == '__main__':
    build()
