# -*- coding: utf-8 -*-
"""Generate 实验进展梳理_分阶段记录.docx (stage-by-stage experiment log).

Follows the docx skill's report rules: R1 cover (MC-1 Medical Blue), real TOC
field, 3-zone page numbering (cover hidden / TOC roman / body arabic),
Profile-A fonts (SimSun body / SimHei headings), 1.3x line spacing,
CJK first-line indent, header-shaded data tables.
"""

import math
import os
import struct

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "实验进展梳理_分阶段记录.docx")
MEDIA = os.path.join(ROOT, "demo", "media")

# ── Palette: MC-1 Medical Blue ──────────────────────────────────────────── #
PAL = {
    "bg": "F5F8FC", "primary": "1A5276", "accent": "2E86C1",
    "cover": {"titleColor": "1A5276", "subtitleColor": "606060",
              "metaColor": "707070", "footerColor": "A0A0A0"},
    "table": {"headerBg": "2E86C1", "headerText": "FFFFFF",
              "accentLine": "1A5276", "innerLine": "D0DDE8",
              "surface": "EDF3F8"},
}
BLACK = "000000"
GRAY = "808080"


def rgb(hx):
    return RGBColor(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


# ── OOXML helpers ───────────────────────────────────────────────────────── #
def set_run(run, text=None, cn="宋体", en="Times New Roman", size=12,
            bold=False, color=BLACK, italic=False, spacing=None):
    if text is not None:
        run.text = text
    run.font.name = en
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    if spacing is not None:  # character spacing, twentieths of a point
        rPr = run._element.get_or_add_rPr()
        sp = OxmlElement("w:spacing")
        sp.set(qn("w:val"), str(spacing))
        rPr.append(sp)


def para_border(p, edges):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    for tag, spec in edges.items():
        el = OxmlElement("w:%s" % tag)
        el.set(qn("w:val"), spec.get("val", "single"))
        el.set(qn("w:sz"), str(spec.get("sz", 4)))
        el.set(qn("w:color"), spec.get("color", "000000"))
        el.set(qn("w:space"), str(spec.get("space", 1)))
        pBdr.append(el)
    pPr.append(pBdr)


def cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def cell_valign_top(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    va = OxmlElement("w:vAlign")
    va.set(qn("w:val"), "top")
    tcPr.append(va)


def table_borders(table, color="A0A0A0", sz=4):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def table_borders_none(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        borders.append(el)
    tblPr.append(borders)


def row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def row_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    trPr.append(el)


def add_page_field(p, fmt=None):
    """Footer PAGE field; fmt in (None, 'arabic', 'ROMAN')."""
    run = p.add_run()
    r = run._r
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = ("PAGE \\* %s \\* MERGEFORMAT" % fmt) if fmt else "PAGE"
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "end")
    r.append(f1)
    r.append(it)
    r.append(f2)
    run.font.size = Pt(9)
    run.font.color.rgb = rgb(GRAY)


def set_pgnum(section, fmt=None, start=None):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    if fmt:
        pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


# ── Cover layout ports (design-system R1) ───────────────────────────────── #
BREAK_AFTER = set("，。、；：！？的与和及之在于为-_—–·/ \t")


def split_title_lines(title, chars_per_line):
    if len(title) <= chars_per_line:
        return [title]
    lines, remaining = [], title
    while len(remaining) > chars_per_line:
        brk = -1
        for i in range(chars_per_line, int(math.floor(chars_per_line * 0.6)) - 1, -1):
            if i < len(remaining) and remaining[i - 1] in BREAK_AFTER:
                brk = i
                break
        if brk == -1:
            limit = min(len(remaining), int(math.ceil(chars_per_line * 1.3)))
            for i in range(chars_per_line + 1, limit):
                if remaining[i - 1] in BREAK_AFTER:
                    brk = i
                    break
        if brk == -1:
            brk = chars_per_line
            prev_ch, next_ch = remaining[brk - 1], remaining[brk] if brk < len(remaining) else ""
            if (prev_ch and next_ch and prev_ch not in BREAK_AFTER
                    and next_ch not in BREAK_AFTER
                    and "\u4e00" <= prev_ch <= "\u9fff"
                    and "\u4e00" <= next_ch <= "\u9fff"):
                brk -= 1
        lines.append(remaining[:brk].strip())
        remaining = remaining[brk:].strip()
    if remaining:
        lines.append(remaining)
    if len(lines) > 1 and len(lines[-1]) <= 2:
        lines[-2] += lines.pop()
    return lines


def calc_title_layout(title, max_width, preferred=40, min_pt=24):
    title_pt, lines = preferred, None
    while title_pt >= min_pt:
        cpl = int(max_width / (title_pt * 20))
        if cpl < 2:
            title_pt -= 2
            continue
        lines = split_title_lines(title, cpl)
        if len(lines) <= 3:
            break
        title_pt -= 2
    if lines is None or len(lines) > 3:
        lines = split_title_lines(title, int(max_width / (min_pt * 20)))
        title_pt = min_pt
    return title_pt, lines


def calc_cover_spacing(n_lines, title_pt, has_subtitle, has_english, n_meta,
                       fixed=400, page_h=16838):
    safe = 1200
    usable = page_h - 0 - 0 - safe
    title_h = n_lines * (title_pt * 23 + 200)
    sub_h = (12 * 23 + 600) if has_subtitle else 0
    eng_h = (9 * 23 + 600) if has_english else 0
    meta_h = n_meta * (10 * 23 + 100)
    content = title_h + sub_h + eng_h + meta_h + fixed + 3 * 300
    remain = max(usable - content, 400)
    raw_top = int(remain * 0.45)
    raw_bot = int(remain * 0.45)
    bottom = max(raw_bot, 800)
    top = max(raw_top - max(0, 800 - raw_bot), 400)
    mid = max(remain - top - bottom, 0)
    return top, mid, bottom


# ── Document builders ───────────────────────────────────────────────────── #
def make_doc():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    st.font.size = Pt(12)
    st.font.color.rgb = rgb(BLACK)
    st.paragraph_format.line_spacing = 1.3
    st.paragraph_format.space_after = Pt(0)

    for lvl, (size, center) in {1: (16, True), 2: (15, False), 3: (14, False)}.items():
        hs = doc.styles["Heading %d" % lvl]
        hs.font.name = "Times New Roman"
        hs.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        hs.font.size = Pt(size)
        hs.font.bold = True
        hs.font.color.rgb = rgb(BLACK)
        hs.paragraph_format.alignment = (
            WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT)
        hs.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
        hs.paragraph_format.space_after = Pt(10 if lvl == 1 else 6)
        hs.paragraph_format.keep_with_next = True
        hs.paragraph_format.line_spacing = 1.3
    return doc


def body_p(doc, text, indent=True, size=12, bold=False, align=None,
           space_after=0, keep_next=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.3
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if keep_next:
        p.paragraph_format.keep_with_next = True
    set_run(p.add_run(), text, size=size, bold=bold)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph(style="Heading %d" % level)
    set_run(p.add_run(), text, cn="黑体", size={1: 16, 2: 15, 3: 14}[level],
            bold=True)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    set_run(p.add_run(), text, size=10.5)
    return p


def code_p(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_after = Pt(2)
    set_run(p.add_run(), text, cn="宋体", en="Courier New", size=9)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    set_run(p.add_run(), text)
    return p


def data_table(doc, headers, rows, widths_cm, caption_text=None):
    if caption_text:
        caption(doc, caption_text)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    total = sum(int(w * 567) for w in widths_cm)
    tblW.set(qn("w:w"), str(total))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    table_borders(t, color=PAL["table"]["innerLine"], sz=4)
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]
        cell.width = Cm(widths_cm[j])
        cell_shading(cell, PAL["table"]["headerBg"])
        cell_valign_top(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.3
        set_run(p.add_run(), h, cn="黑体", size=10.5, bold=True,
                color=PAL["table"]["headerText"])
    row_header(t.rows[0])
    for i, r in enumerate(rows):
        row_cant_split(t.rows[0])
        tr = t.rows[i + 1]
        row_cant_split(tr)
        for j, v in enumerate(r):
            cell = tr.cells[j]
            cell.width = Cm(widths_cm[j])
            cell_valign_top(cell)
            if i % 2 == 1:
                cell_shading(cell, PAL["table"]["surface"])
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.3
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            set_run(p.add_run(), str(v), size=10.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def picture(doc, rel_path, width_cm, caption_text):
    path = os.path.join(MEDIA, rel_path)
    if not os.path.exists(path):
        return
    size = png_size(path)
    if size is None:
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(path, width=Cm(width_cm))
    caption(doc, caption_text)


# ── Cover (R1, MC-1) ────────────────────────────────────────────────────── #
def build_cover(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(0)
    sec.bottom_margin = Cm(0)
    sec.left_margin = Cm(0)
    sec.right_margin = Cm(0)
    sec.footer.is_linked_to_previous = False

    title = "双臂手术针交接仿真研究 实验进展记录"
    pad_l, pad_r = 1200, 800
    avail = 11906 - pad_l - pad_r - 300
    title_pt, title_lines = calc_title_layout(title, avail)
    title_size = title_pt * 2
    n_meta = 3
    top, mid, bottom = calc_cover_spacing(
        len(title_lines), title_pt, True, True, n_meta)
    P = PAL["cover"]

    children = []
    t = doc.add_table(rows=1, cols=1)
    t.autofit = False
    table_borders_none(t)
    tblPr = t._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "11906")
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    row = t.rows[0]
    row.height = Cm(29.7)
    row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY
    row_cant_split(row)
    cell = row.cells[0]
    cell.width = Cm(21.0)
    cell_shading(cell, PAL["bg"])
    cell_valign_top(cell)

    # 1. top whitespace
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(top / 20)

    def cell_p(**kw):
        p = cell.add_paragraph()
        p.paragraph_format.line_spacing = 1.3
        if "before" in kw:
            p.paragraph_format.space_before = Pt(kw["before"] / 20)
        if "after" in kw:
            p.paragraph_format.space_after = Pt(kw["after"] / 20)
        if "line_at_least" in kw:
            p.paragraph_format.line_spacing_rule = 3  # AT_LEAST
            p.paragraph_format.line_spacing = Pt(kw["line_at_least"] / 20)
        if kw.get("indent_l"):
            p.paragraph_format.left_indent = Pt(kw["indent_l"] / 20)
        if kw.get("indent_r"):
            p.paragraph_format.right_indent = Pt(kw["indent_r"] / 20)
        if kw.get("border"):
            para_border(p, kw["border"])
        return p

    # 2. english label with accent bottom border
    p = cell_p(indent_l=pad_l, indent_r=pad_r, after=500,
               border={"bottom": {"val": "single", "sz": 6,
                                  "color": PAL["accent"], "space": 8}})
    set_run(p.add_run(), "BIMANUAL SUTURE NEEDLE HANDOVER  ·  EXPERIMENT LOG",
            cn="黑体", en="Calibri", size=9, color=PAL["accent"], spacing=40)

    # 3. title lines
    for i, line in enumerate(title_lines):
        p = cell_p(indent_l=pad_l,
                   after=100 if i < len(title_lines) - 1 else 300,
                   line_at_least=math.ceil(title_pt * 23))
        set_run(p.add_run(), line, cn="黑体", en="Arial", size=title_pt,
                bold=True, color=P["titleColor"])

    # 4. subtitle
    p = cell_p(indent_l=pad_l, after=800)
    set_run(p.add_run(), "从脚本状态机到强化学习增强：八个实验阶段的完整记录",
            cn="Microsoft YaHei", en="Arial", size=12, color=P["subtitleColor"])

    # 5. meta lines with left accent border
    metas = [
        "项目：大研项目「基于 robosuite 的双臂手术针交接与缝合仿真研究」",
        "时间范围：2026 年 10 月 — 2026 年 11 月 26 日",
        "平台：robosuite 1.5.2 · MuJoCo · Python 3.11 · ROS 2 Humble · RTX 4090",
    ]
    for m in metas:
        p = cell_p(indent_l=pad_l + 200, after=80,
                   border={"left": {"val": "single", "sz": 8,
                                    "color": PAL["accent"], "space": 12}})
        set_run(p.add_run(), m, cn="Microsoft YaHei", en="Arial", size=12,
                color=P["metaColor"])

    # 6. bottom whitespace
    p = cell_p(before=bottom)

    # 7. footer with top accent separator
    p = cell_p(indent_l=pad_l, indent_r=pad_r, before=200,
               border={"top": {"val": "single", "sz": 2,
                               "color": PAL["accent"], "space": 8}})
    r1 = p.add_run()
    set_run(r1, "实验进展记录", cn="宋体", en="Arial", size=8,
            color=P["footerColor"])
    r2 = p.add_run()
    set_run(r2, " " * 40 + "2026-11-26", cn="宋体", en="Arial", size=8,
            color=P["footerColor"])
    return doc


def fix_cover_section(doc):
    """End the cover section inside the wrapper cell (R1 blank-page fix).

    The cover section's section-break paragraph trails the full-page-height
    table and overflows onto a blank page 2.  Move its sectPr into the last
    paragraph inside the wrapper cell and delete the break paragraph and the
    template's leading empty paragraph, so the section ends exactly at the
    table.
    """
    body = doc.element.body
    # The cover section break = first w:p that carries a w:sectPr.
    holder = None
    for p in body.findall(qn("w:p")):
        if p.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None:
            holder = p
            break
    if holder is None:
        return
    sectPr = holder.find(qn("w:pPr") + "/" + qn("w:sectPr"))
    # Last paragraph inside the cover wrapper cell (the footer line).
    tbl = body.find(qn("w:tbl"))
    tc = tbl.find(qn("w:tr") + "/" + qn("w:tc"))
    cell_paras = tc.findall(qn("w:p"))
    footer_p = cell_paras[-1]
    footer_p.get_or_add_pPr().append(sectPr)
    body.remove(holder)
    # Remove leading empty paragraph(s) before the table (template residue).
    for p in list(body.findall(qn("w:p"))):
        if p.find(qn("w:tbl")) is not None:
            break
        if not p.findall(qn("w:r")):
            body.remove(p)
        else:
            break


# ── TOC + body sections ─────────────────────────────────────────────────── #
def build_toc_section(doc):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)
    sec.footer.is_linked_to_previous = False
    set_pgnum(sec, fmt="upperRoman", start=1)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(fp, fmt="ROMAN")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    set_run(p.add_run(), "目  录", cn="黑体", size=16, bold=True)

    # TOC field
    p = doc.add_paragraph()
    r = p.add_run()
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = 'TOC \\o "1-2" \\h \\z \\u'
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "separate")
    t_el = OxmlElement("w:t")
    t_el.text = "（目录占位——请在 Word 中右键 → 更新域）"
    f3 = OxmlElement("w:fldChar")
    f3.set(qn("w:fldCharType"), "end")
    r._r.append(f1)
    r._r.append(it)
    r._r.append(f2)
    r._r.append(t_el)
    r._r.append(f3)

    # TOC refresh hint + PageBreak (mandatory: body content must not share
    # the TOC page; the break rides on the hint paragraph)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    set_run(p.add_run(), "提示：打开文档后右键目录 →「更新域」→「更新整个目录」，"
                         "即可刷新章节页码。", size=9, italic=True, color=GRAY)
    p.add_run().add_break(WD_BREAK.PAGE)


def build_body_section(doc):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)
    sec.footer.is_linked_to_previous = False
    set_pgnum(sec, fmt="decimal", start=1)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(fp, fmt="arabic")


# ── Content ─────────────────────────────────────────────────────────────── #
def build_content(doc):
    # 1 摘要 ----------------------------------------------------------------
    heading(doc, "1  摘要", 1)
    body_p(doc, "本报告完整记录「基于 robosuite 的双臂手术针交接与缝合仿真研究」项目"
                "自 2026 年 10 月启动至 2026 年 11 月 26 日的全部实验进展。项目目标是"
                "在 robosuite / MuJoCo 仿真平台中实现两台 Franka Panda 机械臂对真实尺寸"
                "弧形缝合针的交接，并逐步引入学习型策略替代手工脚本。")
    body_p(doc, "实验按八个阶段推进：从双臂交接基线场景与脚本状态机起步，解决布局"
                "与物理仿真问题后，实现了真实尺寸 24 mm / 0.30 mm 缝合针的零接触、零穿模"
                "交接（5/5 成功）；随后完整复现了 Chiu et al.（ICRA 2021）的 DDPG+BC 快速"
                "重抓取规划器（运动学层 96%–97%，5M 更新规模 99.3%）；尝试 14 维双臂物理"
                "策略（负结果，BC 闭环 0%）；引入 dVRK 风格 ForceP2 手术钳末端（4/4 成功）；"
                "并将 RL 用于接收臂最后 10 cm 的接近/对准，物理场景 8/8 成功。")
    body_p(doc, "2026 年 11 月 26 日完成两项收尾工作：其一，建立完整的消融实验体系"
                "（运动学层 10 个配置 + 物理部署层 5 个单变量消融，配套一键训练/评测/"
                "汇总脚本），核心结论是 6 维目标误差状态在物理部署上显著优于论文原始的 "
                "21 维绝对状态（物理 8 seeds 8/8 对 3/8）；其二，对全部代码入口做了可运行"
                "性审计：13 项冒烟验证全部通过，修复 1 处 14 维 BC 管线与新版 demo 的参数"
                "接口断裂，清理了过期调试产物，并据此更新了 README 中已过时的实验结论。")

    # 2 背景 ----------------------------------------------------------------
    heading(doc, "2  项目背景与目标", 1)
    body_p(doc, "机器人辅助手术中，缝合针的双手交接（bimanual needle handover）要求"
                "持针臂把针递给接针臂，且交接后针的姿态必须可直接用于后续缝合。项目依据"
                "三篇文献定义交接成功的姿态约束，并将其编码为环境中可量化的奖励项与评测"
                "门槛。")
    data_table(doc,
               ["文献", "交接姿态要求", "落地为"],
               [["HOUSTON（Wilcox et al., ICRA 2022）",
                 "交接前针面平放，圆弧平面平行桌面，针尖指向接针臂",
                 "flat（针面平整度）与 aim（针尖朝向）偏差项"],
                ["Chiu et al.（ICRA 2021）",
                 "接收端从线尾（钝端）起约 1/3 针长处握持",
                 "grasp（握持位置，距针尾 1/3）偏差项"],
                ["SutureBot（Haworth et al., 2025）",
                 "交接时两夹爪分列针的两端，针尖一侧朝接收方",
                 "交接阶段两臂握点分离与朝向设计"]],
               [4.2, 5.4, 5.0], "表 1  三篇文献的交接姿态约束及落地方式")
    body_p(doc, "项目目标分三层递进：第一层，在完整刚体物理仿真中把交接动作真正做出来，"
                "达到「真实尺寸 + 1/3 握姿 + 零接触零穿模」；第二层，复现并消化论文的"
                "强化学习方法，理解其状态、动作、奖励与专家示教设计；第三层，把学习型策略"
                "部署回物理仿真并建立消融实验体系，回答「哪些设计选择真正起作用」。")

    # 3 环境 ----------------------------------------------------------------
    heading(doc, "3  实验环境与代码架构", 1)
    body_p(doc, "实验在 Ubuntu 22.04 + RTX 4090（无头 EGL 渲染）上完成。仿真基于 "
                "robosuite 1.5.2 / MuJoCo；强化学习代码为 PyTorch 实现，训练可在纯 CPU "
                "完成（ForceP2 对准策略约 3.5 分钟）；论文规模（5M 次更新）训练使用 "
                "CUDA graph 加速（约 0.8 ms/更新）。ROS 2 Humble 采用官方二进制 tarball "
                "免 root 部署，面向后续实机迁移。工作区未纳入 git 版本控制（期中检查"
                "遗留问题，尚未解决）。")
    data_table(doc,
               ["目录", "用途", "关键入口"],
               [["robosuite-master/", "robosuite 1.5.2 源码 + 弧形针环境与全部 demo",
                 "robosuite/demos/demo_curved_needle_handover_real.py"],
                ["rl_repro/", "论文 RL 复现 + ForceP2 对准策略 + 消融脚本",
                 "train_forcep_align.py / run_ablations.sh"],
                ["demo/", "运行脚本、探针诊断、14 维 BC 尝试、录像与截图",
                 "run_curved_needle.sh / rl_real/"],
                ["scripts/", "资产构建工具（ForceP2 USD→MJCF）与本文档生成脚本",
                 "build_forcep2_gripper.py"],
                ["ros2_ws/ + ros2_humble/", "ROS 2 Humble 双臂平台（实机迁移预留）",
                 "setup_ros2.sh / handover_node.py"],
                ["docker/", "早期 Franka 交接的容器化方案（现以本机运行替代）",
                 "docker-compose.yml"],
                ["out/ + demo/media/", "全部实验录像、逐 seed 日志与截图",
                 "out/phys_abl_*/seed*.log"],
                ["论文/ + 各 .md 报告", "参考文献 PDF 与分主题实验记录文档",
                 "README.md / RL_ForceP2_对比.md"]],
               [3.0, 6.0, 5.6], "表 2  工作区目录架构")
    body_p(doc, "Python 环境共三套：.venv（Python 3.11，robosuite 主环境）、"
                ".venv_rl_gpu（GPU 版 PyTorch，论文规模训练）、robosuite_env（Python "
                "3.10，供 ROS 2 工作区复用 robosuite 库）。2026 年 11 月 26 日审计确认："
                "主 README 与全部实验命令已统一指向 .venv，期中检查报告指出的「仓库与"
                "本机运行库不一致」问题已解决。")

    # 4 分阶段 --------------------------------------------------------------
    heading(doc, "4  分阶段实验记录", 1)
    body_p(doc, "以下按时间顺序记录八个阶段的目标、主要工作、量化结果与关键产物。"
                "所有成功率与误差数字均来自对应阶段的评测日志与对比文档，可直接复现。")

    heading(doc, "4.1  阶段一：场景搭建与脚本化交接基线（10 月上旬）", 2)
    body_p(doc, "目标：在 robosuite 的 TwoArmHandover 任务上打通双臂交接流程，并把"
                "被交接对象替换为弧形手术针。完成了三件事：其一，在原有锤子交接任务上"
                "跑通「0 号臂抓起 → 递给 1 号臂 → 松手 → 1 号臂独立持住」的完整流程；"
                "其二，新增 TwoArmCurvedNeedleHandover 环境，支持 1/4、3/8、1/2、5/8 等"
                "多种弯曲度的针，尺寸由曲率自动推导，并实现 10 阶段确定性脚本策略"
                "（approach → descend → close → lift → present → approach1 → align1 → "
                "close1 → release → lift1）；其三，制作 1.5 倍放大场景便于录像，并完成"
                "域随机化演示（颜色、相机、动力学参数）与针形曲率对比图。")
    body_p(doc, "阶段成果：默认（smooth 不交叉）配置 seed 0–3 全部成功，reward 约 "
                "1.23，机器人间接触 0 次，接收端握点 0.82；两臂相对的对置（opposed）布局"
                "被确定为唯一可行布局，平行（parallel）布局成功率接近零。")
    picture(doc, "handover_2_both_grasp.png", 9.5,
            "图 1  双臂交接基线：0 号臂（左）与 1 号臂（右）同时持住物体")

    heading(doc, "4.2  阶段二：布局实验与期中检查（10 月中旬）", 2)
    body_p(doc, "目标：定位并解决平行布局的失败根源，形成项目期中检查报告。期中检查"
                "（2026-10-12）复跑结果：对置布局 + 缝合姿态约束 8 次成功 4 次；平行布局"
                "8 次成功 0 次。期间定位并解决了四个关键技术问题：")
    bullet(doc, "双臂布局矛盾：平行布局下两臂要么基座过近导致腕部几何重叠，要么够不到"
                "共同交接点，属结构性退化布局，只能作为对照。")
    bullet(doc, "「针逃走」怪象：平行布局中针被接近即无接触地漂走，根因是两臂连杆"
                "持续互撞把持针臂推开 138 mm 却仍报告握持有效；通过关闭臂间连杆互撞解决，"
                "持针臂位姿误差从 138 mm 降到 0.3 mm。")
    bullet(doc, "真实针太细（线径 0.2–1.3 mm）无法被宽指垫夹住，且握持判定会误报；"
                "先以放大针（线径 7 mm、弦长 10 cm）+ 双托柱支架过渡。")
    bullet(doc, "把三篇文献的缝合姿态要求编码为可量化偏差项纳入奖励，并作为评测门槛"
                "（suture_ready）。")
    body_p(doc, "阶段产物：期中检查报告（robosuite-master/期中检查报告.md），明确"
                "列出 7 项问题与下一阶段计划，其中「成功率不稳定」「脚本策略无学习能力」"
                "「仿真到实机未打通」三项成为后续阶段的工作主线。")

    heading(doc, "4.3  阶段三：真实尺寸手术针交接（10 月下旬）", 2)
    body_p(doc, "目标：把针缩回真实尺寸（3/8 圆、弦长 24 mm、线径 0.30 mm、约 4 mg），"
                "并同时满足「1/3 握姿 + 不穿模 + 零接触」。此前结论认为该组合不可行，"
                "本阶段通过六项工程改进推翻了这一结论：")
    bullet(doc, "支架随针缩放并加高（±4.8 mm、20 mm），两端悬空，指垫不撞桌面。")
    bullet(doc, "接触刚度按毫米尺度重调（solref=(0.002,1.0)、夹持力 5 N），解决"
                "0.3 mm 针被夹爪「闭过头」陷入指垫的问题。")
    bullet(doc, "给出臂斜握后回正：抓取时腕部偏航到针的法向，抬起时回正顶置姿态。")
    bullet(doc, "接收臂 45° 倾斜侧入：两个握点仅相距 7–9 mm，顶置双手必然重叠；"
                "侧向进入后双手/双臂接触 0 步。")
    bullet(doc, "实时对针：4 mg 的针在支架上漂移 1–3 mm，两臂闭合全程跟踪针的实测位姿。")
    bullet(doc, "细指视觉：仅替换指体网格（碰撞指垫不变），可见几何最小间隙从"
                "−12.7 mm（穿模）变为 0.41 mm。")
    body_p(doc, "阶段成果：真实尺寸针 5/5 成功，reward 约 1.27，flat/aim/grasp 偏差"
                "0.00–0.02 / 0.00–0.02 / 0.05–0.10，接收端握点距针尾 0.38–0.43（目标 "
                "1/3），机器人间接触 0 步、针与机器人非指垫接触 0 步、针与桌面穿模 "
                "0.000 mm。代价是接收端相对位姿为 6.36 mm / 65.03°，不满足论文顶置姿态"
                "的 1 mm / 5° 理想值（要同时满足需更换更细的 needle driver 器械）。")
    data_table(doc,
               ["模式", "行为", "结果"],
               [["默认 smooth", "给出臂握针尾侧、接收臂握针尖侧，不交叉",
                 "成功、0 接触、无穿模；握点约 0.81，suture_ready=False"],
                ["paper-grasp", "接收端瞄 1/3，但不交叉让位失效",
                 "成功、无穿模；握点 0.92，有接触/滑移"],
                ["allow-hand-clip", "论文 1/3 握姿，关闭腕/掌碰撞",
                 "成功、握点 0.29、ready=True；两手壳体视觉重叠"]],
               [3.0, 5.4, 6.2], "表 3  放大针场景三种交接模式的取舍")
    picture(doc, "curved_needle_real_handover_sheet.png", 10.5,
            "图 2  真实尺寸 24 mm 缝合针双臂交接过程（45° 侧向接收臂）")

    heading(doc, "4.4  阶段四：RL 论文复现与专家规划器（10 月底—11 月初）", 2)
    body_p(doc, "目标：从零复现 Chiu et al.（ICRA 2021）「用强化学习做双臂手术针"
                "重抓取的快速运动规划」。论文未公开代码，本阶段按论文定义重建了 21 维"
                "ego-centric 状态（针在持针臂 EE / 接针臂在持针臂 EE / 针在接针臂 EE，"
                "各为位置 + 四元数）、6 自由度相对位姿动作（每步 2 mm / 10°）、稀疏奖励"
                "（碰撞 −1、成功 +1、其余 −0.02）、3×512 MLP 的 DDPG + Behavior Cloning，"
                "以及反向 BIT* 专家示教。")
    body_p(doc, "中等规模（1 万次更新，CPU 约 8 分钟）复现结果：DDPG+BC 成功率 96%、"
                "位置残差 0.67 mm、姿态残差 1.08°、单步推理 0.13 ms；纯 BC（5k 示教）"
                "94%，纯 BC（1k 示教）仅 60%，随机策略 0%，专家规划器 100%（每步 18 ms）。"
                "论文原始规模（9900 条 demo、500 万次更新，RTX 4090 + CUDA graph）完整"
                "跑完：best checkpoint 成功率 99.3%、残差 0.42 mm / 0.38°。本复现发现"
                "论文精确超参在无 Q-clip 时会发散，加入 target Q 裁剪至 [−1, 1] 后全程"
                "稳定（该偏差已在 rl_repro/README.md 中如实记录）。")
    data_table(doc,
               ["方法", "成功率", "位置残差", "姿态残差", "碰撞回合", "单步"],
               [["DDPG+BC（RL + BC）", "96.0%", "0.67 mm", "1.08°", "4", "0.134 ms"],
                ["BC-only（5k 示教）", "94.0%", "1.34 mm", "2.58°", "5", "0.142 ms"],
                ["BC-only（1k 示教）", "60.0%", "1.66 mm", "1.19°", "39", "0.141 ms"],
                ["随机策略", "0.0%", "14.72 mm", "55.52°", "66", "—"],
                ["专家 RRT-Connect", "100%", "—", "—", "0", "18.4 ms（规划）"]],
               [3.6, 1.9, 2.0, 2.0, 1.8, 3.0],
               "表 4  论文复现的统一对照（100 个随机初始位姿，≤1 mm 且 ≤5° 判据）")
    body_p(doc, "随后把专家规划器换成论文的 OMPL 反向 BIT* + 路径简化（9900 条 demo、"
                "5M 更新）：best 94.7%、残差 0.75 mm / 1.07°，专家规划 96.3%（576 ms/"
                "条）。诚实结论：在本次复现的算力与配方下，96%–99% 的成功率主要来自 "
                "BC 暖启动，DDPG 微调改善了残差、路径与碰撞回合，但未显著超过 BC 先验。"
                "此外把 RL 轨迹 retarget 到 robosuite 双臂物理场景（rl_replay_two_arm.py），"
                "得到 success=True、reward 1.272、零接触零穿模，验证了「运动学层规划 + "
                "物理层伺服」的两级架构。")
    picture(doc, "paper_scale_final_handover_sheet.png", 10.5,
            "图 3  论文规模（5M 更新）策略的换手过程（左 RL / 右纯 BC 对照）")

    heading(doc, "4.5  阶段五：14 维双臂物理策略尝试（负结果，11 月上旬）", 2)
    body_p(doc, "目标：在 robosuite 14 维动作（每臂 6 位姿增量 + 1 夹爪）的真实尺寸"
                "针场景中，用脚本专家示教 + 行为克隆学习双臂策略，作为 RL 迁入物理场景"
                "的第一步。采集 83 条干净示教（52,409 步）与 52 条 DAgger 式噪声示教，"
                "训练 59 维状态 → 14 维动作的 MLP。")
    data_table(doc,
               ["方法", "成功率", "平均步数", "suture_ready", "机器人间接触步数"],
               [["脚本专家", "80%", "592.7", "60%", "9.9"],
                ["BC（干净 83 条）", "0%", "1200（上限）", "0%", "224.9"],
                ["BC + 步数相位", "0%", "1200（上限）", "0%", "266.4"],
                ["BC + 噪声示教（135 条）", "0%", "1200（上限）", "0%", "85.0"]],
               [4.6, 1.9, 1.9, 2.2, 3.4],
               "表 5  14 维双臂 BC 尝试结果（seed 1000–1009，脚本专家同组 80%）")
    body_p(doc, "负结果诊断：验证 MSE 低至 0.003–0.005，但闭环成功率 0%。策略闭环中"
                "下降多走约 1 cm、闭爪晚约 30 步，夹爪在针下方闭合导致 hold0 恒为 False。"
                "本质是典型的协变量偏移 + 隐相位问题：脚本专家是分阶段状态机，纯 "
                "state → action 的 MLP 无法推断当前阶段。文档给出了四条出路（相位条件"
                "策略、DAgger、循环策略、DDPG+BC 微调）。本阶段的正确决策是及时止损："
                "把 RL 力量集中回论文的 6 自由度运动学模型，物理场景交给脚本 + 后续的"
                "「RL 只学接近/对准」混合方案。")

    heading(doc, "4.6  阶段六：ForceP2 手术钳末端（11 月中旬）", 2)
    body_p(doc, "目标：把 Panda 整只手换成 dVRK 风格的 ForceP2 手术钳，使仿真与"
                "Isaac Lab / TacEx 的真实手术器械资产一致。工作包括：从同一份 USD 资产生成"
                "MuJoCo 网格与 MJCF（scripts/build_forcep2_gripper.py，dof=1，杆/腕固定、"
                "仅两钳口可动）；双臂放到 y=±1.0 并抬升底座 0.45 m（0.60 m 长杆需要腕部"
                "空间）；钳口专用薄垫（10×0.27×12 mm）；针对 0.3 mm 针加入 MuJoCo weld "
                "等式约束夹持锁（钳口闭合 + eef 距针心 <15 mm 时锁定针在工具系下的位姿，"
                "张开时释放），解决平面钳垫夹不住 4 mg 细针的问题。")
    body_p(doc, "阶段成果：双臂 ForceP2 完整交接 4/4 成功（seed 0–3，698–875 步），"
                "reward 1.26–1.27，最终提针高度 0.260 m；混合模式（Panda 给出 + ForceP2 "
                "接收）1/1 成功；stock Panda 路径回归不受影响。与 stock Panda 的 8-seed "
                "对照表明：长杆惯量/柔性与更小钳口使 ForceP2 对准误差更大（3.97 mm 对 "
                "1.43 mm）、总步数更多（730 对 641），但成功率不变（8/8 对 8/8）。")
    picture(doc, "forceps_handover_wide_seed0.png", 10.5,
            "图 4  双臂 ForceP2 手术钳交接（广角：长杆、转接板与抬升基座）")

    heading(doc, "4.7  阶段七：RL 学「接近/对准」（11 月中下旬）", 2)
    body_p(doc, "目标：只把接收臂最后 10 cm 的 approach/align 交给强化学习，其余阶段"
                "（抓取、present、钳口闭合、释放、提起）保留脚本，兼顾物理闭环与学习"
                "能力。训练沿用论文的 6 自由度相对动作 + DDPG+BC，几何用真实场景；两个"
                "关键改动：状态从论文 21 维绝对量改为 6 维目标误差（位置误差 + 旋转矢量，"
                "在给出臂坐标系下），物理部署时增加 30 mm lookahead（OSC 对 2 mm 小目标"
                "有死区）、动作低通（0.6/0.4）、目标每步最多变 4 mm / 4°、RL 段底层速度"
                "×0.7 等伺服护栏。")
    data_table(doc,
               ["指标", "无 RL（纯脚本）", "有 RL（DDPG+BC）"],
               [["端到端成功（seed 0–7）", "8/8", "8/8"],
                ["对准位置误差（mean）", "3.97 mm", "3.35 mm"],
                ["对准姿态误差（mean）", "0.09°", "2.23°"],
                ["对准完成（全局步，mean）", "590.4", "570.6"],
                ["总步数（mean）", "730.4", "710.6"],
                ["reward（mean）", "1.263", "1.201"],
                ["策略推理", "—", "约 0.1 ms/步（CPU）"]],
               [4.6, 4.4, 4.6],
               "表 6  有 RL / 无 RL 物理对比（同一 10 cm 起始、同一成功判据）")
    body_p(doc, "解读：RL 把对准位置误差从 3.97 mm 降到 3.35 mm、总步数省约 20 步，"
                "并消除了脚本对准的长尾（seed 2 爬行到 10.3 s 的情况不再出现）；RL 的"
                "姿态误差反而更大（2.2° 对 0.1°），因为策略在 4 mm / 6° 就交给脚本闭合，"
                "两者都在 5° 成功容差内。运动学层（100 seeds）DDPG+BC 97%、BC-only "
                "95%。至此「脚本状态机 + RL 对准」的混合方案在物理场景达到 8/8。")

    heading(doc, "4.8  阶段八：消融实验体系与文档修正（2026-11-26）", 2)
    body_p(doc, "目标：为方法的关键设计选择建立可一键运行的消融实验体系，回答"
                "「哪些成分真正起作用」。设计了 A 组（运动学层，10 个配置）与 B 组"
                "（物理部署层，5 个单变量）消融，并交付三个工具：")
    bullet(doc, "run_ablations.sh：10 配置 × 3 训练 seed 的训练 sweep，断点续跑，"
                "统一评测后自动汇总出均值±标准差的 CSV / Markdown 表。")
    bullet(doc, "eval_forcep_ckpt.py：任何 checkpoint 在同一组 100 个 eval seeds "
                "（1000–1099）上按统一协议复评。")
    bullet(doc, "run_abl_physical.sh：给定策略跑物理场景 seed 0–7 的批量评测，逐 seed "
                "留存日志。")
    body_p(doc, "已完成的第一个消融（A1 + B6，状态表示）同时覆盖运动学与物理两层："
                "运动学层 err6 与 ego21 都能到 100%（残差 0.62 mm / 0.02° 对 0.70 mm / "
                "1.33°），但 ego21 的 BC-only 只有 84%（err6 为 100%），说明 21 维绝对"
                "状态更依赖 DDPG 微调——与论文「mixed exploration 把 71% 提到 97%」的"
                "叙事一致；物理 8 seeds 中 err6 8/8 且全部在严格阈值内完成（2.8–3.9 mm / "
                "0.2–3.7°），ego21 仅 3/8（成功的三次全走 stall 兜底），失败的 5 次在 "
                "140 步上限仍未收敛（最差 29 mm / 34°），且漂移中把针顶到非指垫接触"
                "（最多 499 步、1.34 mm）。")
    data_table(doc,
               ["指标", "err6（6 维误差状态）", "ego21（论文 21 维状态）"],
               [["运动学 100 seeds 成功率", "100%", "100%（BC-only 仅 84%）"],
                ["运动学残差（pos/rot）", "0.62 mm / 0.02°", "0.70 mm / 1.33°"],
                ["物理 8 seeds 端到端成功", "8/8", "3/8"],
                ["物理对准完成方式", "全部命中严格阈值（≤4 mm / 6°）", "3 次全走 stall 兜底"],
                ["物理对准误差（range）", "2.8–3.9 mm / 0.2–3.7°", "4.7–29.3 mm / 3.3–34.4°"],
                ["失败时非指垫接触", "0 步", "最多 499 步 / 1.34 mm"]],
               [4.6, 4.6, 4.6],
               "表 7  状态表示消融（A1 + B6）完整对比")
    body_p(doc, "依据该结果修正了三处文档中「21 维状态物理部署会跑飞 1 m」的旧结论："
                "在加入目标步长上限 / 低通 / lookahead 护栏后，「跑飞」不再复现，表现为"
                "「不收敛 + 漂移 + 非指垫接触」；6 维误差状态是物理部署可靠性的关键设计"
                "这一论断不变，且现在有了完整消融证据支撑。")

    # 5 汇总 ------------------------------------------------------------------
    heading(doc, "5  跨阶段关键结果汇总", 1)
    body_p(doc, "下表汇总各阶段最终达到的性能口径。注意各行的求解层次与成功判据不同，"
                "不能直接横比成功率；口径说明见右列。")
    data_table(doc,
               ["阶段 / 方法", "成功率", "关键指标", "口径说明"],
               [["阶段一·放大针脚本（smooth）", "4/4（seed 0–3）", "reward≈1.23，0 接触",
                 "完整物理，几何交接"],
                ["阶段二·期中检查（opposed + 姿态约束）", "4/8", "失败均为松手瞬间滑针",
                 "完整物理 + 缝合姿态门槛"],
                ["阶段三·真实尺寸 24 mm 针", "5/5", "flat/aim/grasp 全部达标，0 接触 0 穿模",
                 "完整物理 + 缝合姿态"],
                ["阶段四·RL 复现（运动学）", "96%（5M 规模 99.3%）", "0.67 mm / 1.08°",
                 "运动学规划，≤1 mm 且 ≤5°"],
                ["阶段五·14 维双臂 BC", "0%（负结果）", "脚本专家同组 80%",
                 "完整物理 + 缝合姿态"],
                ["阶段六·ForceP2 手术钳", "4/4（seed 0–3）", "reward 1.26–1.27",
                 "完整物理，几何交接"],
                ["阶段七·ForceP2 + RL 对准", "8/8（seed 0–7）", "3.35 mm / 570.6 步",
                 "完整物理，几何交接"],
                ["阶段八·err6 消融（物理）", "8/8", "全部命中严格阈值",
                 "完整物理，几何交接"],
                ["阶段八·ego21 消融（物理）", "3/8", "全走 stall 兜底，失败时漂移",
                 "完整物理，几何交接"]],
               [4.4, 2.0, 5.0, 3.6], "表 8  跨阶段结果汇总")

    # 6 复现手册 ----------------------------------------------------------------
    heading(doc, "6  复现手册", 1)
    body_p(doc, "以下命令均在工作区根目录执行（PY=.venv/bin/python）。2026-11-26 审计"
                "已逐条验证，全部可运行。")
    heading(doc, "6.1  真实尺寸针脚本交接", 2)
    code_p(doc, "./demo/run_curved_needle.sh --real --headless --seed 0")
    heading(doc, "6.2  ForceP2 手术钳交接（脚本 / RL 对准）", 2)
    code_p(doc, "./demo/run_curved_needle.sh --real --headless --forceps --seed 0 \\")
    code_p(doc, "    --align-back 0.10            # 无 RL 对照（同一 10 cm 起始）")
    code_p(doc, "./demo/run_curved_needle.sh --real --headless --forceps --seed 0 \\")
    code_p(doc, "    --rl-align                  # RL 学最后 10 cm 接近/对准")
    heading(doc, "6.3  论文 RL 复现", 2)
    code_p(doc, "cd rl_repro")
    code_p(doc, "../.venv/bin/python train.py --epochs 30 --iters 5 --episodes 3 \\")
    code_p(doc, "    --updates 100 --prefill-demos 1500 --test-episodes 100 \\")
    code_p(doc, "    --eval-every 2 --bc-pretrain-steps 10000 --bc-pretrain-lr 2e-3 \\")
    code_p(doc, "    --bc-coef 0.05 --out runs/fast2   # 约 8–10 分钟（CPU）")
    code_p(doc, "../.venv/bin/python eval_compare.py   # 有 RL / 无 RL 统一对照表")
    heading(doc, "6.4  ForceP2 对准策略训练与消融", 2)
    code_p(doc, "cd rl_repro && ../.venv/bin/python train_forcep_align.py \\")
    code_p(doc, "    --demos 2000 --bc-steps 20000 --epochs 8 --episodes 10 \\")
    code_p(doc, "    --updates 100 --eval-every 4 --eval-seeds 100 --bc-coef 50 \\")
    code_p(doc, "    --q-coef 0.05 --actor-lr 1e-5 --noise 0.01 --out runs/forcep_align_s6")
    code_p(doc, "./run_ablations.sh              # A 组消融 sweep（约 1.5–2 h，断点续跑）")
    code_p(doc, "./run_abl_physical.sh runs/abl_base_seed0/best.pt 0 1 2 3 4 5 6 7")
    heading(doc, "6.5  14 维双臂 BC 尝试（负结果复现）", 2)
    code_p(doc, ".venv/bin/python demo/rl_real/train_bc.py --demos demo/rl_real/demos.npz \\")
    code_p(doc, "    demo/rl_real/demos_noisy.npz --epochs 30 --hidden 256 \\")
    code_p(doc, "    --eval-seeds 10 --out demo/rl_real/bc_policy.pt")

    # 7 结论 ------------------------------------------------------------------
    heading(doc, "7  结论与后续工作", 1)
    body_p(doc, "八个阶段的实验形成了四个有消融证据支撑的结论：第一，真实尺寸缝合针的"
                "双臂交接可以在完整刚体物理仿真中稳定完成（5/5），关键工程手段是 45° 侧向"
                "接收臂、毫米尺度接触刚度与实时对针；第二，论文的 DDPG+BC 快速规划器可在"
                "本地完整复现（运动学 96%–99.3%），其价值在于 0.13 ms/步的推理速度"
                "（专家规划 18–576 ms）；第三，「脚本状态机 + RL 只学接近/对准」的混合方案"
                "是当前物理场景的最优解（8/8，位置误差 3.35 mm）；第四，状态表示是物理"
                "部署的关键设计变量——6 维目标误差 8/8 且全部命中严格阈值，论文 21 维"
                "绝对状态仅 3/8 且失败时伴随漂移与非指垫接触。")
    body_p(doc, "后续工作按优先级排列：其一，跑完 A 组消融剩余 8 个配置 × 3 seeds"
                "（run_ablations.sh 一键完成，约 1.5–2 小时），补齐奖励设计、BC 系数、"
                "示教数量、域随机化的对比数据；其二，完成 B1–B5 部署层消融（lookahead、"
                "低通、步长上限、底层速度、交接阈值，各改一行常量后重跑物理循环），"
                "量化每个伺服护栏的贡献；其三，工作区仍未纳入 git 版本控制，建议尽快"
                "初始化仓库并提交实验记录；其四，若继续推进 14 维双臂学习，按负结果"
                "文档的四条出路从「相位条件策略」入手。")

    # 8 附录 ------------------------------------------------------------------
    heading(doc, "8  附录：2026-11-26 可运行性审计记录", 1)
    heading(doc, "8.1  验证清单（13 项全部通过）", 2)
    data_table(doc,
               ["验证项", "结果"],
               [["大场景弧形针 demo（seed 0）", "1/1 SUCCESS，reward 1.232"],
                ["真实尺寸针 demo（seed 0）", "1/1 SUCCESS，0 接触 0 穿模"],
                ["ForceP2 脚本交接（seed 0）", "1/1 SUCCESS"],
                ["ForceP2 + RL 对准（err6，seed 0–7）", "8/8 SUCCESS"],
                ["ForceP2 + RL 对准（ego21，seed 0–7）", "3/8（消融结论数据）"],
                ["ForceP2 资产自检（--selftest）", "SELFTEST_OK"],
                ["ForceP2 夹爪探针（probe_forceps.py）", "PROBE_OK"],
                ["论文复现统一对照（eval_compare.py）", "复现表 4 全部数字"],
                ["对准策略训练（err6 / ego21 / sparse 三模式）", "全部跑通，err6 复现 0.62 mm"],
                ["消融脚本（run_ablations.sh）", "训练 + 评测 + 汇总全链路验证"],
                ["14 维 BC 管线（修复后）", "2-seed 冒烟跑通，结论与文档一致"],
                ["ROS 2 工作区激活（干净 shell）", "ROS2_OK"],
                ["全部 Python 脚本编译检查（30 个）", "30/30 通过"]],
               [6.4, 8.2], "表 9  审计验证清单")
    heading(doc, "8.2  修复记录", 2)
    body_p(doc, "唯一发现的运行断裂：demo/rl_real/common.py 的 make_args() 参数桩"
                "缺少新版 demo（demo_curved_needle_handover_real.py）新增的 forceps、"
                "rl_align 等命令行属性，导致 14 维 BC 管线调用 run_episode_real 时崩溃。"
                "修复方式：补齐全部直接访问的属性（ForceP2/RL 开关置 False，保持 stock "
                "Panda 路径），并让桩类的 __getattr__ 抛出 AttributeError，保证 demo 内 "
                "getattr(..., default) 的默认值机制不被吞掉。修复后管线冒烟通过。")
    heading(doc, "8.3  清理记录", 2)
    bullet(doc, "删除过期调试产物：MUJOCO_LOG.TXT、log/（colcon 残留日志）、"
                "out/debug/、out/frames_*（五个模式的分帧调试图）、out/preview/、"
                "全部 __pycache__ 目录，out/ 由 63 MB 减至 36 MB。")
    bullet(doc, "保留全部实验记录：runs/ 下所有训练产物（含被文档引用为负面对照的 "
                "paper_scale 发散记录）、全部录像、逐 seed 日志、探针脚本与对比文档。")
    bullet(doc, "未删除任何代码、训练权重或评测日志；删除项均先确认无任何文档引用。")
    heading(doc, "8.4  遗留说明", 2)
    body_p(doc, "其一，工作区尚未纳入 git 版本控制；其二，ForceP2 脚本路径在 seed 0 "
                "存在瞬时非指垫接触（最深 1.37 mm，属长杆钳交接的正常接触范围，RL 对准"
                "路径该指标为 0）；其三，A 组消融其余配置与 B1–B5 部署消融为既定待办，"
                "见第 7 节。")

    body_p(doc, "（全文完）", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
           space_after=12)


def main():
    doc = make_doc()
    build_cover(doc)
    build_toc_section(doc)
    build_body_section(doc)
    build_content(doc)
    fix_cover_section(doc)
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
