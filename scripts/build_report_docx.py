#!/usr/bin/env python3
"""用 python-docx 直接构建《结题报告_精简版》Word 文档（图片原生嵌入）。

复用 build_report_offline.py 的解析顺序与 docs/assets/结题报告_精简版/ 下的
公式 PNG 与管线图；公式占位符索引与 HTML 版保持一致。
仅读取 docs/结题报告_精简版.md。
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree
import latex2mathml.converter as lm_conv

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

def _m(tag: str) -> "etree._Element":
    return etree.Element(f"{{{M_NS}}}{tag}", nsmap={"m": M_NS})

def _r(text: str, variant: str | None) -> "etree._Element":
    el = _m("r")
    if variant in ("script", "fraktur", "double-struck", "sans-serif", "monospace"):
        rpr = _m("rPr"); scr = _m("scr"); scr.set(f"{{{M_NS}}}val", variant)
        rpr.append(scr); el.append(rpr)
    elif variant in ("normal", "bold", "bold-italic"):
        rpr = _m("rPr"); sty = _m("sty")
        sty.set(f"{{{M_NS}}}val", {"normal": "p", "bold": "b", "bold-italic": "bi"}[variant])
        rpr.append(sty); el.append(rpr)
    t = _m("t"); t.text = text
    el.append(t)
    return el

def _e(*children) -> "etree._Element":
    el = _m("e")
    for c in children:
        el.append(c)
    return el

def _conv(node) -> list["etree._Element"]:
    tag = etree.QName(node).localname
    if tag in ("mi", "mn", "mo", "mtext"):
        return [_r(node.text or "", node.get("mathvariant"))]
    if tag == "mspace":
        return [_r(" ", None)]
    if tag == "mrow":
        out = []
        for c in node:
            out.extend(_conv(c))
        return out
    if tag == "mfrac":
        k = list(node)
        f = _m("f")
        num = _m("num"); num.append(_e(*_conv(k[0]))); f.append(num)
        den = _m("den"); den.append(_e(*_conv(k[1]))); f.append(den)
        return [f]
    if tag == "msqrt":
        rad = _m("rad")
        rp = _m("radPr"); dh = _m("degHide"); dh.set(f"{{{M_NS}}}val", "1"); rp.append(dh)
        rad.append(rp); rad.append(_m("deg"))
        rad.append(_e(*_conv(list(node)[0])))
        return [rad]
    if tag == "mroot":
        k = list(node)
        rad = _m("rad")
        deg = _m("deg"); deg.append(_e(*_conv(k[0]))); rad.append(deg)
        rad.append(_e(*_conv(k[1])))
        return [rad]
    if tag in ("msup", "msub", "msubsup", "munder", "mover"):
        k = list(node)
        base = {"msup": "sSup", "msub": "sSub", "msubsup": "sSubSup",
                "munder": "limLow", "mover": "limUpp"}[tag]
        el = _m(base)
        el.append(_e(*_conv(k[0])))
        for label, child in zip(("sub", "sup") if tag in ("msup", "msub", "msubsup") else ("lim",), k[1:]):
            w = _m(label); w.append(_e(*_conv(child))); el.append(w)
        return [el]
    if tag == "mfenced":
        el = _m("d"); dp = _m("dPr")
        if node.get("open"):
            b = _m("begChr"); b.set(f"{{{M_NS}}}val", node.get("open")); dp.append(b)
        if node.get("close"):
            en = _m("endChr"); en.set(f"{{{M_NS}}}val", node.get("close")); dp.append(en)
        if len(dp):
            el.append(dp)
        for c in node:
            el.append(_e(*_conv(c)))
        return [el]
    if tag == "mtable":
        rows = list(node)
        ncols = len(list(rows[0])) if rows else 1
        el = _m("m"); mp = _m("mPr"); mcs = _m("mcs")
        for _i in range(ncols):
            mc = _m("mc"); mcp = _m("mcPr")
            cnt = _m("count"); cnt.set(f"{{{M_NS}}}val", "1"); mcp.append(cnt)
            mcj = _m("mcJc"); mcj.set(f"{{{M_NS}}}val", "center"); mcp.append(mcj)
            mc.append(mcp); mcs.append(mc)
        mp.append(mcs); el.append(mp)
        for tr in rows:
            mr = _m("mr")
            for td in tr:
                mr.append(_e(*_conv(td)))
            el.append(mr)
        return [el]
    out = []
    for c in node:
        out.extend(_conv(c))
    return out

def latex_to_omml(latex: str) -> "etree._Element | None":
    """LaTeX → Word 原生 OMML 公式；失败返回 None（调用侧回退 PNG）。"""
    tag_num = None
    mt = re.match(r"^(.*?)\s*\\tag\{([^}]*)\}(.*)$", latex, flags=re.S)
    if mt:
        latex, tag_num = (mt.group(1) + mt.group(3)).strip(), mt.group(2)
    try:
        mathml = lm_conv.convert(latex)
        root = etree.fromstring(mathml.encode("utf-8"))
        om = _m("oMath")
        for el in _conv(root):
            om.append(el)
        if tag_num:
            nr = _m("r"); nt = _m("t"); nt.text = f" ({tag_num})"
            nr.append(nt); om.append(nr)
        return om
    except Exception:
        return None

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "结题报告_精简版.md"
OUT = ROOT / "docs" / "结题报告_精简版.docx"
ASSETS = ROOT / "docs" / "assets" / "结题报告_精简版"

text = MD.read_text(encoding="utf-8")

# ---------- 与 HTML 构建完全一致的占位符提取 ----------
protected: dict[str, str] = {}

def protect(s: str) -> str:
    key = f"\x00P{len(protected)}\x00"
    protected[key] = s
    return key

text = re.sub(r"```(.*?)```", lambda m: protect(m.group(1)), text, flags=re.S)
text = re.sub(r"`([^`\n]+)`", lambda m: protect(m.group(1)), text)
flow_key = next((k for k, v in protected.items() if "flowchart" in v), None)
if flow_key:
    text = text.replace(flow_key, "\x00FLOW\x00")

UNICODE_MATH = {
    "×": r"\times ", "°": r"{}^{\circ}", "–": "--", "—": "---", "±": r"\pm ",
    "≈": r"\approx ", "→": r"\to ", "⋅": r"\cdot ", "⊗": r"\otimes ",
    "≤": r"\leq ", "≥": r"\geq ", "∈": r"\in ", "∝": r"\propto ",
    "π": r"\pi ", "γ": r"\gamma ", "θ": r"\theta ", "ε": r"\varepsilon ",
    "κ": r"\kappa ", "α": r"\alpha ", "δ": r"\delta ", "τ": r"\tau ",
    "ζ": r"\zeta ", "φ": r"\phi ", "λ": r"\lambda ", "σ": r"\sigma ",
}

def latex_safe(s: str) -> str:
    for k, v in UNICODE_MATH.items():
        s = s.replace(k, v)
    return s

math_spans: list[tuple[str, bool]] = []

def grab_math(m: re.Match) -> str:
    key = f"\x00M{len(math_spans)}\x00"
    math_spans.append((latex_safe(m.group(1)), True))
    return key

def grab_inline(m: re.Match) -> str:
    key = f"\x00M{len(math_spans)}\x00"
    math_spans.append((latex_safe(m.group(1)), False))
    return key

text = re.sub(r"\$\$(.+?)\$\$", grab_math, text, flags=re.S)
text = re.sub(r"(?<!\$)\$([^$\n]+?)\$", grab_inline, text)

# ---------- docx 构建 ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
sec.left_margin = sec.right_margin = Inches(0.79)
sec.top_margin = sec.bottom_margin = Inches(0.87)

EAST_BODY = "宋体"   # 正文中文
EAST_HEAD = "黑体"   # 标题与突出（加粗）内容

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)  # 小四
normal._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_BODY)
normal.paragraph_format.line_spacing = 1.5

# 内置标题样式：黑体 + Times New Roman，黑色加粗，1.5 倍行距（保留大纲级别）
for lvl, (sz, sb) in {1: (16, 14), 2: (14, 12), 3: (12, 8)}.items():
    st = doc.styles[f"Heading {lvl}"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(sz)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0, 0, 0)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_HEAD)
    st.paragraph_format.space_before = Pt(sb)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.5

def set_fonts(run, size=None, bold=None, mono=False, color=None, east=EAST_BODY):
    run.font.name = "Consolas" if mono else "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(0x0B, 0x4E, 0xA2)

def math_dims(idx: int) -> tuple[int, int]:
    im = Image.open(ASSETS / f"math_{idx}.png")
    w, h = im.size
    if math_spans[idx][1]:
        s = min(90 / h, 680 / w, 1.0)
    else:
        s = 17 / h
    return max(1, round(w * s)), max(1, round(h * s))

def img_path(rel: str) -> str:
    """SVG 资产在 Word 中映射为同名 PNG（python-docx 不支持 SVG）。"""
    if rel.endswith(".svg"):
        rel = rel[:-4] + ".png"
    return rel

def content_dims(rel: str, max_w_in: float = 6.4) -> tuple[float, float]:
    rel = img_path(rel)
    p = (ROOT / "docs" / rel).resolve()
    with Image.open(p) as im:
        w, h = im.size
    s = min(max_w_in * 96 / w, 1.0)
    return w * s / 96, h * s / 96

def add_inline(par, s: str, bold: bool = False):
    """把一行内容按占位符/加粗/链接拆成 runs 与图片；粗体内递归处理。"""
    tokens = re.split(r"(\*\*.+?\*\*|!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\([^)]+\)|\x00[PM]\d+\x00|\x00FLOW\x00)", s)
    for tk in tokens:
        if not tk:
            continue
        if tk == "\x00FLOW\x00":
            w, h = content_dims("assets/结题报告_精简版/flow.png", 5.2)
            par.add_run().add_picture(str(ASSETS / "flow.png"), width=Inches(w))
        elif re.match(r"\x00M\d+\x00", tk):
            idx = int(tk[2:-1])
            omml = latex_to_omml(math_spans[idx][0])
            if omml is not None:
                r = par.add_run()
                r._r.append(omml)
            else:
                _, h = math_dims(idx)
                par.add_run().add_picture(str(ASSETS / f"math_{idx}.png"), height=Inches(h / 96))
        elif re.match(r"\x00P\d+\x00", tk):
            r = par.add_run(protected[tk])
            set_fonts(r, mono=True, bold=bold)
        elif tk.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", tk)
            w, h = content_dims(m.group(2), 3.4)
            par.add_run().add_picture(str((ROOT / "docs" / img_path(m.group(2))).resolve()),
                                      width=Inches(w))
        elif tk.startswith("[") and "](" in tk:
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tk)
            add_hyperlink(par, m.group(2), m.group(1), bold=bold)
        elif tk.startswith("**") and tk.endswith("**"):
            add_inline(par, tk[2:-2], bold=True)
        else:
            r = par.add_run(tk)
            set_fonts(r, bold=bold, east=(EAST_HEAD if bold else EAST_BODY))

def heading(text_: str, level: int, center: bool = False):
    par = doc.add_paragraph(style=f"Heading {level}")
    par.paragraph_format.keep_with_next = True
    if center:
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(par, text_)
    for r in par.runs:
        set_fonts(r, bold=True, east=EAST_HEAD)

def add_hyperlink(par, url: str, text: str, bold: bool = False):
    """插入真实超链接（相对路径，随文档所在目录解析）。"""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    r_id = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), r_id)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "0B4EA2"); rpr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    if bold:
        b = OxmlElement("w:b"); rpr.append(b)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = text; r.append(t)
    hl.append(r)
    par._p.append(hl)

def emit_table(lines: list[str]):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    header, body = rows[0], rows[2:]
    t = doc.add_table(rows=1 + len(body), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, cell_text in enumerate(header):
        par = t.rows[0].cells[j].paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.line_spacing = 1.5
        add_inline(par, cell_text)
        for r in par.runs:
            set_fonts(r, size=10, bold=True, east=EAST_HEAD)
    for i, row in enumerate(body):
        for j, cell_text in enumerate(row):
            par = t.rows[i + 1].cells[j].paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.line_spacing = 1.5
            if re.fullmatch(r"!\[[^\]]*\]\([^)]+\)", cell_text):
                m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", cell_text)
                w, h = content_dims(m.group(2), 1.6)
                par.add_run().add_picture(str((ROOT / "docs" / img_path(m.group(2))).resolve()),
                                          width=Inches(w))
            else:
                add_inline(par, cell_text)
                for r in par.runs:
                    r.font.size = Pt(10)

lines = text.split("\n")
i = 0
first_heading = True
while i < len(lines):
    ln = lines[i]
    if ln.strip() == "":
        i += 1
        continue
    if re.match(r"^#{1,3}\s", ln):
        lvl = len(ln) - len(ln.lstrip("#"))
        title = ln.lstrip("#").strip()
        heading(title, lvl, center=(lvl == 1))
        first_heading = False
        i += 1
    elif re.match(r"^-{3,}$", ln.strip()):
        i += 1  # 分隔线直接跳过
    elif ln.startswith("|"):
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        emit_table(lines[i:j])
        doc.add_paragraph()
        i = j
    elif "\x00FLOW" in ln:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        w, h = content_dims("assets/结题报告_精简版/flow.png", 5.2)
        par.add_run().add_picture(str(ASSETS / "flow.png"), width=Inches(w))
        i += 1
    elif re.match(r"^!\[", ln):
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", ln)
        par = doc.add_paragraph()
        par.paragraph_format.keep_with_next = True
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        w, h = content_dims(m.group(2), 4.0)
        par.add_run().add_picture(str((ROOT / "docs" / img_path(m.group(2))).resolve()),
                                  width=Inches(w))
        i += 1
    else:
        par = doc.add_paragraph()
        par.paragraph_format.space_after = Pt(3)
        par.paragraph_format.line_spacing = 1.5
        if ln.startswith("**图") or ln.startswith("**表"):
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # 纯整行公式：居中大图
        if re.fullmatch(r"\x00M\d+\x00", ln.strip()):
            idx = int(ln.strip()[2:-1])
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            omml = latex_to_omml(math_spans[idx][0])
            if omml is not None:
                r = par.add_run()
                r._r.append(omml)
            else:
                _, h = math_dims(idx)
                par.add_run().add_picture(str(ASSETS / f"math_{idx}.png"), height=Inches(h / 96))
        else:
            if not (ln.startswith("**图") or ln.startswith("**表")) and not re.match(r"^\[\d+\]\s", ln):
                par.paragraph_format.first_line_indent = Pt(24)  # 正文首行缩进 2 字
            if ln.startswith("**表"):
                par.paragraph_format.keep_with_next = True  # 表题与表格同页
            par.paragraph_format.widow_control = True
            add_inline(par, ln)
            if ln.startswith("**图") or ln.startswith("**表"):
                for r in par.runs:
                    r.font.size = Pt(10.5)  # 图题/表题：五号黑体加粗
        i += 1

OUT.unlink(missing_ok=True)
doc.save(OUT)

# 页脚页码：第 X 页
from docx.oxml import OxmlElement
from docx.oxml.ns import qn as _qn
footer = doc.sections[0].footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run("第 ")
run.font.size = Pt(9)
fld = OxmlElement("w:fldSimple")
fld.set(_qn("w:instr"), " PAGE ")
fld_run = OxmlElement("w:r")
fld_run.append(OxmlElement("w:t"))
fld.append(fld_run)
fp._p.append(fld)
run2 = fp.add_run(" 页")
run2.font.size = Pt(9)

doc.save(OUT)
print(f"DOCX 已生成: {OUT}")
