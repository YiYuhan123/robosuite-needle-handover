#!/usr/bin/env python3
"""离线构建《结题报告_精简版》的 HTML / PDF / DOCX。

流程：解析 md → 公式用 xelatex 批量渲染成 PNG → 组装自包含 HTML
     （Mermaid 管线图用 PIL 绘制）→ 后续用 Chrome 打印 PDF、LibreOffice 转 DOCX。
仅读取 docs/结题报告_精简版.md，不改动原稿。
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "结题报告_精简版.md"
OUT_HTML = ROOT / "docs" / "结题报告_精简版.html"
ASSETS = ROOT / "docs" / "assets" / "结题报告_精简版"
ASSETS.mkdir(parents=True, exist_ok=True)

text = MD.read_text(encoding="utf-8")

# ---------- 1. 保护代码块与代码段（防 $PWD/out 等被误当公式） ----------
protected: dict[str, str] = {}

def protect(s: str) -> str:
    key = f"\x00P{len(protected)}\x00"
    protected[key] = s
    return key

# 围栏代码块（mermaid）
text = re.sub(r"```(.*?)```", lambda m: protect(m.group(1)), text, flags=re.S)
# 行内代码段
text = re.sub(r"`([^`\n]+)`", lambda m: protect(m.group(1)), text)

# mermaid 块改用显式标记，便于后续替换为 PIL 管线图
flow_key = next((k for k, v in protected.items() if "flowchart" in v), None)
if flow_key:
    text = text.replace(flow_key, "\x00FLOW\x00")

# ---------- 2. 提取公式 ----------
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

math_spans: list[tuple[str, bool]] = []  # (latex, is_display)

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

# ---------- 3. xelatex 批量渲染公式（优先矢量 SVG，失败回退 PNG） ----------
def render_formulas(spans: list[tuple[str, bool]]) -> dict[int, tuple[str, int, int]]:
    """返回 {公式索引: (扩展名, 目标宽px, 目标高px)}，尺寸按 96dpi 目标折算。"""
    if not spans:
        return {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        tex_lines = [
            r"\documentclass[12pt]{article}",
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage[paperwidth=210mm,paperheight=60mm]{geometry}",
            r"\pagestyle{empty}",
            r"\begin{document}",
        ]
        for latex, _disp in spans:
            tex_lines.append(
                r"\begin{center}\[\displaystyle " + latex + r"\]\end{center}\newpage"
            )
        tex_lines.append(r"\end{document}")
        (tdir / "math.tex").write_text("\n".join(tex_lines), encoding="utf-8")
        r = subprocess.run(
            ["xelatex", "--no-pdf", "-interaction=nonstopmode", "-halt-on-error", "math.tex"],
            cwd=tdir, capture_output=True, text=True, timeout=600,
        )
        if r.returncode != 0:
            tail = "\n".join(r.stdout.splitlines()[-25:])
            raise RuntimeError(f"xelatex 失败:\n{tail}")
        r2 = subprocess.run(
            ["dvisvgm", "-p", "1-", "--bbox=min", "--no-fonts", "--output=math-%p.svg", "math.xdv"],
            cwd=tdir, capture_output=True, text=True, timeout=600,
        )
        svg_files = sorted(tdir.glob("math-*.svg"))  # dvisvgm 对多页输出会补零命名，按序取
        out: dict[int, tuple[str, int, int]] = {}
        for idx, (_latex, disp) in enumerate(spans):
            svg_src = svg_files[idx] if idx < len(svg_files) else None
            if r2.returncode == 0 and svg_src is not None and svg_src.exists():
                svg = svg_src.read_text(encoding="utf-8")
                m = re.search(r"viewBox=['\"][^'\"]*?\s([\d.]+)\s+([\d.]+)['\"]", svg)
                if m and float(m.group(1)) > 0 and float(m.group(2)) > 0:
                    wpt, hpt = float(m.group(1)), float(m.group(2))
                    wpx0, hpx0 = wpt * 96 / 72, hpt * 96 / 72  # 12pt 数学的 96dpi 自然尺寸
                    # 行内公式：缩至正文 10.5pt 字号；整行公式：自然尺寸，宽高设上限
                    s = min(90 / hpx0, 680 / wpx0, 1.0) if disp else 10.5 / 12
                    dest = ASSETS / f"math_{idx}.svg"
                    dest.write_text(svg, encoding="utf-8")
                    out[idx] = ("svg", max(1, round(wpx0 * s)), max(1, round(hpx0 * s)))
                    continue
            # PNG 回退：单独编译 PDF 并抽取对应页
            subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "math.tex"],
                           cwd=tdir, capture_output=True, text=True, timeout=600)
            subprocess.run(["pdftoppm", "-png", "-r", "300", "-f", str(idx + 1), "-l", str(idx + 1),
                            "math.pdf", f"math_{idx}"], cwd=tdir, capture_output=True)
            candidates = sorted(tdir.glob(f"math_{idx}*.png"))
            if not candidates:
                raise RuntimeError(f"公式 {idx} 的 SVG/PNG 均生成失败")
            im = Image.open(candidates[0]).convert("RGB")
            bbox = im.getbbox()
            if bbox:
                pad = 6
                im = im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                              min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad)))
            dest = ASSETS / f"math_{idx}.png"
            im.save(dest)
            w, h = im.size
            wpx0, hpx0 = w * 96 / 300, h * 96 / 300  # 300dpi 像素 → 96dpi 自然尺寸
            s = min(90 / hpx0, 680 / wpx0, 1.0) if disp else 10.5 / 12
            out[idx] = ("png", max(1, round(wpx0 * s)), max(1, round(hpx0 * s)))
        return out

formula_assets = render_formulas(math_spans)

def absurl(rel: str) -> str:
    """md 中的路径相对 docs/；转为 file:// 绝对路径供 Chrome/LibreOffice 解析。"""
    if rel.startswith(("http://", "https://", "file://")):
        return rel
    return (ROOT / "docs" / rel).resolve().as_uri()

def img_tag(src: str, alt: str, w: int, h: int, cls: str = "content-img") -> str:
    return f'<img class="{cls}" src="{src}" width="{w}" height="{h}" alt="{alt}">'

def math_tag(idx: int) -> str:
    ext, w, h = formula_assets[idx]
    src = absurl(f"assets/结题报告_精简版/math_{idx}.{ext}")
    cls = "math-display" if math_spans[idx][1] else "math-inline"
    return img_tag(src, "公式" if math_spans[idx][1] else "", w, h, cls)

def content_dims(rel: str, max_w: int = 520) -> tuple[int, int]:
    p = (ROOT / "docs" / rel).resolve()
    with Image.open(p) as im:
        w, h = im.size
    s = min(max_w / w, 1.0)
    return max(1, round(w * s)), max(1, round(h * s))

# ---------- 4. PIL 绘制 mermaid 管线图 ----------
def draw_flowchart() -> Path:
    font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    font = ImageFont.truetype(font_path, 26, index=0)
    small = ImageFont.truetype(font_path, 20, index=0)
    nodes = [
        "状态构造 err6\n(e_p, e_q) 于 {E_g}",
        "DDPG+BC Actor\n3×512 ReLU+Tanh",
        "一级 IIR 低通\n0.6·â + 0.4·a_prev",
        "二级 30 mm 前瞻\np_cur + 0.030·a",
        "三级 单步限幅\n4 mm / 4° 投影",
        "四级 0.7× 速度缩放\nOSC_POSE 20 Hz",
    ]
    W, H = 1840, 300
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    bw, bh = 260, 120
    x0, y0 = 40, 90
    gap = 40
    xs = [x0 + i * (bw + gap) for i in range(6)]
    for i, (x, label) in enumerate(zip(xs, nodes)):
        d.rounded_rectangle([x, y0, x + bw, y0 + bh], radius=10,
                            outline=(30, 64, 120), width=3,
                            fill=(239, 246, 255))
        lines = label.split("\n")
        ty = y0 + (bh - len(lines) * 32) // 2
        for ln in lines:
            w = d.textlength(ln, font=font)
            d.text((x + (bw - w) / 2, ty), ln, font=font, fill=(15, 23, 42))
            ty += 32
        if i < 5:
            ax1, ax2 = x + bw, x + bw + gap
            ay = y0 + bh // 2
            d.line([ax1, ay, ax2, ay], fill=(30, 64, 120), width=3)
            d.polygon([(ax2 - 12, ay - 7), (ax2, ay), (ax2 - 12, ay + 7)],
                      fill=(30, 64, 120))
    d.text((xs[1] + 40, y0 - 34), "a_hat ∈ [-1,1]^6", font=small, fill=(90, 90, 90))
    # 回环：底部从 OSC 回到 S
    yb = y0 + bh + 40
    d.line([xs[5] + bw // 2, y0 + bh, xs[5] + bw // 2, yb], fill=(120, 40, 40), width=3)
    d.line([xs[5] + bw // 2, yb, xs[0] + bw // 2, yb], fill=(120, 40, 40), width=3)
    d.line([xs[0] + bw // 2, yb, xs[0] + bw // 2, y0 + bh], fill=(120, 40, 40), width=3)
    d.polygon([(xs[0] + bw // 2 - 7, y0 + bh - 12), (xs[0] + bw // 2, y0 + bh),
               (xs[0] + bw // 2 + 7, y0 + bh - 12)], fill=(120, 40, 40))
    d.text((W // 2 - 190, yb + 6), "实测位姿 T^W_Er 反馈闭环", font=small, fill=(120, 40, 40))
    dest = ASSETS / "flow.png"
    img.save(dest)
    return dest

flow_png = draw_flowchart()

def write_flow_svg() -> Path:
    """手写矢量 SVG 版四级管线图（文字随 PDF 字体嵌入，任意缩放清晰）。"""
    nodes = [
        ("状态构造 err6", "(e_p, e_q) 于 {E_g}"),
        ("DDPG+BC Actor", "3×512 ReLU+Tanh"),
        ("一级 IIR 低通", "0.6·â + 0.4·a_prev"),
        ("二级 30 mm 前瞻", "p_cur + 0.030·a"),
        ("三级 单步限幅", "4 mm / 4° 投影"),
        ("四级 0.7× 速度缩放", "OSC_POSE 20 Hz"),
    ]
    W, H = 1840, 300
    bw, bh, gap = 260, 120, 40
    x0, y0 = 40, 90
    xs = [x0 + i * (bw + gap) for i in range(6)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    font = 'font-family="WenQuanYi Zen Hei, WenQuanYi Micro Hei, sans-serif"'
    for x, (l1, l2) in zip(xs, nodes):
        parts.append(
            f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="12" '
            f'fill="#EFF6FF" stroke="#1E4078" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + bw / 2}" y="{y0 + bh / 2 - 10}" font-size="24" fill="#0F172A" '
            f'text-anchor="middle" {font}>{l1}</text>'
        )
        parts.append(
            f'<text x="{x + bw / 2}" y="{y0 + bh / 2 + 26}" font-size="20" fill="#334155" '
            f'text-anchor="middle" {font}>{l2}</text>'
        )
    ay = y0 + bh // 2
    for i in range(5):
        x1, x2 = xs[i] + bw, xs[i] + bw + gap
        parts.append(f'<line x1="{x1}" y1="{ay}" x2="{x2 - 14}" y2="{ay}" stroke="#1E4078" stroke-width="3"/>')
        parts.append(f'<polygon points="{x2 - 14},{ay - 7} {x2},{ay} {x2 - 14},{ay + 7}" fill="#1E4078"/>')
    parts.append(
        f'<text x="{xs[1] + 60}" y="{y0 - 36}" font-size="20" fill="#6B7280" '
        f'text-anchor="middle" {font}>a_hat ∈ [-1,1]^6</text>'
    )
    yb = y0 + bh + 46
    xr, xl = xs[5] + bw // 2, xs[0] + bw // 2
    parts.append(
        f'<path d="M {xr} {y0 + bh} L {xr} {yb} L {xl} {yb} L {xl} {y0 + bh}" '
        f'fill="none" stroke="#B91C1C" stroke-width="3"/>'
    )
    parts.append(f'<polygon points="{xl - 7},{y0 + bh - 12} {xl},{y0 + bh} {xl + 7},{y0 + bh - 12}" fill="#B91C1C"/>')
    parts.append(
        f'<text x="{W / 2}" y="{yb + 34}" font-size="20" fill="#B91C1C" '
        f'text-anchor="middle" {font}>实测位姿 T^W_Er 反馈闭环</text>'
    )
    parts.append("</svg>")
    dest = ASSETS / "flow.svg"
    dest.write_text("".join(parts), encoding="utf-8")
    return dest

flow_svg = write_flow_svg()

def write_roadmap_svg() -> Path:
    """手写矢量 SVG 版全文技术路线图（图 1-1）。"""
    nodes = [
        ("研究问题", "细丝穿模陷入 · 窄握距干涉 · 策略跨层级漂移"),
        ("物理建模与规划学习", "双分辨率离散 · 接触刚度标定 · Q-clip / simplifyMax"),
        ("err6 跨层级迁移", "相对目标残差 · 分层状态机 · 四级部署护栏"),
        ("消融与仿真验证", "8/8 vs 3/8 · 94.7% / 99.3% · 严格收敛 8/8 vs 0/8"),
    ]
    W, H = 1440, 300
    bw, bh, gap = 300, 116, 40
    x0, y0 = 40, 92
    xs = [x0 + i * (bw + gap) for i in range(4)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    font = 'font-family="WenQuanYi ZenHei, WenQuanYi Micro Hei, sans-serif"'
    for i, ((l1, l2), x) in enumerate(zip(nodes, xs)):
        fill = "#F0FDF4" if i == 2 else "#EFF6FF"  # 核心创新节点高亮
        parts.append(
            f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="12" '
            f'fill="{fill}" stroke="#1E4078" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + bw / 2}" y="{y0 + 36}" font-size="24" font-weight="bold" fill="#0F172A" '
            f'text-anchor="middle" {font}>{l1}</text>'
        )
        seg = l2.split(" · ")
        mid = (len(seg) + 1) // 2
        for j, ln in enumerate(((" · ".join(seg[:mid])), (" · ".join(seg[mid:])))):
            if not ln:
                continue
            parts.append(
                f'<text x="{x + bw / 2}" y="{y0 + 64 + j * 24}" font-size="16" fill="#334155" '
                f'text-anchor="middle" {font}>{ln}</text>'
            )
        if i < 3:
            x1, x2 = x + bw, x + bw + gap
            ay = y0 + bh // 2
            parts.append(f'<line x1="{x1}" y1="{ay}" x2="{x2 - 16}" y2="{ay}" stroke="#1E4078" stroke-width="3"/>')
            parts.append(f'<polygon points="{x2 - 16},{ay - 7} {x2},{ay} {x2 - 16},{ay + 7}" fill="#1E4078"/>')
    parts.append("</svg>")
    dest = ASSETS / "roadmap.svg"
    dest.write_text("".join(parts), encoding="utf-8")
    return dest

roadmap_svg = write_roadmap_svg()

def draw_roadmap_png() -> Path:
    """PIL 绘制技术路线图 PNG（供 Word 嵌入）。"""
    font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    f1 = ImageFont.truetype(font_path, 24, index=0)
    f2 = ImageFont.truetype(font_path, 15, index=0)
    nodes = [
        ("研究问题", "细丝穿模陷入 · 窄握距干涉 · 策略跨层级漂移"),
        ("物理建模与规划学习", "双分辨率离散 · 接触刚度标定 · Q-clip / simplifyMax"),
        ("err6 跨层级迁移", "相对目标残差 · 分层状态机 · 四级部署护栏"),
        ("消融与仿真验证", "8/8 vs 3/8 · 94.7% / 99.3% · 严格收敛 8/8 vs 0/8"),
    ]
    W, H = 1440, 300
    bw, bh, gap = 300, 116, 40
    x0, y0 = 40, 92
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for i, ((l1, l2), x) in enumerate(zip(nodes, [x0 + i * (bw + gap) for i in range(4)])):
        fill = (240, 253, 244) if i == 2 else (239, 246, 255)
        d.rounded_rectangle([x, y0, x + bw, y0 + bh], radius=12,
                            outline=(30, 64, 120), width=3, fill=fill)
        w = d.textlength(l1, font=f1)
        d.text((x + (bw - w) / 2, y0 + 14), l1, font=f1, fill=(15, 23, 42))
        seg = l2.split(" · ")
        mid = (len(seg) + 1) // 2
        line1, line2 = " · ".join(seg[:mid]), " · ".join(seg[mid:])
        for j, ln in enumerate([line1, line2]):
            if not ln:
                continue
            w2 = d.textlength(ln, font=f2)
            d.text((x + (bw - w2) / 2, y0 + 52 + j * 24), ln, font=f2, fill=(51, 65, 85))
        if i < 3:
            x1, x2 = x + bw, x + bw + gap
            ay = y0 + bh // 2
            d.line([x1, ay, x2 - 16, ay], fill=(30, 64, 120), width=3)
            d.polygon([(x2 - 16, ay - 7), (x2, ay), (x2 - 16, ay + 7)], fill=(30, 64, 120))
    dest = ASSETS / "roadmap.png"
    img.save(dest)
    return dest

roadmap_png = draw_roadmap_png()

# ---------- 5. 组装 HTML ----------
def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def restore(s: str) -> str:
    s = re.sub(r"\x00P(\d+)\x00", lambda m: "<code>" + esc(protected[f"\x00P{m.group(1)}\x00"]) + "</code>", s)
    s = re.sub(r"\x00M(\d+)\x00",
               lambda m: math_tag(int(m.group(1))),
               s)
    return s

def inline(s: str) -> str:
    s = esc(s)  # 先转义，再插入标签，避免 <strong>/<code> 被二次转义
    s = restore(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",
               lambda m: (lambda d: img_tag(absurl(m.group(2)), m.group(1), d[0], d[1]))(content_dims(m.group(2), 300)), s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', s)
    return s

def parse_table(lines: list[str]) -> str:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    is_fig = any("![" in c for r in rows for c in r)
    wide = ' wide' if (is_fig and len(rows[0]) == 3) else ''
    cls = f' class="figtab{wide}"' if is_fig else ""
    out = [f"<table{cls}>"]
    header, body = rows[0], rows[2:]
    out.append("<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead>")
    out.append("<tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)

html: list[str] = []
lines = text.split("\n")
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.strip() == "":
        i += 1
        continue
    if re.match(r"^#{1,3}\s", ln):
        lvl = len(ln) - len(ln.lstrip("#"))
        html.append(f"<h{lvl}>{inline(ln.lstrip('#').strip())}</h{lvl}>")
        i += 1
    elif ln.startswith("|"):
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        html.append(parse_table(lines[i:j]))
        i = j
    elif "\x00FLOW" in ln:
        html.append('<figure class="fig">' + img_tag(absurl("assets/结题报告_精简版/flow.svg"), "四级级联部署管线", 560, 94) + '</figure>')
        i += 1
    elif re.match(r"^!\[", ln):
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", ln)
        if m.group(2).endswith(".svg"):
            html.append(f'<figure class="fig">{img_tag(absurl(m.group(2)), m.group(1), 680, 142)}</figure>')
        else:
            w, h = content_dims(m.group(2), 460)
            html.append(f'<figure class="fig">{img_tag(absurl(m.group(2)), m.group(1), w, h)}</figure>')
        i += 1
    elif ln.startswith("**图") or ln.startswith("**表"):
        cap = f'<p class="cap">{inline(ln)}</p>'
        if ln.startswith("**图") and html and (html[-1].startswith("<figure") or '<table class="figtab"' in html[-1]):
            html[-1] = f'<div class="figblock">{html[-1]}{cap}</div>'
        elif ln.startswith("**表"):
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines) and lines[j].startswith("|"):
                k = j
                while k < len(lines) and lines[k].startswith("|"):
                    k += 1
                html.append(f'<div class="tblblock">{cap}{parse_table(lines[j:k])}</div>')
                i = k
                continue
            html.append(cap)
        else:
            html.append(cap)
        i += 1
    elif ln.strip().startswith("<!--"):
        i += 1  # HTML 注释跳过
    elif re.match(r"^-{3,}$", ln.strip()):
        i += 1  # 分隔线跳过
    else:
        html.append(f"<p>{inline(ln)}</p>")
        i += 1

body = "\n".join(html)
css = """
@page { size: A4; margin: 22mm 19mm; }
body { font-family: "Noto Serif CJK SC", "WenQuanYi Zen Hei", "AR PL UMing CN", serif;
       font-size: 10.5pt; line-height: 1.7; color: #141414; max-width: 100%; }
h1 { font-size: 16.5pt; text-align: center; margin: 0 0 1.2em; }
h2 { font-size: 13.5pt; margin: 1.1em 0 0.5em; border-bottom: 1.2px solid #9aa; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 1em 0 0.4em; page-break-after: avoid; }
p { margin: 0.5em 0; text-align: justify; text-indent: 2em; line-height: 1.75; }
p.cap { text-indent: 0; text-align: center; font-size: 10pt; color: #222; margin: 0.3em 0 0.7em; }
p.cap strong { font-weight: bold; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0; page-break-inside: avoid; font-size: 9pt; }
table.figtab { width: 100%; margin-left: auto; margin-right: auto; }
table.figtab th, table.figtab td { border: none; padding: 2px 5px; background: none; }
th, td { border: 1px solid #7a7a7a; padding: 3px 6px; vertical-align: middle; }
th { background: #eef1f6; font-weight: bold; }
td { text-align: center; }
td:first-child, th:first-child { text-align: left; }
td, th { line-height: 1.5; }
img.content-img { max-width: 100%; }
img.math-inline { vertical-align: middle; }
img.math-display { display: block; margin: 0.5em auto; }
figure.fig { margin: 0.5em 0; text-align: center; page-break-inside: avoid; }
figure.fig img { max-width: 100%; }
figure.fig td { padding: 2px 4px; }
.figblock, .tblblock { page-break-inside: avoid; break-inside: avoid; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f2f2f2; padding: 0 2px; }
a { color: #0b4ea2; text-decoration: none; }
"""
doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>基于物理仿真与强化学习的双臂机器人弧形手术针精细交接研究——项目结题技术报告（精简版）</title>
<style>{css}</style>
</head>
<body>
{body}
</body>
</html>
"""
OUT_HTML.write_text(doc, encoding="utf-8")
n_svg = sum(1 for v in formula_assets.values() if v[0] == "svg")
print(f"HTML 已生成: {OUT_HTML}（公式 {len(math_spans)} 个：{n_svg} 矢量 SVG + "
      f"{len(math_spans) - n_svg} PNG 回退；管线图 → {flow_svg.name}）")
