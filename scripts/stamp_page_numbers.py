#!/usr/bin/env python3
"""为结题报告 PDF 添加页眉（短标题）与页脚页码（第 N 页 / 共 M 页）。"""
from __future__ import annotations

import io
from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "结题报告_精简版.pdf"
TMP = ROOT / "docs" / "结题报告_精简版_tmp.pdf"

pdfmetrics.registerFont(
    TTFont("WQY", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", subfontIndex=0)
)

reader = PdfReader(str(SRC))
n = len(reader.pages)
w, h = A4

buf = io.BytesIO()
c = canvas.Canvas(buf, pagesize=A4)
for i in range(n):
    c.setFont("WQY", 8)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.drawCentredString(w / 2, h - 26, "基于物理仿真与强化学习的双臂机器人弧形手术针精细交接研究")
    c.setFont("WQY", 9)
    c.setFillColorRGB(0.2, 0.2, 0.2)
    c.drawCentredString(w / 2, 28, f"第 {i + 1} 页 / 共 {n} 页")
    c.showPage()
c.save()
buf.seek(0)
overlay = PdfReader(buf)

writer = PdfWriter()
for i in range(n):
    writer.add_page(reader.pages[i])
    writer.pages[i].merge_page(overlay.pages[i])
with open(TMP, "wb") as f:
    writer.write(f)
TMP.replace(SRC)
print(f"页眉页脚已添加：{SRC}（{n} 页）")
