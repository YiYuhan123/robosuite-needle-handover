#!/usr/bin/env python3
"""生成结题报告封面页 PDF（docs/结题报告_精简版_封面.pdf），随后与正文合并。"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_HTML = ROOT / "docs" / "结题报告_精简版_封面.html"
OUT_PDF = ROOT / "docs" / "结题报告_精简版_封面.pdf"

css = """
@page { size: A4; margin: 0; }
html, body { margin: 0; padding: 0; background: #ffffff; }
body { font-family: "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", sans-serif; color: #111; }
.cover { width: 210mm; height: 296mm; position: relative; }
.title { position: absolute; top: 58mm; left: 0; right: 0; text-align: center;
         font-size: 21pt; font-weight: bold; line-height: 1.55; padding: 0 22mm; }
.subtitle { position: absolute; top: 88mm; left: 0; right: 0; text-align: center;
            font-size: 16pt; color: #333; }
.info { position: absolute; top: 138mm; left: 0; right: 0; }
.row { width: 118mm; margin: 0 auto 8mm; font-size: 13.5pt; }
.label { display: inline-block; width: 38mm; text-align: justify; text-align-last: justify; }
.value { display: inline-block; width: 74mm; text-align: center; padding-bottom: 1.2mm;
         margin-left: 6mm; border-bottom: 1.2px solid #000; vertical-align: bottom; }
.bottom { position: absolute; top: 252mm; left: 0; right: 0; text-align: center;
          font-size: 13.5pt; }
"""

doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>封面</title>
<style>{css}</style>
</head>
<body>
<div class="cover">
  <div class="title">基于物理仿真与强化学习的<br>双臂机器人弧形手术针精细交接研究</div>
  <div class="subtitle">——结题报告</div>
  <div class="info">
    <div class="row"><span class="label">姓　　名</span><span class="value">易语涵</span></div>
    <div class="row"><span class="label">学　　号</span><span class="value">PB24151791</span></div>
    <div class="row"><span class="label">学　　院</span><span class="value">信息科学技术学院</span></div>
    <div class="row"><span class="label">指导教师</span><span class="value">秦家虎　李曼</span></div>
  </div>
  <div class="bottom">2026 年 12 月</div>
</div>
</body>
</html>
"""
OUT_HTML.write_text(doc, encoding="utf-8")
subprocess.run(
    ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
     f"--user-data-dir=/tmp/chrome-cover-{os.getpid()}", "--no-pdf-header-footer",
     f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
    capture_output=True, timeout=180,
)
print(f"封面 PDF 已生成: {OUT_PDF}")
