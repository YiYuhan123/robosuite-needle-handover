#!/usr/bin/env python3
"""生成《核心术语速查表》PDF（docs/术语速查.pdf）。

内容与 docs/结题报告_精简版.md 配套：按四组分类的术语表格，
标注通俗解释、报告出处与来源分类（文献通用/引擎专属/项目自定义）。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_HTML = ROOT / "docs" / "术语速查.html"
OUT_PDF = ROOT / "docs" / "术语速查.pdf"

S = "文献通用"
E = "引擎/框架专属"
P = "项目自定义"

TABLES: list[tuple[str, list[str], list[tuple[str, str, str, str]]]] = [
    ("一、强化学习与模仿学习", ["术语", "通俗解释", "报告出处", "来源"], [
        ("Q 函数", "状态-动作的价值：执行某动作后的期望累计回报，由 Critic 网络学习", "3.1 节", S),
        ("自举 / TD 目标", "用网络自己对下一步的估计来更新当前估计，过估计会滚雪球式放大", "3.1 节", S),
        ("q_clip（目标 Q 裁剪）", "把 Bellman 目标裁到 [−1,1] 切断过估计正反馈；取值依据 G(k)=3γᵏ−2∈[−1,1]、m≤109.3 覆盖 T=100 的保不动点证明", "3.1 节", P),
        ("γ-压缩性 / 不动点", "Bellman 算子按折扣因子 γ 收缩、保证值迭代收敛；最优 Q 即不动点，裁剪是凸投影不破坏之", "3.1 节", S),
        ("DDPG+BC", "确定性策略梯度 + 演示行为克隆正则项，防止在 1.45 mm 窄缝漏斗中的盲目探索", "3.1/3.2 节", S),
        ("行为克隆（BC）", "直接模仿专家动作的监督学习；20k 步预热即给网络亚毫米零点指向精度", "3.2 节", S),
        ("复合误差 O(εT²)", "模仿误差随视域 T 平方级累积：600–800 步全流程即使验证 MSE=0.003 仍下降过冲约 1 cm", "3.2 节", S),
        ("隐相位", "专家下一步动作取决于不可观测的内部阶段与驻留步数，静态观测只能学到“平均动作”（闭爪延迟约 30 步）", "3.2 节", S),
    ]),
    ("二、状态表征与数学", ["术语", "通俗解释", "报告出处", "来源"], [
        ("SE(3)", "位姿李群：旋转+平移；旋转不能直接做减法，误差需放到切空间上表达", "3.1/3.2 节", S),
        ("so(3) 旋转向量", "轴角表示（绕某轴转多少度）：三维、可加、无奇点；动作用 2 mm/10° 有界增量", "3.1 节", S),
        ("李代数残差 err6", "6 维显式误差状态：平移差 e_p 加 Log(R_goal·Rᵀ) 旋转差 e_q；参考系不变、唯一平衡点 π*(0)=0、无双重覆盖跳变——物理 8/8 vs ego21 3/8 的决定性变量", "3.2/4.3 节", P),
        ("ego21", "论文原始 21 维绝对自我中心状态：对局部原点偏移敏感，物理静差推出训练窄支撑带后失稳", "3.2/4.3 节", S),
        ("四元数双重覆盖", "同一旋转对应 ±q 两个四元数，符号跳变使网络看到输入突跳；强制 q_w≥0 与 Log 映射均可消除", "3.1/3.2 节", S),
        ("域随机化", "训练随机化起点分布（后撤 8–12 cm、横偏 ±12 mm、偏航 0–8°、握姿 ±5 mm/5°）以覆盖真实部署散布", "3.2 节", S),
    ]),
    ("三、物理仿真与部署", ["术语", "通俗解释", "报告出处", "来源"], [
        ("双分辨率胶囊离散", "碰撞组 20–24 段保惯量稳定、视觉组 135 段（≤1°）消除串珠；端盖误差 δ≈Rθ²/2N²：13 μm→0.2 μm", "2.1 节", P),
        ("solref / solimp", "MuJoCo 二阶弹簧-阻尼接触参数；(0.002,1.0) 使刚度 ∝1/τ_c² 提升 25 倍，细丝穿透压缩约百倍", "2.1 节", E),
        ("condim=\"6\"", "启用六维接触摩擦，维持微胶囊碰撞体的稳定惯量", "2.1 节", E),
        ("weld 等式锁", "闭合指令≥0.9、钳口≤0.05 rad、距夹点≤15 mm 时把针原位锁定；接收臂上锁即强制释放给出臂（防双锁抢针）", "2.2 节", E),
        ("OSC_POSE 死区", "操作空间控制下长杆重力静差约 3.3 mm：指令 2 mm 只产 0.6 mm 位移，小指令被死区“吃掉”", "3.2 节", S),
        ("四级护栏", "IIR 低通 0.6/0.4 → 30 mm 闭环前瞻 → 4 mm/4° 球面限幅 → 0.7× 速度阻尼：单步位移峰值 5.0→2.0 mm", "3.2 节", P),
        ("stall 兜底 / 严格收敛", "140 步未达 <4 mm/<6° 由脚本兜底（stall）；严格收敛指策略自行达标（ego21 严格 0/8、全靠兜底）", "4.3 节", P),
        ("suture_ready", "flat（弧面水平≤0.10）+ aim（针尖外指≤0.30）+ grasp（距尾 1/3 握点≤0.15）联合合规判据", "2.1/4.1 节", S),
        ("45° 侧入", "接收臂斜向进入错开双腕约 14 cm，配细指视觉将可见最小间隙 −12.7→+0.41 mm", "2.2 节", P),
    ]),
    ("四、规划与工程", ["术语", "通俗解释", "报告出处", "来源"], [
        ("RRT-Connect / BIT*", "采样运动规划算法；BIT* 融合图搜索与采样，0.5 s 限时内常在漏斗外遗留折返段", "3.1/4.2 节", S),
        ("由内向外示范", "从目标握姿反向扩散再反转生成专家路径，规避 1.45 mm 窄缝正向采样的高超时率", "3.1 节", S),
        ("simplifyMax", "OMPL 路径简化接口：剪掉折返冲突标签，OMPL 路线成功率 75.3%→94.7%", "3.1/4.2 节", E),
        ("CUDA Graph", "静态图录制 + 软更新外置：单步更新 ~0.8 ms，5M 全量训练仅 1141.6 s", "3.1 节", E),
        ("RCM", "远程运动中心：达芬奇腕部绕体表戳卡点旋转的机构特性；Panda 无 RCM，45° 侧入存在固定几何偏置（6.36 mm/65.03°）", "1.1/6.2 节", S),
        ("Rootless ROS 2", "无 root 权限用二进制 Tarball 部署 Humble：编译期/运行期环境分离，20 Hz 发布三类标准话题", "第 5 章", S),
    ]),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def table_html(title: str, header: list[str], rows: list[tuple[str, str, str, str]]) -> str:
    parts = [f'<h2>{esc(title)}</h2>', "<table>", "<thead><tr>"]
    parts += [f"<th>{esc(h)}</th>" for h in header]
    parts.append("</tr></thead><tbody>")
    for term, explain, loc, src in rows:
        cls = "p" if src == P else ("e" if src == E else "s")
        parts.append(
            f'<tr><td class="term">{esc(term)}</td><td>{esc(explain)}</td>'
            f'<td class="loc">{esc(loc)}</td><td class="src {cls}">{esc(src)}</td></tr>'
        )
    parts.append("</tbody></table>")
    return "\n".join(parts)


css = """
@page { size: A4; margin: 20mm 17mm; }
body { font-family: "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", sans-serif;
       font-size: 10pt; line-height: 1.55; color: #141414; }
h1 { font-size: 15pt; text-align: center; margin: 0 0 2px; }
p.sub { text-align: center; font-size: 9pt; color: #555; margin: 0 0 1.4em; }
h2 { font-size: 12.5pt; margin: 1.3em 0 0.5em; border-bottom: 1.4px solid #8a8a8a; padding-bottom: 3px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 0.5em 0; page-break-inside: avoid; }
th, td { border: 1px solid #808080; padding: 4px 7px; vertical-align: top; text-align: left; line-height: 1.45; }
th { background: #eef1f6; font-weight: bold; text-align: center; }
td.term { font-weight: bold; white-space: nowrap; width: 16%; }
td.loc { text-align: center; width: 11%; white-space: nowrap; }
td.src { text-align: center; width: 9%; white-space: nowrap; font-size: 9pt; }
.src.p { color: #7c2d12; }
.src.e { color: #1e3a8a; }
.src.s { color: #065f46; }
.legend { font-size: 9pt; color: #444; margin: 1em 0 0; }
"""

body = "\n".join(table_html(t, h, r) for t, h, r in TABLES)
legend = ('<p class="legend">来源分类说明：<span class="src s">文献通用</span> = 机器人/强化学习/手术领域论文中的标准术语；'
          '<span class="src e">引擎/框架专属</span> = MuJoCo / OMPL / PyTorch 等工具链的官方术语；'
          '<span class="src p">项目自定义</span> = 本项目提出的具体设计或参数组合。</p>')

doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>核心术语速查表——基于物理仿真与强化学习的双臂机器人弧形手术针精细交接研究</title>
<style>{css}</style>
</head>
<body>
<h1>《基于物理仿真与强化学习的双臂机器人弧形手术针精细交接研究》核心术语速查表</h1>
<p class="sub">配套 docs/结题报告_精简版.md · 术语通俗解释与出处索引</p>
{body}
{legend}
</body>
</html>
"""
OUT_HTML.write_text(doc, encoding="utf-8")
subprocess.run(
    ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
     f"--user-data-dir=/tmp/chrome-gloss-{__import__('os').getpid()}",
     "--allow-file-access-from-files", "--no-pdf-header-footer",
     f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
    capture_output=True, timeout=180,
)
print(f"术语速查 PDF 已生成: {OUT_PDF}")
