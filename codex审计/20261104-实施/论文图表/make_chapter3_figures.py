# -*- coding: utf-8 -*-
"""论文第 3 章配图：图 3-1 系统分层架构、图 3-2 发布事务流程与失败恢复。
输出至本目录 fig3_1.png / fig3_2.png（300 DPI，与第 4 章图表同风格）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Songti SC", "Arial Unicode MS", "Heiti SC"],
    "axes.unicode_minus": False, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BLUE, RED, GREEN, GREY, ORANGE = "#1f77b4", "#d62728", "#2ca02c", "#7f7f7f", "#ff7f0e"


def box(ax, x, y, w, h, text, fc="white", ec=BLUE, fs=9.5, lw=1.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 color=color, linewidth=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


# ================= 图 3-1 系统分层架构 =================
fig, ax = plt.subplots(figsize=(9.6, 6.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.6)
ax.axis("off")

# 区域标题
ax.text(1.55, 6.28, "实验线（训练与发布）", ha="center", fontsize=11, fontweight="bold", color=BLUE)
ax.text(8.45, 6.28, "检测线（界面与推理）", ha="center", fontsize=11, fontweight="bold", color=GREEN)
ax.text(5.0, 6.28, "共享计算模块", ha="center", fontsize=11, fontweight="bold", color=GREY)

# 实验线（左）
box(ax, 0.35, 5.15, 2.4, 0.72, "experiments\n实验编排入口", ec=BLUE, bold=True)
box(ax, 0.35, 4.05, 2.4, 0.86, "experiment_baselines\n/comparisons/robustness\n实验 1–19", ec=BLUE)
box(ax, 0.35, 2.95, 2.4, 0.72, "experiment_reports\n结果 CSV / 图表 / 摘要", ec=BLUE)
box(ax, 0.35, 1.85, 2.4, 0.72, "run_lifecycle\n状态 / 发布 / 回滚", ec=BLUE)
box(ax, 0.35, 0.55, 2.4, 0.82, "outputs/runs/<run_id>\nrun 目录 + manifest", fc="#eaf2fb", ec=BLUE)

arrow(ax, 1.55, 5.15, 1.55, 4.91, BLUE)
arrow(ax, 1.55, 4.05, 1.55, 3.67, BLUE)
arrow(ax, 1.55, 2.95, 1.55, 2.57, BLUE)
arrow(ax, 1.55, 1.85, 1.55, 1.37, BLUE)

# 检测线（右）
box(ax, 7.25, 5.15, 2.4, 0.72, "app.py\n五页面工作台", ec=GREEN, bold=True)
box(ax, 7.25, 4.05, 2.4, 0.72, "ui_logic\n校验 / 编排 / 导出", ec=GREEN)
box(ax, 7.25, 2.95, 2.4, 0.72, "predict\n契约校验 / 分块评分", ec=GREEN)
box(ax, 7.25, 1.55, 2.4, 0.92, "模型包（joblib）\nmodel+scaler+threshold\n+特征契约", fc="#eafaf0", ec=GREEN)

arrow(ax, 8.45, 5.15, 8.45, 4.77, GREEN)
arrow(ax, 8.45, 4.05, 8.45, 3.67, GREEN)
arrow(ax, 8.45, 2.95, 8.45, 2.47, GREEN)

# 共享层（中）
box(ax, 3.85, 5.15, 2.3, 0.72, "data / features\n读取·校验·切分·变换", ec=GREY)
box(ax, 3.85, 4.05, 2.3, 0.86, "train / models_extra\nIF·LOF·LR·PCA·AE·HGB", ec=GREY)
box(ax, 3.85, 2.95, 2.3, 0.72, "evaluate\nAP·F2 阈值·区间·预算", ec=GREY)
box(ax, 3.85, 1.55, 2.3, 0.92, "config\n路径·边界·种子·网格", ec=GREY)
arrow(ax, 3.85, 5.5, 2.75, 5.5, GREY, ls="--")
arrow(ax, 3.85, 4.4, 2.75, 4.4, GREY, ls="--")
arrow(ax, 3.85, 3.3, 2.75, 3.3, GREY, ls="--")
arrow(ax, 7.25, 4.4, 6.15, 4.4, GREY, ls="--")
arrow(ax, 7.25, 3.3, 6.15, 3.3, GREY, ls="--")

# 两线衔接：发布
arrow(ax, 2.75, 1.96, 7.25, 1.96, ORANGE, lw=2.0)
ax.text(5.0, 2.12, "发布模型包（暂存→验证→切换→归档，带失败恢复）",
        ha="center", fontsize=9.5, color=ORANGE, fontweight="bold")
ax.text(5.0, 0.18, "核心计算模块零界面依赖；两线仅经 models/ 模型包衔接，界面不触发训练",
        ha="center", fontsize=9, color=GREY, style="italic")
ax.set_title("图 3-1 系统分层架构", fontsize=12)
fig.savefig(os.path.join(OUT, "fig3_1.png"))
plt.close(fig)

# ================= 图 3-2 发布事务流程 =================
fig, ax = plt.subplots(figsize=(10.4, 5.4))
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 5.4)
ax.axis("off")

steps = [
    ("① 暂存复制\n+试载验证", 0.35), ("② 备份\n当前整组", 2.05), ("③ 逐文件\n切换", 3.75),
    ("④ 归档\n旧版", 5.45), ("⑤ 写发布\n凭据", 7.15), ("⑥ manifest\n+completed", 8.85),
]
W, H, Y = 1.45, 0.95, 3.5
for i, (label, x) in enumerate(steps):
    box(ax, x, Y, W, H, label, ec=GREEN if i < 5 else BLUE, fs=9.5, bold=True)
    if i < len(steps) - 1:
        arrow(ax, x + W, Y + H / 2, steps[i + 1][1], Y + H / 2, GREEN, lw=1.5)
ax.text(5.17, 4.75, "正常路径：发布成功（凭据落盘为准）", ha="center", fontsize=10,
        color=GREEN, fontweight="bold")

# 失败恢复分支
for _, x in steps[:5]:
    arrow(ax, x + W / 2, Y, x + W / 2, 2.15, RED, ls="--", lw=1.0)
box(ax, 2.6, 1.15, 3.0, 1.0, "整组恢复发布前状态\n（异常恢复，非原子发布）", ec=RED, fs=10, bold=True)
arrow(ax, 2.6, 1.65, 1.6, 1.65, RED)
box(ax, 0.15, 1.15, 1.45, 1.0, "旧版恢复\n（备份/归档双源）", ec=RED, fs=9)
arrow(ax, 5.6, 1.65, 6.6, 1.65, RED)
box(ax, 6.6, 1.15, 1.55, 1.0, "新包移入\nrolled_back/ 留证", ec=RED, fs=9)
arrow(ax, 8.15, 1.65, 8.9, 1.65, RED)
box(ax, 8.9, 1.15, 1.35, 1.0, "再失败→\nrestore_log\nINCOMPLETE", ec=RED, fs=8.5)

# 凭据制回滚
box(ax, 3.6, 0.1, 3.0, 0.62, "⑥ 失败：按 publish_record.json 回滚（凭据一次性消费 → consumed 留证）",
    ec=ORANGE, fs=8.8)
arrow(ax, 9.575, Y, 9.575, 0.72, ORANGE, ls="--", lw=1.1)
arrow(ax, 9.575, 0.72, 6.6, 0.41, ORANGE, ls="--", lw=1.1)
ax.text(5.0, 5.12, "①–⑤ 任一步失败：models/ 不停留半新半旧，全程留证、不直接删除文件",
        ha="center", fontsize=9.5, color=RED)
ax.set_title("图 3-2 模型发布事务：六步流程与失败恢复路径", fontsize=12)
fig.savefig(os.path.join(OUT, "fig3_2.png"))
plt.close(fig)

print("已生成：fig3_1.png / fig3_2.png →", OUT)
