# -*- coding: utf-8 -*-
"""论文第 4 章补图（图 4-5 至 4-10）：全部读取冻结 run 的 results CSV，只读不写 run。

输出：本目录 fig4_5.png ... fig4_10.png（300 DPI，中文标签，黑白打印友好：线型+标记区分）。
数据来源与《论文第4章_实验与分析_草稿.md》图表清单一一对应。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))), "outputs", "runs", "20261106_201533_b7e883d6")
RES = os.path.join(RUN, "results")
OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Songti SC", "Arial Unicode MS", "Heiti SC"],
    "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9.5, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3,
})
R = lambda name: pd.read_csv(os.path.join(RES, name))

# ---------------- 图 4-5 V-only 选维曲线 ----------------
df = R("pca_v_dim_grid.csv")
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(df["config"].str.extract(r"(\d+)").astype(int)[0], df["val_ap"],
        "o--", color="#1f77b4", label="验证集 AP（选型依据）")
ax.plot(df["config"].str.extract(r"(\d+)").astype(int)[0], df["test_ap"],
        "s-", color="#d62728", label="测试集 AP")
ax.scatter([26], [df.loc[df["config"].str.contains("26"), "test_ap"].iloc[0]],
           s=90, facecolor="none", edgecolor="#d62728", linewidths=1.6, zorder=5)
ax.annotate("n=26（验证集选出）", xy=(26, 0.725), xytext=(17.5, 0.44),
            arrowprops=dict(arrowstyle="->", lw=0.9))
ax.set_xlabel("保留主成分数 n_components")
ax.set_ylabel("AP")
ax.set_xticks([8, 12, 16, 20, 24, 26])
ax.set_ylim(0, 0.85)
ax.legend(loc="upper left")
ax.set_title("仅 V 特征 PCA 的维数选择曲线")
fig.savefig(os.path.join(OUT, "fig4_5.png"))
plt.close(fig)

# ---------------- 图 4-6 训练污染敏感度 ----------------
df = R("train_pollution.csv")
x = [0.0, 0.05, 0.1]
series = {"PCA(n=26,标准化)": ("o-", "#d62728"), "PCA-R(迭代修剪)": ("s-", "#1f77b4"),
          "IF-full": ("^--", "#2ca02c"), "AE(8维,seed42)": ("v--", "#9467bd")}
fig, ax = plt.subplots(figsize=(6.4, 4))
for model, (style, color) in series.items():
    g = df[df["model"] == model].sort_values("n_fraud_mixed")
    ax.plot(x, g["test_ap"], style, color=color, label=model, markersize=6)
ax.set_yscale("log")
ax.set_xlabel("训练集混入欺诈比例（%）")
ax.set_ylabel("测试 AP（对数刻度）")
ax.set_xticks(x)
ax.legend(loc="center left", fontsize=9)
ax.set_title("训练污染比例对各方法测试 AP 的影响")
for xi, txt in zip(x, ["0.728", "0.590", "0.005"]):
    ax.annotate(txt, xy=(xi, float(df[(df["model"] == "PCA(n=26,标准化)") &
                                      (df["n_fraud_mixed"] == ({0: 0, 1: 85, 2: 170}[x.index(xi)]))]
                                      ["test_ap"].iloc[0])),
                xytext=(0, -14), textcoords="offset points", fontsize=8.5,
                color="#d62728", ha="center")
fig.savefig(os.path.join(OUT, "fig4_6.png"))
plt.close(fig)

# ---------------- 图 4-7 审核预算召回对照 ----------------
df = R("review_budget.csv")
sel = {"LR(监督参照)": "LR（监督）", "HGB(监督)": "HGB（监督）",
       "AE(普通AE,seed52)": "AE（seed52）",
       "PCA-V标准化残差(n=26)": "PCA（标准化残差）", "LOF-20k": "LOF-20k"}
fig, ax = plt.subplots(figsize=(7.2, 4.2))
import numpy as np
xs = np.arange(len(sel))
for i, (per, label, color) in enumerate([(50, "每万笔审核前 50 笔", "#1f77b4"),
                                         (100, "每万笔审核前 100 笔", "#ff7f0e")]):
    vals = [df[(df["model"] == k) & (df["per_10k"] == per)]["recall"].iloc[0]
            for k in sel]
    bars = ax.bar(xs + (i - 0.5) * 0.36, vals, 0.34, label=label, color=color)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
ax.set_xticks(xs)
ax.set_xticklabels(sel.values(), fontsize=9.5)
ax.set_ylabel("召回率")
ax.set_ylim(0, 1.0)
ax.legend(loc="upper right")
ax.set_title("相同人工审核预算下的召回率对照（同分整组命中，实际告警可超额）")
fig.savefig(os.path.join(OUT, "fig4_7.png"))
plt.close(fig)

# ---------------- 图 4-8 分段 AP 稳定性 ----------------
df = R("pca_time_stability.csv")
fig, ax = plt.subplots(figsize=(6.4, 4))
for model, style, color in [("PCA(n=24)", "o--", "#7f7f7f"),
                            ("PCA(n=26)", "s-", "#1f77b4"),
                            ("PCA(n=26,标准化残差)", "^-", "#d62728")]:
    g = df[df["model"] == model].sort_values("segment")
    ax.plot(g["segment"], g["seg_ap"], style, color=color, label=model, markersize=6)
ax.set_xlabel("测试集时间段（按 Time 等宽 4 段）")
ax.set_ylabel("分段 AP")
ax.set_xticks([1, 2, 3, 4])
ax.set_ylim(0, 1.0)
ax.legend(loc="lower left")
ax.set_title("PCA 家族分时间段排序质量（段 4 全体回落，提示时间漂移）")
fig.savefig(os.path.join(OUT, "fig4_8.png"))
plt.close(fig)

# ---------------- 图 4-9 数据量-性能曲线 ----------------
df = R("data_scaling.csv")
fig, ax = plt.subplots(figsize=(6.4, 4))
x = df["n_train"]
ax.plot(x, df["test_ap"], "o-", color="#d62728", label="测试 AP（左轴）")
ax.set_xscale("log")
ax.set_xlabel("正常训练样本量（对数刻度）")
ax.set_ylabel("测试 AP")
ax.set_ylim(0.70, 0.75)
ax2 = ax.twinx()
ax2.plot(x, df["F2"], "s--", color="#1f77b4", label="F2（右轴）")
ax2.set_ylabel("F2")
ax2.set_ylim(0.70, 0.78)
ax2.grid(False)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower right")
ax.set_title("正常训练样本量与性能（模型 7.2 KB，拟合 <0.02 s）")
ax.set_xticks(x)
ax.set_xticklabels(["5,000", "20,000", "50,000", "169,894"])
fig.savefig(os.path.join(OUT, "fig4_9.png"))
plt.close(fig)

# ---------------- 图 4-10 少标签曲线 ----------------
df = R("few_label_summary.csv")
fig, ax = plt.subplots(figsize=(6.4, 4))
k = df["k"].to_numpy()
mean, std = df["test_ap_mean"].to_numpy(), df["test_ap_std"].to_numpy()
ax.errorbar(k, mean, yerr=std, fmt="o-", color="#1f77b4", capsize=4,
            markersize=6, label="少标签 LR（5 次预注册抽样，均值±标准差）")
ax.scatter([342], [0.7430], marker="*", s=140, color="#d62728", zorder=5,
           label="全标签 LR（342 个欺诈标签）")
ax.axhline(0.6950, color="#2ca02c", ls="--", lw=1.2)
ax.annotate("无监督最佳 PCA(n=24,仅V)：AP 0.695", xy=(12, 0.695), xytext=(12, 0.638),
            fontsize=9, color="#2ca02c")
ax.set_xlabel("训练欺诈标签数 k")
ax.set_ylabel("测试 AP")
ax.set_ylim(0.3, 0.82)
ax.set_xticks([10, 50, 342])
ax.legend(loc="lower right")
ax.set_title("少标签监督的性能-标注预算曲线")
fig.savefig(os.path.join(OUT, "fig4_10.png"))
plt.close(fig)

print("已生成：fig4_5/4_6/4_7/4_8/4_9/4_10.png →", OUT)
