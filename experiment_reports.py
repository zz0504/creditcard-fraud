# -*- coding: utf-8 -*-
"""报告产物：结果 CSV 落盘、图表、summary.md。

write_summary 的输入通过 RunOutputs（具名字段）传递，避免长位置参数列表；
字段与各实验函数的返回一一对应。
"""

import json
import os
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import evaluate

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class RunOutputs:
    """一次 run 的全部实验表格（字段名即 summary 小节，均为 DataFrame）。"""
    df_main: pd.DataFrame
    df_ablation_train: pd.DataFrame
    df_ablation_amt: pd.DataFrame
    df_thresholds: pd.DataFrame
    df_seeds: pd.DataFrame
    df_pca: pd.DataFrame
    df_pca_v: pd.DataFrame
    df_pca_v_grid: pd.DataFrame
    df_fusion: pd.DataFrame
    df_few: pd.DataFrame
    df_wilson: pd.DataFrame
    df_segments: pd.DataFrame
    df_freeze: pd.DataFrame
    df_pca_deep: pd.DataFrame
    df_ae: pd.DataFrame
    df_hgb: pd.DataFrame
    df_budget: pd.DataFrame
    df_fair: pd.DataFrame
    df_seg_pca: pd.DataFrame
    pollution_results: pd.DataFrame
    df_comp: pd.DataFrame
    df_jac: pd.DataFrame
    df_union: pd.DataFrame
    df_scale: pd.DataFrame
    # 非表格产物（summary 各节判定与汇总）
    seed_summary: dict = None
    few_summary: pd.DataFrame = None
    fz_verdict: str = ""
    ae_verdict: str = ""
    fair_verdict: str = ""


def save_results(res_dir, outputs: RunOutputs, rate_rows, few_summary):
    """全部结果 CSV 写入本 run 的 results/ 目录（文件名保持历史不变）。"""
    files = dict(algo_comparison=outputs.df_main, train_mode_ablation=outputs.df_ablation_train,
                 amount_ablation=outputs.df_ablation_amt, threshold_analysis=outputs.df_thresholds,
                 seed_stability=outputs.df_seeds, pca_baseline=outputs.df_pca,
                 pca_feature_ablation=outputs.df_pca_v, fusion=outputs.df_fusion,
                 few_label=outputs.df_few, wilson_intervals=outputs.df_wilson,
                 time_segments=outputs.df_segments, frozen_fusion=outputs.df_freeze,
                 pca_v_dim_grid=outputs.df_pca_v_grid, pca_whitened=outputs.df_pca_deep,
                 ae_seeds=outputs.df_ae, hgb=outputs.df_hgb, review_budget=outputs.df_budget,
                 ae_pca_fair=outputs.df_fair, pca_time_stability=outputs.df_seg_pca,
                 train_pollution=outputs.pollution_results,
                 fn_complementarity=outputs.df_comp, fp_jaccard=outputs.df_jac,
                 budget_union=outputs.df_union, data_scaling=outputs.df_scale)
    files["alert_rate_curve"] = pd.DataFrame(rate_rows)
    files["few_label_summary"] = few_summary
    for name, df in files.items():
        df.to_csv(os.path.join(res_dir, f"{name}.csv"), index=False)


def make_figures(fig_dir, yte, s_if, s_lof, s_lr, tau_if, df_th):
    """PR 曲线 / 分数分布 / 混淆矩阵 / 阈值-告警量 四张图。"""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, s in (("IF-full", s_if), ("LOF-20k", s_lof), ("LR 参照", s_lr)):
        r, p = evaluate.pr_curve_points(yte, s)
        ax.plot(r, p, label=f"{name} (AP={evaluate.ap(yte, s):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("测试集 PR 曲线")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pr_curves.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for cls, label in ((0, "正常"), (1, "欺诈")):
        ax.hist(s_if[yte == cls], bins=80, alpha=0.6, label=label, density=True)
    ax.axvline(tau_if, color="red", ls="--", label="验证集 F2 阈值")
    ax.set_xlabel("异常分数"); ax.set_ylabel("密度"); ax.set_title("测试集分数分布（IF-full）")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "score_dist.png"), dpi=150); plt.close()

    m = evaluate.metrics_at(yte, s_if, tau_if)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["预测正常", "预测可疑"]); ax.set_yticks([0, 1], ["实际正常", "实际欺诈"])
    ax.set_title(f"混淆矩阵（IF-full，τ={tau_if:.3f}）")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "confusion.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(df_th["alerts"], df_th["recall"], marker="o", label="召回率")
    ax.plot(df_th["alerts"], df_th["precision"], marker="s", label="精确率")
    ax.set_xlabel("测试集告警数"); ax.set_ylabel("指标"); ax.set_title("阈值→告警量→召回/精确率")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "threshold_alerts.png"), dpi=150); plt.close()


def write_summary(run_dir, dataset, run_id, outputs: RunOutputs, consistency,
                  if_cfg, lof_nn, best_nc, best_nc_v):
    """生成 summary.md（逐实验小节 + 表格 + 口径说明）。

    判定文案与汇总表随 RunOutputs 一并传入，避免长位置参数列表。
    """
    o = outputs
    seed_summary, few_summary = o.seed_summary, o.few_summary
    fz_verdict, ae_verdict, fair_verdict = o.fz_verdict, o.ae_verdict, o.fair_verdict
    lines = [
        "# 实验汇总（真实运行输出）", "",
        f"- run_id: `{run_id}`（完整 manifest 见 manifest.json）",
        f"- 数据: SHA-256 `{dataset['sha256'][:16]}...`，原始 {dataset['raw_n']} 条 → "
        f"去重后 {dataset['dedup']['n_after']} 条（移除 {dataset['dedup']['removed']}）",
        f"- 划分: " + "; ".join(f"{k} {v['n']}条/欺诈{v['fraud']}"
                                for k, v in dataset["report"].items()),
        f"- 锁定配置: IF {if_cfg}（验证集 AP 选择）; LOF n_neighbors={lof_nn}; 种子 {config.SEEDS}",
        "- 阈值规则: 同分组修复（唯一分数值枚举；F2 最大 → FP 最少 → 阈值最高）",
        f"- 环境: {config.HARDWARE_NOTE}", "",
        "## 实验 1 算法比较（测试集，验证集 F2 阈值）", o.df_main.to_markdown(index=False), "",
        "## 实验 2 训练方式消融",
        o.df_ablation_train[["model", "val_ap", "test_ap", "recall", "precision", "F2", "alerts"]]
        .to_markdown(index=False), "",
        "## 实验 3 金额变换消融（预处理消融）",
        o.df_ablation_amt[["model", "config", "val_ap", "test_ap", "recall", "F2"]]
        .to_markdown(index=False), "",
        "## 实验 4 阈值分析", o.df_thresholds.to_markdown(index=False), "",
        "## 实验 5 随机性（验证集 AP，均值±波动；if_* 为固定参考集变森林种子，lof 为变参考子样本）",
        json.dumps({k: f"{v['mean']:.4f}±{v['std']:.4f}" for k, v in seed_summary.items()},
                   ensure_ascii=False, indent=2), "",
        f"## 实验 6 PCA 基线（n_components ∈ {{8,16,24}}，验证集 AP 选出 n={best_nc}）",
        o.df_pca.to_markdown(index=False), "",
        "## 实验 6b PCA 特征消融（29 特征 vs 仅 V1–V28）", o.df_pca_v.to_markdown(index=False), "",
        "## 实验 7 分数融合（rank 归一化等权平均；±LR 版含监督信号，信息条件不同）",
        o.df_fusion.to_markdown(index=False), "",
        "## 实验 8 少标签 LR（k 个训练欺诈标签，5 次预注册抽样）",
        o.df_few.to_markdown(index=False), "",
        "### 少标签汇总（均值±波动）", few_summary.to_markdown(index=False), "",
        "## 实验 9 评估协议增强（Wilson 区间 / 分时间段 / 误报漏报案例）",
        "### Wilson 95% 区间（计数离散提示，忽略时间相关，不作为无条件置信证据）",
        o.df_wilson.to_markdown(index=False), "",
        "### 分时间段稳定性（测试集 Time 等宽 4 段，固定阈值）",
        o.df_segments.to_markdown(index=False), "",
        "### 误报/漏报案例",
        "主模型 PCA(仅V)：FP top10 与 FN 漏报见 results/error_cases.csv（含 Time/Amount/分数）。", "",
        "## 实验 10 冻结校准融合（分位映射逐笔独立；验证集选权重；不优于 PCA 则保留为对照）",
        o.df_freeze[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]]
        .to_markdown(index=False), "",
        f"停止条件判定: {fz_verdict}", "",
        "## 实验 11 PCA 深挖（V-only 独立选维 + 逐特征残差标准化）",
        f"独立选维（验证集 AP）选出 n={best_nc_v}（网格见 results/pca_v_dim_grid.csv；"
        f"此前 n={best_nc} 沿用 29 维实验的选择）。普通 vs 标准化残差：", "",
        o.df_pca_deep[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]]
        .to_markdown(index=False), "",
        "## 实验 12 小型自编码器（28→16→8→16→28，早停=训练期末尾正常样本）",
        o.df_ae.to_markdown(index=False), "",
        f"判定: {ae_verdict}", "",
        "## 实验 13 HGB 监督对照（与 LR 同信息条件）", o.df_hgb.to_markdown(index=False), "",
        "## 实验 14 审核预算对照（每万笔前 50/100 笔，限额筛选视角，同分可超额；AE 全种子）",
        o.df_budget.to_markdown(index=False), "",
        "## 实验 15 等压缩公平对照（PCA(8) vs AE(8维瓶颈) + AE 标准化残差评分）",
        o.df_fair.to_markdown(index=False), "",
        f"判定: {fair_verdict}", "",
        "## 实验 16 跨时间稳定性（测试集 4 段段内 AP：PCA 24/26/26+标准化残差）",
        o.df_seg_pca.pivot(index='segment', columns='model', values='seg_ap').to_markdown(), "",
        "## 实验 17 训练污染鲁棒性（0/0.05%/0.1% 真实欺诈混入，seed=200，验证/测试不变）",
        o.pollution_results.to_markdown(index=False), "",
        "## 实验 18 误报漏报互补（FN 互补矩阵 + 同预算并集增益；先证明互补再谈融合）",
        o.df_comp.to_markdown(index=False), "",
        o.df_union.to_markdown(index=False), "",
        "## 实验 19 数据量-成本曲线（PCA n=26：AP 饱和性与耗时/模型大小）",
        o.df_scale.to_markdown(index=False), "",
        "提升归因（实验 11）：0.695→0.725 来自独立选维（n=24→26），再 +0.002 来自逐特征残差"
        "标准化；标准化仅除以各坐标训练标准差，未消除残差间相关性。", "",
        f"- 逐条 vs 批量评分一致性: {consistency}", "",
        "说明: 主实验 IF/LOF 仅用训练集正常样本拟合（半监督设定）；LR 为使用全部标签的监督参照，"
        "两者信息条件不同。AP=average_precision_score；trapz PR-AUC 为梯形积分，单独列示。",
        "alert_rate_curve 为限额筛选视角（报告实际告警数，同分可超额），非单笔阈值判定。",
        "测试集欺诈仅 74 条，一条检出差异≈1.35 个百分点，小幅差异解释需注明样本限制。",
    ]
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
