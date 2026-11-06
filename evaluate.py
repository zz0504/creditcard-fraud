# -*- coding: utf-8 -*-
"""评估（evaluate.py）：AP、P/R/F1/F2、误报率、混淆矩阵、PR 曲线与 F2 阈值规则。

约定（任务书 §4.5 / 策划案 §五）：
- 排序质量用 average_precision_score 的 AP 衡量；若另算梯形积分 PR-AUC 须单独注明；
- 判定规则固定 score >= threshold；无告警时精确率按 0 处理；
- 阈值在验证集按 F2 = 5PR/(4P+R) 最大选取，并列先取误报更少者，再取较高阈值。

v1.1 修复（优化方案 §二.1 / §四.1）：
- f2_threshold：候选只在唯一分数组末尾计算（实际判定 score >= tau 会命中整组同分
  记录，排序中间位置的 cumsum 是不可达状态）；并列按 F2 最大 → FP 最少 → 阈值最高
  决策；含"不发告警"候选；空数组、非有限分数、无正样本在入口拒绝；
- alert_rate_curve：报告实际告警数（Top-K 同分时会超额），标注为限额筛选视角。
"""

import math

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def _assert_inputs(y, score) -> tuple[np.ndarray, np.ndarray]:
    """入口统一防护：非空、形状一致、分数有限、标签为 0/1。"""
    y = np.asarray(y)
    score = np.asarray(score)
    if y.size == 0 or score.size == 0:
        raise ValueError("输入数组为空")
    if y.shape != score.shape:
        raise ValueError(f"y 与 score 形状不一致: {y.shape} vs {score.shape}")
    if not np.all(np.isfinite(score)):
        raise ValueError("score 含 NaN/Inf 等非有限值")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y 必须为 0/1 标签")
    return y, score


def ap(y, score) -> float:
    """平均精确率 AP（average_precision_score，非梯形积分）。"""
    y, score = _assert_inputs(y, score)
    return float(average_precision_score(y, score))


def f2_score(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 5 * p * r / (4 * p + r)


def metrics_at(y, score, tau) -> dict:
    """给定阈值 tau 的完整指标；score >= tau 判为可疑。"""
    y = np.asarray(y)
    score = np.asarray(score)
    pred = score >= float(tau)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return dict(threshold=float(tau), alerts=int(pred.sum()), TP=tp, FP=fp, FN=fn, TN=tn,
                precision=precision, recall=recall, F1=f1, F2=f2_score(precision, recall),
                FPR=fp / (fp + tn) if (fp + tn) else 0.0)


def f2_threshold(y, score) -> float:
    """验证集 F2 最大阈值（v1.1：按完整同分组计算，向量化 O(n log n)）。

    候选 = 每个唯一分数值（按 score >= tau 实际命中的整组计 TP/FP）
         + "不发告警"候选（F2=0、FP=0，n_pos>0 时不可能胜出，仅为规则完备）。
    决策顺序：F2 最大 → FP 最少 → 阈值最高。

    反例（优化方案 §二.1）：y=[1,1,0×9], score=[2,1×10]
      τ=2: TP=1,FP=0 → F2≈0.5556；τ=1: TP=2,FP=8 → F2≈0.5556
      F2 并列取 FP 少者 → 返回 2.0。
    """
    y, score = _assert_inputs(y, score)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("验证集无正样本：F2 阈值无意义，不得解释为有效最优阈值")

    order = np.argsort(-score, kind="stable")
    s_sorted, y_sorted = score[order], y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    # 组末位置：排序后每个唯一分数的最后一条（该组此时才被 score>=tau 完整纳入）
    ends = np.empty(len(s_sorted), dtype=bool)
    ends[-1] = True
    ends[:-1] = s_sorted[:-1] != s_sorted[1:]
    tau_g = s_sorted[ends]
    tp_g, fp_g = tp[ends].astype(float), fp[ends].astype(float)
    precision = tp_g / np.maximum(tp_g + fp_g, 1.0)
    recall = tp_g / n_pos
    denom = 4 * precision + recall
    f2_g = np.where(denom > 0, 5 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    f2_g = np.round(f2_g, 12)  # 消除浮点尾差，保证并列判定与逐项枚举一致
    # 追加“不发告警”候选
    tau_g = np.append(tau_g, np.inf)
    fp_g = np.append(fp_g, 0.0)
    f2_g = np.append(f2_g, 0.0)
    # 依次按 F2 降序、FP 升序、阈值降序，取第一个
    best = np.lexsort((-tau_g, fp_g, -f2_g))[0]
    best_tau = float(tau_g[best])
    if not np.isfinite(best_tau):
        raise ValueError("全部候选 F2=0，无有效阈值")
    return best_tau


def confusion(y, score, tau) -> dict:
    m = metrics_at(y, score, tau)
    return dict(TP=m["TP"], FP=m["FP"], FN=m["FN"], TN=m["TN"])


def pr_curve_points(y, score):
    y, score = _assert_inputs(y, score)
    p, r, _ = precision_recall_curve(y, score)
    return r, p


def alert_rate_curve(y, score, rates=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05)) -> list[dict]:
    """每万笔告警量与召回/精确率的关系（v1.1：报告实际告警数）。

    k = round(n*rate) 位置截断后，同分记录会整组命中，实际告警数可超过 k。
    本曲线是限额筛选（Top-K）视角，不等价于单笔 score>=tau 的阈值判定。
    """
    y, score = _assert_inputs(y, score)
    n = len(y)
    desc = np.sort(score)[::-1]
    out = []
    for rate in rates:
        k = max(1, int(round(n * rate)))
        tau = float(desc[min(k - 1, n - 1)])
        m = metrics_at(y, score, tau)
        out.append(dict(
            target_alerts=round(rate * 10000),
            actual_alerts=m["alerts"],
            actual_per_10k=round(m["alerts"] / n * 10000, 2),
            recall=m["recall"], precision=m["precision"], threshold=tau,
            note="限额筛选视角，同分时实际告警可超额",
        ))
    return out


def trapz_pr_auc(y, score) -> float:
    """梯形积分 PR 曲线面积（与 AP 分别命名、分别报告）。

    sklearn 的 precision_recall_curve 返回降序 recall，需反转为升序再积分。
    """
    r, p = pr_curve_points(y, score)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(p[::-1], r[::-1]))


# ---------------- 评估协议增强（策划书 2026-11-05 §四方向三） ----------------

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 95% 区间（默认 z=1.96）。

    用于 precision/recall 的离散度提示。口径注明：测试集为时间序列数据，
    该区间忽略样本间时间相关，仅反映"一条检出差异≈1/n 的计数离散"，
    不作为无条件置信证据。
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def time_segments(times, n_segments: int = 4) -> list[tuple[float, float]]:
    """按时间等宽切段（左闭右开衔接，末段闭合），用于分时间段稳定性分析。"""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        raise ValueError("时间为空数组")
    lo, hi = float(t.min()), float(t.max())
    if lo == hi:
        return [(lo, hi)]
    width = (hi - lo) / n_segments
    segs = [(lo + i * width, lo + (i + 1) * width) for i in range(n_segments)]
    segs[-1] = (segs[-1][0], hi + 1e-9)  # 末段闭合，覆盖最大值
    return segs
