# -*- coding: utf-8 -*-
"""评估（evaluate.py）：AP、P/R/F1/F2、误报率、混淆矩阵、PR 曲线与 F2 阈值规则。

约定（任务书 §4.5 / 策划案 §五）：
- 排序质量用 average_precision_score 的 AP 衡量；若另算梯形积分 PR-AUC 须单独注明；
- 判定规则固定 score >= threshold；无告警时精确率按 0 处理；
- 阈值在验证集按 F2 = 5PR/(4P+R) 最大选取，并列先取误报更少者，再取较高阈值。
"""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def ap(y: np.ndarray, score: np.ndarray) -> float:
    """平均精确率 AP（average_precision_score，非梯形积分）。"""
    return float(average_precision_score(y, score))


def f2_score(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 5 * p * r / (4 * p + r)


def metrics_at(y: np.ndarray, score: np.ndarray, tau: float) -> dict:
    """给定阈值 tau 的完整指标；score >= tau 判为可疑。"""
    y = np.asarray(y)
    pred = np.asarray(score) >= tau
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


def f2_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """验证集 F2 最大阈值：向量化扫描全部候选切点，并列时误报少者、再高阈值者。"""
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(-score, kind="stable")
    s_sorted, y_sorted = score[order], y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(n_pos, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where((4 * precision + recall) > 0,
                      5 * precision * recall / np.maximum(4 * precision + recall, 1e-12), 0.0)
    # 依次按 F2 降序、FP 升序、阈值升序（取较高阈值 → 在并列组里取更大 score）
    best = np.lexsort((-s_sorted, fp, -f2))[0]
    return float(s_sorted[best])


def confusion(y, score, tau) -> dict:
    m = metrics_at(y, score, tau)
    return dict(TP=m["TP"], FP=m["FP"], FN=m["FN"], TN=m["TN"])


def pr_curve_points(y, score):
    p, r, _ = precision_recall_curve(y, score)
    return r, p


def alert_rate_curve(y, score, rates=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05)) -> list[dict]:
    """每万笔告警数与召回率的关系（Top-K 视角，无需阈值）。"""
    y = np.asarray(y)
    score = np.asarray(score)
    out = []
    for rate in rates:
        k = max(1, int(round(len(y) * rate)))
        tau = float(np.sort(score)[::-1][k - 1])
        m = metrics_at(y, score, tau)
        out.append(dict(alerts=round(rate * 10000), recall=m["recall"],
                        precision=m["precision"], threshold=tau))
    return out


def trapz_pr_auc(y, score) -> float:
    """梯形积分 PR 曲线面积（与 AP 分别命名、分别报告）。

    sklearn 的 precision_recall_curve 返回降序 recall，需反转为升序再积分。
    """
    r, p = pr_curve_points(y, score)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(p[::-1], r[::-1]))
