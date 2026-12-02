# -*- coding: utf-8 -*-
"""污染鲁棒性扩展实验（E1/E3/E5）：污染率扫描、修剪比例敏感性、污染 × 审核预算。

口径与实验 17（exp_pollution）保持一致，便于与论文表 4-12 直接对照：
- PCA / PCA-R 拟合集 = 全量训练正常样本 + 从训练期真实欺诈中按固定种子抽取的污染样本；
- 验证集只用于 F2 选阈值、审核预算名单，测试集只用于报告；验证/测试集不含污染；
- 除特别注明外，参数与实验 17 相同：n_components=26、PCA-R 3 轮 × trim=2%。

本模块不修改主实验流程，只被 exp_pollution 的扩展入口调用；所有数字写入
独立 CSV，供论文表格与图表引用。
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import evaluate
import models_extra
import train

# E1：污染率档位（相对正常样本数 169,894；0.2% = 340 条，训练欺诈仅 342 条）
SWEEP_LEVELS = (0.0, 0.0002, 0.0005, 0.001, 0.002)
SWEEP_SEEDS = (200, 201, 202)          # 与实验 17 预注册种子组一致
TRIM_LEVELS = (0.005, 0.01, 0.02, 0.05, 0.10)
BUDGETS = (10, 50, 100)                # 每万笔审核量


def _pollution_rows(fraud_train_idx, n_normal, frac, seed):
    n = int(round(n_normal * frac))
    if n == 0:
        return np.array([], dtype=int)
    return np.random.default_rng(seed).choice(fraud_train_idx, size=n, replace=False)


def _pca_scores(Xfit, Xscale, Xva, Xte):
    pca = PCA(n_components=26, random_state=42).fit(Xfit)
    rstd = models_extra.fit_whitened_resid(pca, Xscale)
    return models_extra.whitened_resid_score(pca, Xva, rstd), models_extra.whitened_resid_score(pca, Xte, rstd)


def _robust_scores(Xfit, Xva, Xte, trim=0.02, rounds=3):
    pca, kept = models_extra.fit_robust_pca(Xfit, n_components=26, rounds=rounds, trim=trim)
    rstd = models_extra.fit_whitened_resid(pca, Xfit[kept])
    return models_extra.whitened_resid_score(pca, Xva, rstd), \
        models_extra.whitened_resid_score(pca, Xte, rstd), kept


def _evaluate(yva, yte, sv, st):
    tau = evaluate.f2_threshold(yva, sv)
    m = evaluate.metrics_at(yte, st, tau)
    return dict(val_ap=evaluate.ap(yva, sv), test_ap=evaluate.ap(yte, st),
                precision=m["precision"], recall=m["recall"], F2=m["F2"], threshold=round(tau, 6))


def _top_k(s, k):
    return np.argsort(-s, kind="stable")[:k]


def exp_contamination_sweep(ctx, X_va_v, X_te_v, log=print):
    """E1：污染率 × {直接拟合 PCA, PCA-R} × 三个污染种子。

    报告每档均值/标准差；三档结论：崩塌发生在哪一段、PCA-R 是否全程平稳。
    """
    ytr, yva, yte = ctx.ytr, ctx.yva, ctx.yte
    pos = np.where(ctx.normal_mask)[0]
    fraud_idx = np.where(ytr == 1)[0]
    rows = []
    for frac in SWEEP_LEVELS:
        for seed in SWEEP_SEEDS:
            poll = _pollution_rows(fraud_idx, len(pos), frac, seed)
            sel = np.concatenate([pos, poll])
            Xfit = ctx.Xtr[sel]
            direct = _evaluate(yva, yte, *_pca_scores(Xfit, Xfit, X_va_v, X_te_v))
            rows.append(dict(model="PCA(n=26)", frac=frac, seed=seed, n_mixed=len(poll), **direct))
            sv_r, st_r, kept = _robust_scores(Xfit, X_va_v, X_te_v)
            robust = _evaluate(yva, yte, sv_r, st_r)
            rows.append(dict(model="PCA-R(3×2%)", frac=frac, seed=seed, n_mixed=len(poll),
                             kept_fraud=int((ytr[sel][kept] == 1).sum()), **robust))
        for model in ("PCA(n=26)", "PCA-R(3×2%)"):
            sub = [r for r in rows if r["model"] == model and r["frac"] == frac]
            log(f"  污染 {frac*100:.2f}% {model}: 测试 AP "
                + " / ".join(f"{r['test_ap']:.4f}" for r in sub)
                + f"（均值 {np.mean([r['test_ap'] for r in sub]):.4f}，SD {np.std([r['test_ap'] for r in sub]):.4f}）")
    df = pd.DataFrame(rows)
    return df


def summarize_sweep(df):
    """把逐种子结果汇总成论文表：每档均值与种子离散（含最小/最大值）。"""
    out = []
    for (model, frac), g in df.groupby(["model", "frac"], sort=False):
        ap = g["test_ap"].to_numpy()
        out.append(dict(model=model, frac=frac, n_mixed=int(g["n_mixed"].iloc[0]), n_seeds=len(g),
                        test_ap_mean=round(float(ap.mean()), 4), test_ap_sd=round(float(ap.std()), 4),
                        test_ap_min=round(float(ap.min()), 4), test_ap_max=round(float(ap.max()), 4),
                        kept_fraud_mean=round(float(g["kept_fraud"].mean()), 1) if "kept_fraud" in g else None))
    return pd.DataFrame(out)


def exp_trim_sensitivity(ctx, X_va_v, X_te_v, log=print):
    """E3：PCA-R 修剪比例 × {干净, 0.1% 污染}，固定种子 200。

    回答"2% 这个参数从哪来、敏感不敏感"：给出干净场景与污染场景两条曲线。
    """
    ytr, yva, yte = ctx.ytr, ctx.yva, ctx.yte
    pos = np.where(ctx.normal_mask)[0]
    fraud_idx = np.where(ytr == 1)[0]
    poll = _pollution_rows(fraud_idx, len(pos), 0.001, 200)
    rows = []
    for scene, sel in (("干净", pos), ("0.1% 污染", np.concatenate([pos, poll]))):
        Xfit = ctx.Xtr[sel]
        for trim in TRIM_LEVELS:
            sv, st, kept = _robust_scores(Xfit, X_va_v, X_te_v, trim=trim)
            m = _evaluate(yva, yte, sv, st)
            rows.append(dict(scene=scene, trim=trim, n_fit=len(sel), kept_fraud=int((ytr[sel][kept] == 1).sum()), **m))
            log(f"  {scene} trim={trim*100:.1f}%: 测试 AP {m['test_ap']:.4f}")
    return pd.DataFrame(rows)


def exp_budget_under_contamination(ctx, X_va_v, X_te_v, log=print):
    """E5：污染率 × 审核预算（每万笔 10/50/100 条），名单在验证集上定规则、测试集执行。

    两份对照：
    - F2 阈值口径：按验证集 F2 选出的阈值在测试集上实际产生多少告警；若告警数超过
      预算，模拟人工按分数从高到低复核前 K 条时能抓到的欺诈数（不超过告警数，
      不把低于阈值的未标记交易算进审核名单）；
    - 预算口径：直接取分数最高的 K 条（名单恰为 K 条），报告其中真实欺诈数。
    污染率档位取 0 / 0.05% / 0.1% / 0.2%，种子 200；PCA 与 PCA-R 各报一行。
    """
    ytr, yva, yte = ctx.ytr, ctx.yva, ctx.yte
    pos = np.where(ctx.normal_mask)[0]
    fraud_idx = np.where(ytr == 1)[0]
    fraud_te = set(np.where(yte == 1)[0].tolist())
    rows = []
    for frac in (0.0, 0.0005, 0.001, 0.002):
        poll = _pollution_rows(fraud_idx, len(pos), frac, 200)
        sel = np.concatenate([pos, poll])
        Xfit = ctx.Xtr[sel]
        variants = {"PCA(n=26)": _pca_scores(Xfit, Xfit, X_va_v, X_te_v)[:2],
                    "PCA-R(3×2%)": _robust_scores(Xfit, X_va_v, X_te_v)[:2]}
        for model, (sv, st) in variants.items():
            tau = evaluate.f2_threshold(yva, sv)
            within = np.where(st >= tau)[0]
            alerts = int(len(within))
            for per_10k in BUDGETS:
                k = max(1, int(round(len(yte) * per_10k / 10000)))
                f2_list = within[np.argsort(-st[within], kind="stable")][:min(k, alerts)]
                budget_list = _top_k(st, k)
                tp_f2 = len(set(f2_list.tolist()) & fraud_te)
                tp_budget = len(set(budget_list.tolist()) & fraud_te)
                rows.append(dict(model=model, frac=frac, n_mixed=len(poll), budget_per_10k=per_10k, k=k,
                                 f2_threshold_alerts=alerts,
                                 f2_alerts_within_budget=tp_f2,
                                 budget_tp=tp_budget,
                                 budget_precision=round(tp_budget / max(1, len(budget_list)), 4)))
            log(f"  污染 {frac*100:.2f}% {model}: F2 阈值下告警 {alerts} 条；"
                + "；".join(f"预算 {r['budget_per_10k']}/万 → TP {r['budget_tp']}/{r['k']}"
                            for r in rows if r["model"] == model and r["frac"] == frac))
    return pd.DataFrame(rows)
