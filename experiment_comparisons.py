# -*- coding: utf-8 -*-
"""对比实验：分数融合、少标签 LR、冻结校准融合、HGB 监督对照、审核预算。

同预算组合（quota_list）的语义：验证集在 {纯A / 纯B / 交替} 中选分配规则，
测试集按该规则产出恰好 K 条唯一交易的名单——按"已选唯一交易数"计数，
重复命中的候选自动跳过，不会因两模型选中同一笔而短缺。
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import config
import evaluate
import models_extra
import train
from experiment_baselines import METRIC_KEYS


def rank_norm(s: np.ndarray) -> np.ndarray:
    """分数 → 本集合内百分位 [0,1]（并列取平均名次），消除各模型分数量纲差异。"""
    return rankdata(s) / len(s)


def frozen_percentile(queries: np.ndarray, calib_scores: np.ndarray) -> np.ndarray:
    """冻结分位数映射：查询分数在固定校准分布中的百分位。

    校准分布训练期一次性确定并随模型保存 → 任意单笔输入可独立评分，
    不依赖"同批数据一起排名"（按批排名口径无法逐笔服务）。
    side="right"：查询值等于校准值时计入左侧，与历史口径一致。
    """
    qs = np.sort(np.asarray(calib_scores, dtype=float))
    out = np.searchsorted(qs, np.asarray(queries, dtype=float), side="right") / len(qs)
    return np.clip(out, 0.0, 1.0)


def run_fusion(name: str, components: dict, yva, yte, scope="fusion_rank_avg"):
    """rank 归一化等权平均融合。注意：排名依赖整批数据，单笔使用无一致含义。"""
    sv = np.mean([rank_norm(v[0]) for v in components.values()], axis=0)
    st = np.mean([rank_norm(v[1]) for v in components.values()], axis=0)
    tau = evaluate.f2_threshold(yva, sv)
    m = evaluate.metrics_at(yte, st, tau)
    return dict(model=name, train_scope=scope, config="+".join(components), seed="-",
                threshold=round(tau, 6), val_ap=evaluate.ap(yva, sv),
                test_ap=evaluate.ap(yte, st), test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, st),
                fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
                **{k: m[k] for k in METRIC_KEYS})


def run_few_label_lr(Xtr, ytr, normal_mask, Xva, yva, Xte, yte, k, n_reps, seed):
    """LR 仅用 k 个训练欺诈正例（正常样本全量）+ n_reps 次预注册抽样。

    "k 标签"指 k 个训练欺诈正例，另使用了完整正常样本与验证集标签——
    预算口径与完全无监督不同，结论表述须注明。
    """
    fraud_idx = np.where(ytr == 1)[0]
    rows = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed + rep)  # 预注册种子序列，不挑选效果好的一次
        chosen = rng.choice(fraud_idx, size=k, replace=False)
        mask = normal_mask.copy()
        mask[chosen] = True
        m_lr = train.make_lr(config.SEEDS[0]).fit(Xtr[mask], ytr[mask])
        s_va = m_lr.predict_proba(Xva)[:, 1]
        s_te = m_lr.predict_proba(Xte)[:, 1]
        tau = evaluate.f2_threshold(yva, s_va)
        mm = evaluate.metrics_at(yte, s_te, tau)
        rows.append(dict(k=k, rep=rep, n_fraud_used=k, threshold=round(tau, 6),
                         val_ap=evaluate.ap(yva, s_va), test_ap=evaluate.ap(yte, s_te),
                         **{kk: mm[kk] for kk in ("alerts", "TP", "FP", "recall", "precision", "F1", "F2")}))
    return rows


def exp_fusion(components_unsup, lr_scores, yva, yte, pca_label, log=print):
    """实验 7：无监督三组件与含 LR 版本的 rank 融合（信息条件不同，分列不混比）。"""
    comp_all = dict(components_unsup, **{"LR(监督参照)": lr_scores})
    fusion_rows = [
        run_fusion("融合:IF+LOF+PCA(无监督)", components_unsup, yva, yte),
        run_fusion("融合:IF+LOF+PCA+LR(含监督信号)", comp_all, yva, yte, scope="fusion_rank_avg+lr"),
    ]
    df_fusion = pd.DataFrame(fusion_rows)
    log("\n" + df_fusion.to_string(index=False))
    return df_fusion


def exp_few_label(Xtr, ytr, normal_mask, Xva, yva, Xte, yte, log=print):
    """实验 8：k∈{10,50} × 5 次预注册抽样（种子 1000..1004，不挑选好的一次）。"""
    few_rows = []
    for k in (10, 50):
        few_rows.extend(run_few_label_lr(Xtr, ytr, normal_mask, Xva, yva, Xte, yte,
                                         k=k, n_reps=5, seed=1000))
    df_few = pd.DataFrame(few_rows)
    few_summary = df_few.groupby("k")[["val_ap", "test_ap", "recall", "precision", "F2"]].agg(["mean", "std"])
    few_summary.columns = [f"{a}_{b}" for a, b in few_summary.columns]
    few_summary = few_summary.reset_index()
    log("\n" + df_few.to_string(index=False))
    log("少标签汇总（均值）:\n" + few_summary.to_string(index=False))
    return df_few, few_summary


def exp_frozen_fusion(calib_scores, components, yva, yte, pca_row, log=print):
    """实验 10：冻结分位映射融合（逐笔独立），验证集在预注册权重网格中选优。

    停止条件：验证/测试均不优于 PCA 对照 → 保留为研究对照，不接入系统。
    口径局限：IF-full 在全量训练正常样本上拟合，校准样本对它是"见过"的数据，
    其映射偏保守（如实记录，不影响"冻结映射可逐笔独立"的机制结论）。
    """
    keys = list(components.keys())
    f_va = {k: frozen_percentile(v[0], calib_scores[k]) for k, v in components.items()}
    f_te = {k: frozen_percentile(v[1], calib_scores[k]) for k, v in components.items()}
    weight_grid = [("等权(1,1,1)", (1.0, 1.0, 1.0)), ("PCA×2(1,1,2)", (1.0, 1.0, 2.0))]
    freeze_rows = []
    for wname, ws in weight_grid:
        s_va_fz = sum(w * f_va[k] for w, k in zip(ws, keys))
        s_te_fz = sum(w * f_te[k] for w, k in zip(ws, keys))
        tau_fz = evaluate.f2_threshold(yva, s_va_fz)
        m_fz = evaluate.metrics_at(yte, s_te_fz, tau_fz)
        freeze_rows.append(dict(model=f"冻结融合·{wname}", train_scope="frozen_calib_fusion",
                                config=f"calib=10k(seed100)+w={ws}", seed=100,
                                threshold=round(tau_fz, 6), val_ap=evaluate.ap(yva, s_va_fz),
                                test_ap=evaluate.ap(yte, s_te_fz),
                                test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, s_te_fz),
                                fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
                                **{k: m_fz[k] for k in METRIC_KEYS}))
        log(f"  冻结融合 {wname}: 验证 AP={freeze_rows[-1]['val_ap']:.4f}, "
            f"测试 AP={freeze_rows[-1]['test_ap']:.4f}, F2={m_fz['F2']:.4f}")
    best_fz = max(freeze_rows, key=lambda r: r["val_ap"])
    df_freeze = pd.DataFrame(freeze_rows + [dict(pca_row, model="对照:PCA(n=24,仅V)")])
    log("冻结融合 vs PCA 对照:\n" +
        df_freeze[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_string(index=False))
    verdict = ("冻结融合优于 PCA（val_ap 与 test_ap 均更高）" if
               (best_fz["val_ap"] > pca_row["val_ap"] and best_fz["test_ap"] > pca_row["test_ap"])
               else "冻结融合不优于 PCA → 按停止条件保留为研究对照，不增加系统复杂度")
    log(f"停止条件判定: {verdict}")
    return df_freeze, verdict


def exp_hgb(Xtr, ytr, Xva, yva, Xte, yte, log=print):
    """实验 13：HGB 监督对照（完整训练集+标签，预注册网格验证集选型，记录实际迭代数）。"""
    seed = config.SEEDS[0]
    hgb_rows = []
    best_hgb = None
    for mi, lr_ in ((300, 0.1), (400, 0.05)):
        t0 = time.perf_counter()
        m_hgb = models_extra.make_hgb(mi, lr_, seed).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        sv = m_hgb.predict_proba(Xva)[:, 1]
        st = m_hgb.predict_proba(Xte)[:, 1]
        tau = evaluate.f2_threshold(yva, sv)
        m_h = evaluate.metrics_at(yte, st, tau)
        hgb_rows.append(dict(model=f"HGB({mi},{lr_})", fit_sec=round(fit_s, 2),
                             n_iter_actual=int(getattr(m_hgb, "n_iter_", mi)),
                             val_ap=evaluate.ap(yva, sv), test_ap=evaluate.ap(yte, st),
                             threshold=round(tau, 6),
                             **{k: m_h[k] for k in ("alerts", "TP", "FP", "recall", "precision", "F2")}))
        if best_hgb is None or hgb_rows[-1]["val_ap"] > best_hgb[0]:
            best_hgb = (hgb_rows[-1]["val_ap"], sv, st, tau, m_hgb)
        log(f"  HGB(max_iter={mi}, lr={lr_}): 验证 AP={hgb_rows[-1]['val_ap']:.4f}, "
            f"测试 AP={hgb_rows[-1]['test_ap']:.4f}")
    df_hgb = pd.DataFrame(hgb_rows)
    _, sv_hgb, st_hgb, tau_hgb, _ = best_hgb
    return df_hgb, sv_hgb, st_hgb, tau_hgb


def exp_review_budget(models_scores: dict, yte, log=print):
    """实验 14：固定审核预算（每万笔前 50/100 笔）下的召回对照。

    限额筛选视角：取分数前 K 条（同分可超额），报告实际告警数；
    与"验证集 F2 阈值"口径分开陈述，不混同比较。
    """
    budget_rows = []
    for name, s in models_scores.items():
        for rate in (0.005, 0.01):
            k = max(1, int(round(len(yte) * rate)))
            tau_b = float(np.sort(s)[::-1][min(k - 1, len(s) - 1)])
            mb = evaluate.metrics_at(yte, s, tau_b)
            budget_rows.append(dict(model=name, per_10k=round(rate * 10000),
                                    actual_alerts=mb["alerts"], TP=mb["TP"],
                                    recall=mb["recall"], precision=mb["precision"]))
    df_budget = pd.DataFrame(budget_rows)
    log("\n" + df_budget.to_string(index=False))
    return df_budget


def top_idx(s, k):
    return np.argsort(-s)[:k]


def quota_list(s_a, s_b, k, first="a"):
    """交替配额名单：a、b 轮流取下一个未入选的最高分，直到唯一交易数恰为 K。"""
    order_a, order_b = np.argsort(-s_a), np.argsort(-s_b)
    picked, ia, ib, turn_a = set(), 0, 0, (first == "a")
    seq = []
    while len(picked) < k and (ia < len(order_a) or ib < len(order_b)):
        cand = None
        for _ in range(2):  # 本回合至多尝试两侧各一次
            if turn_a and ia < len(order_a):
                c = int(order_a[ia]); ia += 1
                if c not in picked:
                    cand = c; break
            elif not turn_a and ib < len(order_b):
                c = int(order_b[ib]); ib += 1
                if c not in picked:
                    cand = c; break
            turn_a = not turn_a
        if cand is not None:
            picked.add(cand); seq.append(cand)
        turn_a = not turn_a
    return np.array(seq[:k])


def exp_budget_quota(pca_scores, partner_scores, yva, yte, log=print):
    """实验 18 同预算部分：验证集从 {纯PCA/纯partner/交替} 选分配，测试名单恰 K 条。

    名单长度、TP、FP 均在同一审核量 K 下报告；"增益"是相对纯 PCA 的 TP 差。
    """
    k50 = max(1, int(round(len(yte) * 0.005)))
    sv_pcv, st_pcv = pca_scores
    fraud_te_idx = set(np.where(yte == 1)[0].tolist())
    union_rows = []
    for pname, (s_va_x, s_te_x) in partner_scores.items():
        plans = {"纯PCA": top_idx(sv_pcv, k50), f"纯{pname}": top_idx(s_va_x, k50),
                 f"交替PCA-{pname}": quota_list(sv_pcv, s_va_x, k50)}
        plan_scores = {n: len(set(p.tolist()) & set(np.where(yva == 1)[0].tolist()))
                       for n, p in plans.items()}
        best_plan = max(plan_scores, key=plan_scores.get)
        exec_plans = {"纯PCA": top_idx(st_pcv, k50), f"纯{pname}": top_idx(s_te_x, k50),
                      f"交替PCA-{pname}": quota_list(st_pcv, s_te_x, k50)}
        final = exec_plans[best_plan]
        tp_pca_alone = len(set(top_idx(st_pcv, k50).tolist()) & fraud_te_idx)
        tp_f = len(set(final.tolist()) & fraud_te_idx)
        union_rows.append(dict(combo=f"PCA+{pname}", plan=best_plan, review_n=len(final),
                               TP=tp_f, FP=len(final) - tp_f,
                               TP_pca_alone=tp_pca_alone, gain=tp_f - tp_pca_alone))
        log(f"  PCA+{pname}: 验证集选出 [{best_plan}]（验证TP {plan_scores[best_plan]}/{int(yva.sum())}）"
            f"→ 测试名单 {len(final)} 条, TP {tp_f}")
    df_union = pd.DataFrame(union_rows)
    log(f"同预算 K 条名单（每万笔50，K={k50}，验证集定规则）:\n" + df_union.to_string(index=False))
    return df_union
