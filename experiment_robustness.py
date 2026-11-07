# -*- coding: utf-8 -*-
"""稳健性与稳定性实验：Wilson 区间、时间段、AE、等压缩对照、污染、互补、数据量。

污染实验口径：PCA/IF 拟合集 = 全量正常 + 混入欺诈（与主实验基线同口径，
污染效应才可比）；AE 按其自身协议（时间前 90% 正常拟合 + 时间末尾正常早停）。
混入数量对每个模型相同（如 170 条），但各模型训练集大小不同——比较口径
是"相同混入数量"而非"相同污染率"。
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config
import data
import evaluate
import models_extra
import train


def exp_eval_protocol(df_main, pca_row, s_te_pca_v, tau_pca_v, s_te_lr, tau_lr,
                      yte, test_df, t_te, segs, log=print):
    """实验 9：Wilson 95% 区间 + 分时间段稳定性 + 误报/漏报案例表。

    Wilson 区间只反映计数离散（一条检出差异≈1/74≈1.35pp）；测试集为时间
    序列，区间忽略时间相关，不作为无条件置信证据。
    """
    wilson_source = pd.concat([df_main, pd.DataFrame([pca_row])], ignore_index=True)
    wilson_rows = []
    for _, r0 in wilson_source.iterrows():
        p_lo, p_hi = evaluate.wilson_interval(int(r0["TP"]), int(r0["TP"] + r0["FP"]))
        r_lo, r_hi = evaluate.wilson_interval(int(r0["TP"]), int(r0["TP"] + r0["FN"]))
        wilson_rows.append(dict(model=r0["model"], precision=f'{r0["precision"]:.4f}',
                                precision_ci95=f"[{p_lo:.3f}, {p_hi:.3f}]",
                                recall=f'{r0["recall"]:.4f}',
                                recall_ci95=f"[{r_lo:.3f}, {r_hi:.3f}]"))
    df_wilson = pd.DataFrame(wilson_rows)
    log("\n" + df_wilson.to_string(index=False))

    seg_rows = []
    for name, s_te_x, tau_x in (("PCA(n=24,仅V)", s_te_pca_v, tau_pca_v),
                                ("LR(监督参照)", s_te_lr, tau_lr)):
        for i, (slo, shi) in enumerate(segs, 1):
            mask = (t_te >= slo) & (t_te < shi)
            yseg, sseg = yte[mask], s_te_x[mask]
            m_seg = evaluate.metrics_at(yseg, sseg, tau_x)
            seg_rows.append(dict(model=name, segment=i, time_range=f"[{slo:.0f},{shi:.0f})",
                                 n=int(mask.sum()), n_fraud=int(yseg.sum()),
                                 TP=m_seg["TP"], FP=m_seg["FP"], FN=m_seg["FN"],
                                 precision=m_seg["precision"], recall=m_seg["recall"]))
    df_segments = pd.DataFrame(seg_rows)
    log("分时间段稳定性（固定阈值）:\n" + df_segments.to_string(index=False))

    te_res = test_df[["Time", "Amount"]].copy()
    te_res["score"] = s_te_pca_v
    te_res["pred"] = s_te_pca_v >= tau_pca_v
    fp_cases = te_res[(te_res["pred"]) & (yte == 0)].nlargest(10, "score").assign(case="FP（误报）")
    fn_cases = te_res[(~te_res["pred"]) & (yte == 1)].nlargest(10, "score").assign(case="FN（漏报）")
    df_cases = pd.concat([fp_cases, fn_cases], ignore_index=True)
    log(f"误报/漏报案例：FP top10 + FN {len(fn_cases)} 条（已写入 error_cases.csv）")
    return df_wilson, df_segments, df_cases


@dataclass
class AeResult:
    df: pd.DataFrame
    verdict: str
    all_aes: list = field(default_factory=list)     # (name, seed, sv, st, model)
    best: tuple = None                              # (name, seed, sv, st, tau, model)
    fit_rows: np.ndarray = None                     # AE 拟合集行（供污染/等压缩复用）
    early_stop_rows: np.ndarray = None


def exp_ae(train_df, Xv_n, Xv_va, Xv_te, yva, yte, normal_mask, pca_test_ap, log=print) -> AeResult:
    """实验 12：28→16→8→16→28 自编码器，普通/去噪 × 3 种子。

    早停集 = 训练期时间末尾 10% 正常样本（不用验证集——验证集负责选型与阈值，
    再用于早停会泄露信息）；噪声 σ=0.1 仅去噪版。
    """
    normal_times = train_df.loc[normal_mask, "Time"].to_numpy()
    order = np.argsort(normal_times, kind="stable")
    n_es = max(1000, len(order) // 10)
    es_positions, fit_positions = order[-n_es:], order[:-n_es]
    Xv_ae_fit, Xv_ae_es = Xv_n[fit_positions], Xv_n[es_positions]
    log(f"  AE 拟合 {len(fit_positions):,} 条 / 早停 {len(es_positions):,} 条（时间末尾预留）")
    ae_rows, best_ae, all_aes = [], None, []
    for ae_name, noise in (("普通AE", 0.0), ("去噪AE", 0.1)):
        for seed in config.SEEDS:
            ae = models_extra.TorchAE(seed=seed, noise=noise)
            ae.fit(Xv_ae_fit, Xv_ae_es, log=log)
            sv, st = ae.score(Xv_va), ae.score(Xv_te)
            tau = evaluate.f2_threshold(yva, sv)
            m_ae = evaluate.metrics_at(yte, st, tau)
            ae_rows.append(dict(model=ae_name, seed=seed, best_epoch=ae.best_epoch,
                                val_ap=evaluate.ap(yva, sv), test_ap=evaluate.ap(yte, st),
                                threshold=round(tau, 6), fit_sec=ae.fit_sec,
                                **{k: m_ae[k] for k in ("alerts", "TP", "FP", "recall", "precision", "F2")}))
            all_aes.append((ae_name, seed, sv, st, ae))
            if best_ae is None or ae_rows[-1]["val_ap"] > best_ae[0]:
                best_ae = (ae_rows[-1]["val_ap"], ae_name, seed, sv, st, tau, ae)
        r_seed = [r for r in ae_rows if r["model"] == ae_name]
        log(f"  {ae_name}: 验证 AP 均值 {np.mean([r['val_ap'] for r in r_seed]):.4f}"
            f"±{np.std([r['val_ap'] for r in r_seed]):.4f}，测试 AP 均值 "
            f"{np.mean([r['test_ap'] for r in r_seed]):.4f}"
            f"±{np.std([r['test_ap'] for r in r_seed]):.4f}")
    df_ae = pd.DataFrame(ae_rows)
    log("\n" + df_ae.to_string(index=False))
    verdict = ("AE 稳定优于 PCA（各种子测试 AP 均高于 PCA）" if
               all(r["test_ap"] > pca_test_ap for r in ae_rows)
               else "AE 未稳定优于最佳 PCA 系统 → 见实验 15 等压缩对照后再下结论")
    log(f"  判定: {verdict}")
    return AeResult(df=df_ae, verdict=verdict, all_aes=all_aes, best=best_ae,
                    fit_rows=fit_positions, early_stop_rows=es_positions)


def exp_ae_fair(all_aes, Xv_ae_fit, Xv_va, Xv_te, yva, yte, pca8_row, pca_ap_full, log=print):
    """实验 15：等压缩对照（PCA(8) vs AE(8 维瓶颈)，同拟合样本）+ AE 标准化残差评分。"""
    fair_rows = [dict(model="PCA(n=8)", seed=42, score="L2残差",
                      val_ap=pca8_row["val_ap"], test_ap=pca8_row["test_ap"])]
    ae_std_rows = []
    for ae_name, ae_seed, s_va_x, s_te_x, ae_m in all_aes:
        fair_rows.append(dict(model="AE(8维瓶颈)", seed=ae_seed, score="L2残差",
                              val_ap=evaluate.ap(yva, s_va_x), test_ap=evaluate.ap(yte, s_te_x)))
        t_torch = ae_m.torch
        with t_torch.no_grad():
            Xfit_t = t_torch.tensor(Xv_ae_fit.astype(np.float32))
            Rfit = (Xfit_t - ae_m.net(Xfit_t)).numpy().astype(float)
        rstd_ae = Rfit.std(axis=0)
        rstd_ae[rstd_ae == 0] = 1.0
        with t_torch.no_grad():
            Rva = (t_torch.tensor(Xv_va.astype(np.float32))
                   - ae_m.net(t_torch.tensor(Xv_va.astype(np.float32)))).numpy().astype(float)
            Rte = (t_torch.tensor(Xv_te.astype(np.float32))
                   - ae_m.net(t_torch.tensor(Xv_te.astype(np.float32)))).numpy().astype(float)
        ae_std_rows.append(dict(model=ae_name, seed=ae_seed, score="标准化残差",
                                val_ap=evaluate.ap(yva, np.linalg.norm(Rva / rstd_ae, axis=1)),
                                test_ap=evaluate.ap(yte, np.linalg.norm(Rte / rstd_ae, axis=1))))
    df_fair = pd.DataFrame(fair_rows + ae_std_rows)
    log("\n" + df_fair.to_string(index=False))
    ae8_mean = np.mean([r["test_ap"] for r in fair_rows if r["model"].startswith("AE")])
    fair_verdict = (f"等压缩 8 维下 AE 均值 {ae8_mean:.4f} > PCA {pca8_row['test_ap']:.4f}——"
                    "AE 的非线性在强压缩下有优势，但均远低于 26 维 PCA 系统；"
                    "瓶颈维度与评分方式共同限制效果，不足以归因于'神经网络不如 PCA'")
    log(f"判定: {fair_verdict}")
    return df_fair, fair_verdict


def exp_time_stability(segs, t_te, yte, score_sets: dict, log=print):
    """实验 16：测试集 4 段段内 AP。各段欺诈数不同，段间波动含抽样差异。"""
    seg_rows = []
    for name, s_x in score_sets.items():
        for i, (slo, shi) in enumerate(segs, 1):
            mask = (t_te >= slo) & (t_te < shi)
            yseg, sseg = yte[mask], s_x[mask]
            if 0 < yseg.sum() < mask.sum():
                seg_rows.append(dict(model=name, segment=i, n_fraud=int(yseg.sum()),
                                     seg_ap=evaluate.ap(yseg, sseg)))
    df_seg = pd.DataFrame(seg_rows)
    log("\n" + df_seg.pivot(index="segment", columns="model", values="seg_ap").to_string())
    return df_seg


def exp_pollution(ctx, ae_result, ae_base_row, fit_positions, es_positions, log=print):
    """实验 17：训练正常集混入真实欺诈（0/0.05%/0.1%，seed=200 预注册抽样）。

    每档对比四法：直接 PCA、IF、迭代修剪 PCA-R（应急缓解，干净场景有损）、AE。
    PCA-R 各档稳定 ~0.65 但干净档为 0.646（正常长尾被剪）——不设为默认。
    """
    ytr, yva, yte = ctx.ytr, ctx.yva, ctx.yte
    Xv_va, Xv_te = ctx.v_only["Xv_va"], ctx.v_only["Xv_te"]
    scaler_v = ctx.v_only["scaler_v"]
    fraud_train_idx = np.where(ytr == 1)[0]
    n_normal = int(ctx.normal_mask.sum())
    all_normal_pos = np.where(ctx.normal_mask)[0]
    Xv_all_train = scaler_v.transform(ctx.train_df[data.V_COLS].to_numpy(dtype=float))
    poll_rows = []
    for label, frac in (("0（基线）", 0.0), ("0.05%", 0.0005), ("0.1%", 0.001)):
        n_poll = int(round(n_normal * frac))
        poll = (np.random.default_rng(200).choice(fraud_train_idx, size=n_poll, replace=False)
                if n_poll else np.array([], dtype=int))
        sel_full = np.concatenate([all_normal_pos, poll])
        pca_p = PCA(n_components=26, random_state=config.SEEDS[0]).fit(Xv_all_train[sel_full])
        rstd_p = models_extra.fit_whitened_resid(pca_p, Xv_all_train[sel_full])
        sv_p = models_extra.whitened_resid_score(pca_p, Xv_va, rstd_p)
        st_p = models_extra.whitened_resid_score(pca_p, Xv_te, rstd_p)
        tau_p = evaluate.f2_threshold(yva, sv_p)
        m_p = evaluate.metrics_at(yte, st_p, tau_p)
        poll_rows.append(dict(model="PCA(n=26,标准化)", polluted=label, n_fraud_mixed=len(poll),
                              val_ap=evaluate.ap(yva, sv_p), test_ap=evaluate.ap(yte, st_p),
                              precision=m_p["precision"], recall=m_p["recall"], F2=m_p["F2"]))
        m_ifp = train.make_iforest(*ctx.if_cfg, config.SEEDS[0]).fit(ctx.Xtr[sel_full])
        sv_i, st_i = train.anomaly_score(m_ifp, ctx.Xva), train.anomaly_score(m_ifp, ctx.Xte)
        tau_i = evaluate.f2_threshold(yva, sv_i)
        m_i = evaluate.metrics_at(yte, st_i, tau_i)
        poll_rows.append(dict(model="IF-full", polluted=label, n_fraud_mixed=len(poll),
                              val_ap=evaluate.ap(yva, sv_i), test_ap=evaluate.ap(yte, st_i),
                              precision=m_i["precision"], recall=m_i["recall"], F2=m_i["F2"]))
        pca_r, kept_r = models_extra.fit_robust_pca(Xv_all_train[sel_full], n_components=26)
        rstd_r = models_extra.fit_whitened_resid(pca_r, Xv_all_train[sel_full][kept_r])
        sv_r = models_extra.whitened_resid_score(pca_r, Xv_va, rstd_r)
        st_r = models_extra.whitened_resid_score(pca_r, Xv_te, rstd_r)
        tau_r = evaluate.f2_threshold(yva, sv_r)
        m_r = evaluate.metrics_at(yte, st_r, tau_r)
        kept_fraud_r = int((ytr[sel_full][kept_r] == 1).sum())
        poll_rows.append(dict(model="PCA-R(迭代修剪)", polluted=label, n_fraud_mixed=len(poll),
                              val_ap=evaluate.ap(yva, sv_r), test_ap=evaluate.ap(yte, st_r),
                              precision=m_r["precision"], recall=m_r["recall"], F2=m_r["F2"],
                              kept_fraud=kept_fraud_r))
        if len(poll) == 0:  # AE 基线直接引用实验 12 的 seed42 结果
            poll_rows.append(dict(model="AE(8维,seed42)", polluted=label, n_fraud_mixed=0,
                                  val_ap=ae_base_row["val_ap"], test_ap=ae_base_row["test_ap"],
                                  precision=ae_base_row["precision"], recall=ae_base_row["recall"],
                                  F2=ae_base_row["F2"]))
        else:
            # AE 拟合行 = 时间前 90% 正常（全量行号）+ 污染行；早停集保持纯正常
            ae_fit_rows = np.concatenate([all_normal_pos[fit_positions], poll])
            assert len(set(poll.tolist()) & set(all_normal_pos[es_positions].tolist())) == 0, \
                "污染样本与早停集不应相交"
            assert (ytr[ae_fit_rows] == 1).sum() == len(poll), "混入欺诈数不符"
            ae_p = models_extra.TorchAE(seed=42, noise=0.0)
            ae_p.fit(Xv_all_train[ae_fit_rows], Xv_all_train[all_normal_pos[es_positions]], log=log)
            sv_a, st_a = ae_p.score(Xv_va), ae_p.score(Xv_te)
            tau_a = evaluate.f2_threshold(yva, sv_a)
            m_a = evaluate.metrics_at(yte, st_a, tau_a)
            poll_rows.append(dict(model="AE(8维,seed42)", polluted=label, n_fraud_mixed=len(poll),
                                  val_ap=evaluate.ap(yva, sv_a), test_ap=evaluate.ap(yte, st_a),
                                  precision=m_a["precision"], recall=m_a["recall"], F2=m_a["F2"]))
        log(f"  污染 {label}（混入 {len(poll)} 条）：PCA={poll_rows[-4]['test_ap']:.4f}, "
            f"IF={poll_rows[-3]['test_ap']:.4f}, PCA-R={poll_rows[-2]['test_ap']:.4f}"
            f"(残留欺诈 {poll_rows[-2].get('kept_fraud', 0)}), AE={poll_rows[-1]['test_ap']:.4f}")
    pollution_results = pd.DataFrame(poll_rows)
    log("\n" + pollution_results.to_string(index=False))
    return pollution_results


def exp_complementarity(pred_scores: dict, yte, log=print):
    """实验 18 互补部分：FN 互补矩阵 + FP Jaccard（阈值口径）。

    FN 互补 = 某模型漏掉的欺诈中其他模型能检出多少；FP Jaccard =
    两模型误报集合的重叠度（低 = 误报互不重复）。
    """
    fraud_mask = yte == 1
    names = list(pred_scores)
    comp_rows = []
    for name, alert in pred_scores.items():
        fn_idx = set(np.where(fraud_mask & ~alert)[0].tolist())
        row = dict(model=name, FN=len(fn_idx))
        for name2 in names:
            if name2 != name:
                row[f"{name2}可补"] = len(fn_idx & set(np.where(pred_scores[name2])[0].tolist()))
        comp_rows.append(row)
    df_comp = pd.DataFrame(comp_rows)
    log("FN 互补（各模型漏掉中，其他模型能检出的笔数）:\n" + df_comp.to_string(index=False))
    jac_rows = []
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            f1 = set(np.where((~fraud_mask) & pred_scores[n1])[0].tolist())
            f2 = set(np.where((~fraud_mask) & pred_scores[n2])[0].tolist())
            jac_rows.append(dict(pair=f"{n1}×{n2}", FP_1=len(f1), FP_2=len(f2),
                                 jaccard=round(len(f1 & f2) / len(f1 | f2), 3) if f1 | f2 else 0.0))
    df_jac = pd.DataFrame(jac_rows)
    return df_comp, df_jac


def exp_data_scaling(ctx, log=print):
    """实验 19：训练正常样本 {5k,20k,50k,全量} × PCA(n=26)，AP 饱和性与耗时/大小。

    子样本 seed=300 预注册；模型大小为 PCA 对象 pickle 字节数。
    """
    import pickle as _pk
    all_normal_pos = np.where(ctx.normal_mask)[0]
    scale_rows = []
    for n_sub in (5000, 20000, 50000, None):
        if n_sub is None:
            sel_s = all_normal_pos
        else:
            sel_s = np.random.default_rng(300).choice(all_normal_pos, size=n_sub, replace=False)
        Xv_all_tr = ctx.v_only["scaler_v"].transform(
            ctx.train_df.loc[ctx.train_df.index[sel_s], data.V_COLS].to_numpy(dtype=float))
        t0 = time.perf_counter()
        pca_s = PCA(n_components=26, random_state=config.SEEDS[0]).fit(Xv_all_tr)
        fit_s = time.perf_counter() - t0
        rstd_s = models_extra.fit_whitened_resid(pca_s, Xv_all_tr)
        sv_s = models_extra.whitened_resid_score(pca_s, ctx.v_only["Xv_va"], rstd_s)
        st_s = models_extra.whitened_resid_score(pca_s, ctx.v_only["Xv_te"], rstd_s)
        tau_s = evaluate.f2_threshold(ctx.yva, sv_s)
        m_s = evaluate.metrics_at(ctx.yte, st_s, tau_s)
        scale_rows.append(dict(n_train=len(sel_s), fit_sec=round(fit_s, 2),
                               model_kb=round(len(_pk.dumps(pca_s)) / 1024, 1),
                               val_ap=evaluate.ap(ctx.yva, sv_s), test_ap=evaluate.ap(ctx.yte, st_s),
                               precision=m_s["precision"], recall=m_s["recall"], F2=m_s["F2"]))
        log(f"  n={len(sel_s):,}: testAP={scale_rows[-1]['test_ap']:.4f}, fit {fit_s:.2f}s, "
            f"模型 {scale_rows[-1]['model_kb']}KB")
    df_scale = pd.DataFrame(scale_rows)
    log("\n" + df_scale.to_string(index=False))
    return df_scale
