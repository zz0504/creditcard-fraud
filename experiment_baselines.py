# -*- coding: utf-8 -*-
"""基础实验：算法比较、训练方式/金额变换消融、阈值分析、随机性、PCA 基线与深挖。

每个实验函数只做计算并返回结构化结果；落盘与编排由 experiments.py / experiment_reports.py
负责。所有评价遵守同一协议：验证集 AP 选型、验证集 F2 定阈值（同分组规则）、
测试集一次性评价。
"""

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

import config
import data
import evaluate
import features
import models_extra
import predict
import train

METRIC_KEYS = ["alerts", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "F2", "FPR"]


@dataclass
class AlgoComparison:
    """实验 1 的结果：主表、各模型验证/测试分数与阈值、四个基础模型对象。"""
    df_main: pd.DataFrame
    scores: dict          # name -> (validation_scores, test_scores)
    thresholds: dict      # name -> tau
    models: dict          # name -> fitted model
    if_model: object = None
    lof_model: object = None
    lr_model: object = None


def run_locked_model(name, kind, model, fit_sec, scope, seed, cfg,
                     Xva, yva, Xte, yte, rows):
    """对锁定配置：验证集取 F2 阈值（同分组规则），测试集一次性评价。"""
    validation_scores, t_va = train.score_with_timing(model, Xva, kind)
    test_scores, t_te = train.score_with_timing(model, Xte, kind)
    tau = evaluate.f2_threshold(yva, validation_scores)
    m = evaluate.metrics_at(yte, test_scores, tau)
    rows.append(dict(model=name, train_scope=scope, config=str(cfg), seed=seed,
                     threshold=round(tau, 6), val_ap=evaluate.ap(yva, validation_scores),
                     test_ap=evaluate.ap(yte, test_scores),
                     test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, test_scores),
                     fit_sec=round(fit_sec, 2), predict_sec_val=round(t_va, 2),
                     predict_sec_test=round(t_te, 2),
                     **{k: m[k] for k in METRIC_KEYS}))
    return validation_scores, test_scores, tau


def run_pca_baseline(Xn_fit, Xva, Xte, yva, yte, n_components, seed, label=None):
    """PCA 重构误差异常评分：fit → 重构残差 L2 → 验证集 F2 阈值 → 测试评价。"""
    pca = PCA(n_components=n_components, random_state=seed).fit(Xn_fit)
    sv = np.linalg.norm(Xva - pca.inverse_transform(pca.transform(Xva)), axis=1)
    st = np.linalg.norm(Xte - pca.inverse_transform(pca.transform(Xte)), axis=1)
    tau = evaluate.f2_threshold(yva, sv)
    m = evaluate.metrics_at(yte, st, tau)
    row = dict(model=label or f"PCA(n={n_components})", train_scope="pca_recon_normals",
               config=f"n_components={n_components}", seed=seed, threshold=round(tau, 6),
               val_ap=evaluate.ap(yva, sv), test_ap=evaluate.ap(yte, st),
               test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, st),
               fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
               **{k: m[k] for k in METRIC_KEYS})
    return row, sv, st, tau, pca


# ---------------- 实验 1：算法比较 + 基础模型包 ----------------

def exp_algorithm_comparison(ctx, log=print) -> AlgoComparison:
    """IF-full / IF-20k / LOF-20k / LR（监督参照），并把前三个与后续 PCA 包写入暂存目录。

    模型包先写入本 run 的暂存目录，一致性检查通过后才由 run_lifecycle.publish_models
    切换为默认模型；失败时 models/ 不受影响。
    """
    seed = config.SEEDS[0]
    rows = []
    m_if, t_if = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), ctx.Xn)
    sv_if, st_if, tau_if = run_locked_model(
        "IF-full(正常样本)", "iforest", m_if, t_if, "normals_only", seed,
        dict(zip(("n_estimators", "max_samples"), ctx.if_cfg)),
        ctx.Xva, ctx.yva, ctx.Xte, ctx.yte, rows)
    m_if20, t_if20 = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), ctx.Xn_ref)
    run_locked_model("IF-20k(正常样本)", "iforest", m_if20, t_if20, "normals_20k", seed,
                     dict(zip(("n_estimators", "max_samples"), ctx.if_cfg)),
                     ctx.Xva, ctx.yva, ctx.Xte, ctx.yte, rows)
    m_lof, t_lof = train.fit_with_timing(train.make_lof(ctx.lof_nn), ctx.Xn_ref)
    sv_lof, st_lof, tau_lof = run_locked_model(
        "LOF-20k(novelty)", "lof", m_lof, t_lof, "normals_20k", seed,
        dict(n_neighbors=ctx.lof_nn), ctx.Xva, ctx.yva, ctx.Xte, ctx.yte, rows)
    m_lr, t_lr = train.fit_with_timing(train.make_lr(seed), ctx.Xtr, ctx.ytr)  # 完整训练集含标签
    sv_lr, st_lr, tau_lr = run_locked_model(
        "LR(监督参照)", "lr", m_lr, t_lr, "full_labeled", seed,
        dict(class_weight="balanced"), ctx.Xva, ctx.yva, ctx.Xte, ctx.yte, rows)
    df_main = pd.DataFrame(rows)
    log("\n" + df_main.to_string(index=False))

    cfg_if = dict(zip(("n_estimators", "max_samples"), ctx.if_cfg))
    train.save_package(os.path.join(ctx.stage, "if_full_seed42.joblib"),
                       model=m_if, scaler=ctx.scaler, kind="iforest", threshold=tau_if,
                       config_dict=cfg_if, train_scope="normals_only", seed=seed,
                       log_amount=True, val_metrics=dict(ap=evaluate.ap(ctx.yva, sv_if)))
    train.save_package(os.path.join(ctx.stage, "lof_20k_seed42.joblib"),
                       model=m_lof, scaler=ctx.scaler, kind="lof", threshold=tau_lof,
                       config_dict=dict(n_neighbors=ctx.lof_nn), train_scope="normals_20k",
                       seed=seed, log_amount=True,
                       val_metrics=dict(ap=evaluate.ap(ctx.yva, sv_lof)), ref_indices=ctx.ref_idx)
    train.save_package(os.path.join(ctx.stage, "lr_seed42.joblib"),
                       model=m_lr, scaler=ctx.scaler, kind="lr", threshold=tau_lr,
                       config_dict=dict(class_weight="balanced"), train_scope="full_labeled",
                       seed=seed, log_amount=True,
                       val_metrics=dict(ap=evaluate.ap(ctx.yva, sv_lr)))
    log("模型包已写入本 run 的 models/ 暂存目录（一致性检查通过后才切换默认模型）")
    return AlgoComparison(
        df_main=df_main,
        scores={"IF-full": (sv_if, st_if), "LOF-20k": (sv_lof, st_lof), "LR": (sv_lr, st_lr)},
        thresholds={"IF-full": tau_if, "LOF-20k": tau_lof, "LR": tau_lr},
        models={}, if_model=m_if, lof_model=m_lof, lr_model=m_lr)


# ---------------- 实验 2/3：消融 ----------------

def exp_ablations(ctx, df_main, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """实验 2 训练方式（正常 vs 混合 IF）；实验 3 金额变换（log1p vs 原值）。"""
    seed = config.SEEDS[0]
    cfg_if = dict(zip(("n_estimators", "max_samples"), ctx.if_cfg))
    rows_ab = []
    m_mix, t_mix = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), ctx.Xtr)
    run_locked_model("IF-full(混合样本)", "iforest", m_mix, t_mix, "normal+fraud",
                     seed, cfg_if, ctx.Xva, ctx.yva, ctx.Xte, ctx.yte, rows_ab)
    df_ablation_train = pd.concat([df_main.iloc[[0]], pd.DataFrame(rows_ab)], ignore_index=True)
    log("\n" + df_ablation_train[["model", "val_ap", "test_ap", "recall", "precision", "F2", "alerts"]].to_string(index=False))

    Xtr_raw, scaler_raw = features.make_training_matrix(ctx.train_df, ctx.normal_mask, log_amount=False)
    m_if_raw, t_raw = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), Xtr_raw[ctx.normal_mask])
    rows_amt = []
    run_locked_model("IF-full(正常样本)", "iforest", m_if_raw, t_raw, "normals_only",
                     seed, dict(cfg_if, amount="raw"),
                     features.transform(ctx.val_df, scaler_raw, False), ctx.yva,
                     features.transform(ctx.test_df, scaler_raw, False), ctx.yte, rows_amt)
    df_ablation_amt = pd.concat([df_main.iloc[[0]], pd.DataFrame(rows_amt)], ignore_index=True)
    log("\n" + df_ablation_amt[["model", "config", "val_ap", "test_ap", "recall", "F2"]].to_string(index=False))
    return df_ablation_train, df_ablation_amt


# ---------------- 实验 4：阈值分析 ----------------

def exp_threshold_analysis(yva, yte, validation_scores, test_scores, tau_if, log=print):
    """IF-full 上观察多种验证集阈值规则（F2 最优 / 分位数）在测试集的表现。"""
    taus = {"F2 最优": tau_if}
    for q in (0.95, 0.98, 0.99, 0.995, 0.999):
        taus[f"验证集 q{q}"] = float(np.quantile(validation_scores, q))
    rows_th = [dict(rule=k, val_threshold=round(v, 6),
                    **{k2: v2 for k2, v2 in evaluate.metrics_at(yte, test_scores, v).items()
                       if k2 != "threshold"})
               for k, v in taus.items()]
    df_thresholds = pd.DataFrame(rows_th)
    rate_rows = evaluate.alert_rate_curve(yte, test_scores)  # 含实际告警数（同分可超额）
    log("\n" + df_thresholds.to_string(index=False))
    log("告警预算曲线（目标 vs 实际）:\n" + pd.DataFrame(rate_rows).to_string(index=False))
    return df_thresholds, rate_rows


# ---------------- 实验 5：随机性分析 ----------------

def exp_seed_stability(ctx, log=print):
    """3 个预设种子：IF 变森林种子（固定参考子样本），LOF 变参考子样本种子。"""
    import json
    rows_seed = []
    for seed in config.SEEDS:
        m1, _ = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), ctx.Xn)
        ap1 = evaluate.ap(ctx.yva, train.anomaly_score(m1, ctx.Xva))
        m2, _ = train.fit_with_timing(train.make_iforest(*ctx.if_cfg, seed), ctx.Xn_ref)
        ap2 = evaluate.ap(ctx.yva, train.anomaly_score(m2, ctx.Xva))
        ref_s = train.subsample_normal_indices(ctx.ytr, config.LOF_REF_SIZE, seed)
        m3, _ = train.fit_with_timing(train.make_lof(ctx.lof_nn), ctx.Xtr[ref_s])
        ap3 = evaluate.ap(ctx.yva, train.anomaly_score(m3, ctx.Xva))
        rows_seed.append(dict(seed=seed, if_full_val_ap=ap1, if_20k_val_ap=ap2, lof_20k_val_ap=ap3))
    df_seeds = pd.DataFrame(rows_seed)
    seed_summary = {c: dict(mean=float(df_seeds[c].mean()), std=float(df_seeds[c].std()))
                    for c in df_seeds.columns if c != "seed"}
    log("\n" + df_seeds.to_string(index=False))
    log("均值±波动: " + json.dumps({k: f"{v['mean']:.4f}±{v['std']:.4f}"
                                    for k, v in seed_summary.items()}, ensure_ascii=False))
    return df_seeds, seed_summary


# ---------------- 实验 6/6b：PCA 基线与特征消融 ----------------

@dataclass
class PcaBaselines:
    df_pca: pd.DataFrame
    df_pca_v: pd.DataFrame
    best_nc: int
    v_only: dict            # V-only 缩放矩阵下的分数/阈值/模型
    reload_consistency: str = ""


def exp_pca_baselines(ctx, log=print) -> PcaBaselines:
    """PCA 基线（29 维网格 {8,16,24}）+ 29 特征 vs 仅 V1–V28 消融 + V-only 模型包。

    V-only 缩放器只在训练正常样本上拟合；模型包保存后立即做重载一致性检查
    （保存后重载推理的分数必须与实验代码逐位一致）。
    """
    seed = config.SEEDS[0]
    pca_rows = []
    for nc in (8, 16, 24):
        row_pca, *_ = run_pca_baseline(ctx.Xn, ctx.Xva, ctx.Xte, ctx.yva, ctx.yte, nc, seed)
        pca_rows.append(row_pca)
        log(f"  PCA(n={nc}): 验证集 AP={row_pca['val_ap']:.4f}, 测试集 AP={row_pca['test_ap']:.4f}")
    best = max(pca_rows, key=lambda r: r["val_ap"])
    best_nc = int(best["config"].split("=")[1])
    log(f"  → 选定 n_components={best_nc}（验证集 AP={best['val_ap']:.4f}）")
    df_pca = pd.DataFrame(pca_rows)

    Xv_all = ctx.train_df[data.V_COLS].to_numpy(dtype=float)
    scaler_v = RobustScaler().fit(Xv_all[ctx.normal_mask])
    Xv_n = scaler_v.transform(Xv_all[ctx.normal_mask])
    Xv_va = scaler_v.transform(ctx.val_df[data.V_COLS].to_numpy(dtype=float))
    Xv_te = scaler_v.transform(ctx.test_df[data.V_COLS].to_numpy(dtype=float))
    row_v, sv_pca_v, st_pca_v, tau_pca_v, pca_v_model = run_pca_baseline(
        Xv_n, Xv_va, Xv_te, ctx.yva, ctx.yte, best_nc, seed, label=f"PCA(n={best_nc}, 仅V1-V28)")
    best_29 = dict(best)
    best_29["model"] = f"PCA(n={best_nc}, 29特征)"
    df_pca_v = pd.DataFrame([best_29, row_v])
    log("\n" + df_pca_v.to_string(index=False))

    train.save_package(os.path.join(ctx.stage, "pca_v_seed42.joblib"),
                       model=pca_v_model, scaler=scaler_v, kind="pca_recon",
                       threshold=tau_pca_v, config_dict=dict(n_components=best_nc),
                       train_scope="pca_recon_normals", seed=seed, log_amount=False,
                       val_metrics=dict(ap=row_v["val_ap"]), feature_names=data.V_COLS)
    pkg_pca = predict.load_model(os.path.join(ctx.stage, "pca_v_seed42.joblib"))
    reload_scores = predict.score_dataframe(ctx.test_df, pkg_pca)["anomaly_score"].to_numpy()
    diff = float(np.max(np.abs(reload_scores - st_pca_v)))
    reload_ok = "PASS" if diff == 0.0 else f"FAIL (max_diff={diff})"
    log(f"PCA 模型包重载 vs 实验代码分数一致性: {reload_ok}")
    return PcaBaselines(df_pca=df_pca, df_pca_v=df_pca_v, best_nc=best_nc,
                        v_only=dict(scaler_v=scaler_v, Xv_n=Xv_n, Xv_va=Xv_va, Xv_te=Xv_te,
                                    sv=sv_pca_v, st=st_pca_v, tau=tau_pca_v, model=pca_v_model,
                                    row=row_v),
                        reload_consistency=reload_ok)


# ---------------- 实验 11：PCA 深挖（独立选维 + 逐特征残差标准化） ----------------

@dataclass
class PcaDeep:
    df_grid: pd.DataFrame
    df_deep: pd.DataFrame
    best_nc_v: int
    plain: dict          # 普通残差版分数/阈值
    whitened: dict       # 标准化残差版分数/阈值/模型/rstd
    reload_consistency: str
    package_kind: str
    package_tau: float
    package_val_ap: float


def exp_pca_deep(ctx, v_only, log=print) -> PcaDeep:
    """V-only 独立选维（{8,12,16,20,24,26}）+ 逐特征残差标准化，最优者写入模型包。

    残差标准化 = 每个坐标的残差除以其训练标准差，不消除残差间相关性；
    模型包 kind=pca_whitened 为历史兼容标识。包内附带训练正常样本的逐特征
    median/IQR，供输入分布监测作参照。
    """
    seed = config.SEEDS[0]
    pca_v_grid = []
    for nc in (8, 12, 16, 20, 24, 26):
        row_g, sv_g, st_g, tau_g, mdl_g = run_pca_baseline(
            v_only["Xv_n"], v_only["Xv_va"], v_only["Xv_te"], ctx.yva, ctx.yte, nc, seed,
            label=f"PCA-V(n={nc})")
        pca_v_grid.append((row_g, sv_g, st_g, tau_g, mdl_g))
        log(f"  PCA-V(n={nc}): 验证 AP={row_g['val_ap']:.4f}, 测试 AP={row_g['test_ap']:.4f}")
    best_i = max(range(len(pca_v_grid)), key=lambda i: pca_v_grid[i][0]["val_ap"])
    row_pcv, s_va_pcv, s_te_pcv, tau_pcv, pca_v_sel = pca_v_grid[best_i]
    best_nc_v = int(row_pcv["config"].split("=")[1])
    log(f"  → V-only 独立选出 n_components={best_nc_v}（验证 AP={row_pcv['val_ap']:.4f}）")
    df_pca_v_grid = pd.DataFrame([r for r, *_ in pca_v_grid])

    rstd = models_extra.fit_whitened_resid(pca_v_sel, v_only["Xv_n"])
    s_va_w = models_extra.whitened_resid_score(pca_v_sel, v_only["Xv_va"], rstd)
    s_te_w = models_extra.whitened_resid_score(pca_v_sel, v_only["Xv_te"], rstd)
    tau_w = evaluate.f2_threshold(ctx.yva, s_va_w)
    m_w = evaluate.metrics_at(ctx.yte, s_te_w, tau_w)
    row_w = dict(model=f"白化残差PCA(n={best_nc_v})", train_scope="pca_whitened_normals",
                 config=f"n_components={best_nc_v}+whitened", seed=seed,
                 threshold=round(tau_w, 6), val_ap=evaluate.ap(ctx.yva, s_va_w),
                 test_ap=evaluate.ap(ctx.yte, s_te_w),
                 test_trapz_pr_auc=evaluate.trapz_pr_auc(ctx.yte, s_te_w),
                 fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
                 **{k: m_w[k] for k in METRIC_KEYS})
    df_pca_deep = pd.DataFrame([dict(row_pcv, model=f"普通残差PCA(n={best_nc_v})"), row_w])
    log("\n" + df_pca_deep[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_string(index=False))

    # 验证集选优决定入包版本（标准化 ≥ 普通 → pca_whitened，否则 pca_recon）
    if row_w["val_ap"] >= row_pcv["val_ap"]:
        pkg_kind, pkg_model, pkg_tau = "pca_whitened", pca_v_sel, tau_w
        pkg_cfg, pkg_scope, pkg_ap = (dict(n_components=best_nc_v, resid="whitened"),
                                      "pca_whitened_normals", row_w["val_ap"])
        extras = dict(rstd=rstd,
                      train_ref=dict(median=np.median(v_only["Xv_n"], axis=0).tolist(),
                                     iqr=(np.quantile(v_only["Xv_n"], .75, axis=0)
                                          - np.quantile(v_only["Xv_n"], .25, axis=0)).tolist(),
                                     note="训练正常样本变换后的逐特征中位数/IQR，供输入分布监测参照"))
    else:
        pkg_kind, pkg_model, pkg_tau = "pca_recon", pca_v_sel, tau_pcv
        pkg_cfg, pkg_scope, pkg_ap = dict(n_components=best_nc_v), "pca_recon_normals", row_pcv["val_ap"]
        extras = None
    train.save_package(os.path.join(ctx.stage, "pca_v_seed42.joblib"),
                       model=pkg_model, scaler=v_only["scaler_v"], kind=pkg_kind,
                       threshold=pkg_tau, config_dict=pkg_cfg, train_scope=pkg_scope,
                       seed=seed, log_amount=False, val_metrics=dict(ap=pkg_ap),
                       feature_names=data.V_COLS, extras=extras)
    log(f"PCA 模型包已按实验 11 最优重存：kind={pkg_kind}, n={best_nc_v}, 阈值 {pkg_tau:.6f}, 验证 AP {pkg_ap:.4f}")
    pkg_pca2 = predict.load_model(os.path.join(ctx.stage, "pca_v_seed42.joblib"))
    reload2 = predict.score_dataframe(ctx.test_df, pkg_pca2)["anomaly_score"].to_numpy()
    ref_scores = s_te_w if pkg_kind == "pca_whitened" else s_te_pcv
    d2 = float(np.max(np.abs(reload2 - ref_scores)))
    reload2_ok = "PASS" if d2 == 0.0 else f"FAIL (max_diff={d2})"
    log(f"最终 PCA 包重载一致性: {reload2_ok}")
    return PcaDeep(df_grid=df_pca_v_grid, df_deep=df_pca_deep, best_nc_v=best_nc_v,
                   plain=dict(sv=s_va_pcv, st=s_te_pcv, tau=tau_pcv, row=row_pcv, grid=pca_v_grid),
                   whitened=dict(sv=s_va_w, st=s_te_w, tau=tau_w, row=row_w, model=pca_v_sel, rstd=rstd),
                   reload_consistency=reload2_ok, package_kind=pkg_kind, package_tau=pkg_tau,
                   package_val_ap=pkg_ap)
