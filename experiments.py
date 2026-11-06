# -*- coding: utf-8 -*-
"""实验主流程（experiments.py）：一次性执行任务书要求的全部必做实验。

实验清单（策划案 §五.2）：
  1 算法比较   全量 IF / 20k IF / 20k LOF / 逻辑回归（监督参照）
  2 训练方式   正常样本 IF vs 混合样本 IF
  3 特征消融   Amount 原值 vs log1p（其余一致）
  4 阈值分析   固定主模型的多个验证集阈值 → 测试集告警/召回/误报变化
  5 随机性分析 IF 与参考集抽样 3 个预设种子（42/52/62）报均值与波动
  6 PCA 基线   重构误差异常评分，n_components ∈ {8,16,24} 验证集 AP 选型；
               另做「29 特征 vs 仅 V1–V28」特征消融（优化方案 §四.2）
  7 分数融合   IF/LOF/PCA(V-only) rank 归一化等权融合（±LR 参照），验证集 F2 定阈值
  8 少标签     LR 仅用 k ∈ {10,50} 个训练欺诈标签，5 次预注册抽样，报均值±波动
另含：逐条与批量评分一致性校验、图表输出、模型包保存、summary.md。

v1.1（优化方案 §三.2 / §六）：
- 每次 run 生成唯一 run_id 与独立目录 outputs/runs/<run_id>/（results/figures/manifest.json），
  旧结果目录 outputs/results 不覆盖；
- manifest 记录数据/源码 SHA-256、依赖版本、协议、种子、阈值、模型摘要、阶段耗时；
- 覆盖 models/ 前先归档旧模型包到 models/archive/<run_id>/（保留旧版本）。

运行：python experiments.py
"""

import json
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

import config
import data
import evaluate
import features
import manifest as manifest_mod
import predict
import train

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

METRIC_KEYS = ["alerts", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "F2", "FPR"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------- run 状态机（策划书 2026-11-05 §四方向四） ----------------
# 模型包先写入本 run 目录；必要检查（一致性/重载）通过后才切换 models/ 默认模型。
# 失败时默认模型保持原样，失败证据写入 status.json。

_CURRENT_RUN_DIR: str | None = None  # 供 __main__ 层异常兜底使用


def read_status(run_dir) -> dict:
    path = os.path.join(run_dir, "status.json")
    if not os.path.exists(path):
        return dict(status="unknown")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_status(run_dir, status: str, error: str | None = None):
    payload = dict(status=status, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    if error:
        payload["error"] = error
    with open(os.path.join(run_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def stage_models_dir(run_dir) -> str:
    """run 开始：创建 run 内 models/ 暂存目录并标记 running。所有模型包先写这里。"""
    stage = os.path.join(run_dir, "models")
    os.makedirs(stage, exist_ok=True)
    _write_status(run_dir, "running")
    return stage


def mark_failed(run_dir, exc: Exception):
    """失败：保留失败证据；默认模型（models/）未被触碰，检测能力不受影响。"""
    _write_status(run_dir, "failed", error=f"{type(exc).__name__}: {exc}")
    log(f"实验失败（status=failed，默认模型未改动）：{type(exc).__name__}: {exc}")


def publish_models(run_dir, run_id: str, models_dir: str):
    """检查通过：旧默认包归档 → run 内暂存包逐个切换为默认 → status=completed。

    归档只移动与本次同名的包；run 内副本保留（回滚目标明确，不删除旧产物）。
    """
    stage = os.path.join(run_dir, "models")
    names = sorted(os.listdir(stage))
    old = [f for f in names if os.path.exists(os.path.join(models_dir, f))]
    if old:
        archive_dir = os.path.join(models_dir, "archive", run_id)
        os.makedirs(archive_dir, exist_ok=True)
        for f_ in old:
            os.replace(os.path.join(models_dir, f_), os.path.join(archive_dir, f_))
        log(f"旧默认模型包已归档 → {archive_dir}")
    for f_ in names:
        shutil.copyfile(os.path.join(stage, f_), os.path.join(models_dir, f_))
    _write_status(run_dir, "completed")
    log(f"检查通过：新模型包已切换为默认（{len(names)} 个，run 内副本保留于 {stage}）")


def run_locked_model(name, kind, model, fit_sec, scope, seed, cfg, Xva, yva, Xte, yte, rows):
    """对锁定配置：验证集取 F2 阈值（v1.1 同分组规则），测试集一次性评价。"""
    s_va, t_va = train.score_with_timing(model, Xva, kind)
    s_te, t_te = train.score_with_timing(model, Xte, kind)
    tau = evaluate.f2_threshold(yva, s_va)
    m = evaluate.metrics_at(yte, s_te, tau)
    rows.append(dict(model=name, train_scope=scope, config=str(cfg), seed=seed,
                     threshold=round(tau, 6), val_ap=evaluate.ap(yva, s_va),
                     test_ap=evaluate.ap(yte, s_te),
                     test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, s_te),
                     fit_sec=round(fit_sec, 2), predict_sec_val=round(t_va, 2),
                     predict_sec_test=round(t_te, 2),
                     **{k: m[k] for k in METRIC_KEYS}))
    return s_va, s_te, tau


def run_pca_baseline(Xn_fit, Xva, Xte, yva, yte, n_components, seed, label=None):
    """PCA 重构误差异常评分基线（优化方案 §四.2）：训练正常样本拟合。返回含模型对象供模型包保存。"""
    pca = PCA(n_components=n_components, random_state=seed)
    t0 = time.perf_counter()
    pca.fit(Xn_fit)
    fit_sec = time.perf_counter() - t0
    t0 = time.perf_counter()

    def recon(X):
        return np.linalg.norm(X - pca.inverse_transform(pca.transform(X)), axis=1)

    s_va, s_te = recon(Xva), recon(Xte)
    score_sec = time.perf_counter() - t0
    tau = evaluate.f2_threshold(yva, s_va)
    m = evaluate.metrics_at(yte, s_te, tau)
    row = dict(model=label or f"PCA(n={n_components})", train_scope="pca_recon_normals",
               config=f"n_components={n_components}", seed=seed,
               threshold=round(tau, 6), val_ap=evaluate.ap(yva, s_va),
               test_ap=evaluate.ap(yte, s_te),
               test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, s_te),
               fit_sec=round(fit_sec, 2), predict_sec_val=0.0,
               predict_sec_test=round(score_sec, 2),
               **{k: m[k] for k in METRIC_KEYS})
    return row, s_va, s_te, tau, pca


def rank_norm(s: np.ndarray) -> np.ndarray:
    """分数 → 本集合内百分位 [0,1]（并列取平均名次），消除各模型分数量纲差异。"""
    return rankdata(s) / len(s)


def frozen_percentile(queries: np.ndarray, calib_scores: np.ndarray) -> np.ndarray:
    """冻结分位数映射（策划书 2026-11-05 §四方向二）。

    用固定校准分布的分位函数把任意分数映射为百分位 [0,1]：逐笔独立、单调、
    与查询批次的组成/顺序/规模无关——替代"按新批次重新排名"的线上不可用口径。
    """
    qs = np.sort(np.asarray(calib_scores, dtype=float))
    out = np.searchsorted(qs, np.asarray(queries, dtype=float), side="right") / len(qs)
    return np.clip(out, 0.0, 1.0)


def run_fusion(name: str, components: dict, yva, yte, scope="fusion_rank_avg"):
    """实验 7：各组件验证/测试分数分别 rank 归一化后等权平均，验证集 F2 定阈值。

    components: {组件名: (s_va, s_te)}；含 LR 的组合须在名称中标注（信息条件不同）。
    """
    s_va = np.mean([rank_norm(sv) for sv, _ in components.values()], axis=0)
    s_te = np.mean([rank_norm(st) for _, st in components.values()], axis=0)
    tau = evaluate.f2_threshold(yva, s_va)
    m = evaluate.metrics_at(yte, s_te, tau)
    return dict(model=name, train_scope=scope, config="+".join(components), seed="-",
                threshold=round(tau, 6), val_ap=evaluate.ap(yva, s_va),
                test_ap=evaluate.ap(yte, s_te),
                test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, s_te),
                fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
                **{k: m[k] for k in METRIC_KEYS})


def run_few_label_lr(Xtr, ytr, normal_mask, Xva, yva, Xte, yte, k, n_reps, seed):
    """实验 8：LR 仅用 k 个训练欺诈标签（正常样本全量），预注册种子重复 n_reps 次。"""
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
        m = evaluate.metrics_at(yte, s_te, tau)
        rows.append(dict(k=k, rep=rep, n_fraud_used=k, threshold=round(tau, 6),
                         val_ap=evaluate.ap(yva, s_va), test_ap=evaluate.ap(yte, s_te),
                         **{kk: m[kk] for kk in ("alerts", "TP", "FP", "recall", "precision", "F1", "F2")}))
    return rows


def main():
    """入口：失败时标记 status=failed（保留证据）后重抛；成功路径由 publish 置 completed。"""
    try:
        _run()
    except Exception as exc:
        if _CURRENT_RUN_DIR:
            mark_failed(_CURRENT_RUN_DIR, exc)
        raise


def _run():
    global _CURRENT_RUN_DIR
    t_start = time.perf_counter()
    for d in (config.MODELS_DIR, config.RUNS_DIR):
        os.makedirs(d, exist_ok=True)
    log(f"硬件与环境: {config.HARDWARE_NOTE}")

    # ---------------- 唯一 run 目录（旧结果不覆盖） ----------------
    run_id = manifest_mod.new_run_id()
    run_dir = os.path.join(config.RUNS_DIR, run_id)
    res_dir = os.path.join(run_dir, "results")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    stage = stage_models_dir(run_dir)   # 方向四：status=running，模型包先入 run 目录
    _CURRENT_RUN_DIR = run_dir
    log(f"run_id: {run_id} → {run_dir}（status=running）")

    # ---------------- 数据 ----------------
    t0 = time.perf_counter()
    d = data.load_and_prepare(config.DATA_PATH, log=log)
    t_data = time.perf_counter() - t0
    train_df, val_df, test_df = d["splits"]["train"], d["splits"]["val"], d["splits"]["test"]
    ytr, yva, yte = (p["Class"].to_numpy() for p in (train_df, val_df, test_df))
    normal_mask = ytr == 0
    log(f"训练正常样本 {normal_mask.sum()} 条（仅此类参与主实验 IF/LOF 拟合）")

    # ---------------- 特征（缩放器只在训练正常样本 fit） ----------------
    Xtr, scaler = features.make_training_matrix(train_df, normal_mask, log_amount=True)
    Xn = Xtr[normal_mask]
    Xva = features.transform(val_df, scaler, True)
    Xte = features.transform(test_df, scaler, True)

    # ---------------- 验证集选型（锁定配置） ----------------
    t0 = time.perf_counter()
    log("IF 配置选择（验证集 AP）")
    if_cfg, _ = train.select_if_config(Xn, Xva, yva, config.SEEDS[0], log=log)
    ref_idx = train.subsample_normal_indices(ytr, config.LOF_REF_SIZE, config.SEEDS[0])
    Xn_ref = Xtr[ref_idx]
    log(f"参考子样本: 训练正常样本中固定抽取 {len(ref_idx)} 条（seed={config.SEEDS[0]}，索引随模型包保存）")
    lof_nn, _ = train.select_lof_neighbors(Xn_ref, Xva, yva, log=log)
    t_select = time.perf_counter() - t0

    # ---------------- manifest ----------------
    mf = manifest_mod.generate(config.DATA_PATH, splits_report=d["report"],
                               if_cfg=if_cfg, lof_nn=lof_nn, seeds=config.SEEDS)
    mf["run_id"] = run_id
    mf["run_dir"] = run_dir
    mf["timing"] = {"data_load_sec": round(t_data, 2), "config_select_sec": round(t_select, 2)}
    manifest_mod.save(mf, os.path.join(run_dir, "manifest.json"))

    # ---------------- 实验 1：算法比较 ----------------
    log("实验 1 算法比较")
    rows = []
    m_if, t_if = train.fit_with_timing(train.make_iforest(*if_cfg, config.SEEDS[0]), Xn)
    s_va_if, s_te_if, tau_if = run_locked_model("IF-full(正常样本)", "iforest", m_if, t_if,
                                                "normals_only", config.SEEDS[0], dict(zip(("n_estimators", "max_samples"), if_cfg)), Xva, yva, Xte, yte, rows)
    m_if20, t_if20 = train.fit_with_timing(train.make_iforest(*if_cfg, config.SEEDS[0]), Xn_ref)
    run_locked_model("IF-20k(正常样本)", "iforest", m_if20, t_if20, "normals_20k", config.SEEDS[0], dict(zip(("n_estimators", "max_samples"), if_cfg)), Xva, yva, Xte, yte, rows)
    m_lof, t_lof = train.fit_with_timing(train.make_lof(lof_nn), Xn_ref)
    s_va_lof, s_te_lof, tau_lof = run_locked_model("LOF-20k(novelty)", "lof", m_lof, t_lof,
                                                   "normals_20k", config.SEEDS[0], dict(n_neighbors=lof_nn), Xva, yva, Xte, yte, rows)
    m_lr, t_lr = train.fit_with_timing(train.make_lr(config.SEEDS[0]), Xtr, ytr)  # 完整训练集含标签
    s_va_lr, s_te_lr, tau_lr = run_locked_model("LR(监督参照)", "lr", m_lr, t_lr,
                                                "full_labeled", config.SEEDS[0], dict(class_weight="balanced"), Xva, yva, Xte, yte, rows)
    df_main = pd.DataFrame(rows)
    log("\n" + df_main.to_string(index=False))

    # ---------------- 模型包：写入本 run 暂存目录（方向四：检查通过前不动默认模型） ----------------
    pkg_names = ("if_full_seed42.joblib", "lof_20k_seed42.joblib", "lr_seed42.joblib",
                 "pca_v_seed42.joblib")

    train.save_package(os.path.join(stage, "if_full_seed42.joblib"),
                       model=m_if, scaler=scaler, kind="iforest", threshold=tau_if,
                       config_dict=dict(zip(("n_estimators", "max_samples"), if_cfg)),
                       train_scope="normals_only", seed=config.SEEDS[0], log_amount=True,
                       val_metrics=dict(ap=evaluate.ap(yva, s_va_if)), ref_indices=None)
    train.save_package(os.path.join(stage, "lof_20k_seed42.joblib"),
                       model=m_lof, scaler=scaler, kind="lof", threshold=tau_lof,
                       config_dict=dict(n_neighbors=lof_nn), train_scope="normals_20k",
                       seed=config.SEEDS[0], log_amount=True,
                       val_metrics=dict(ap=evaluate.ap(yva, s_va_lof)), ref_indices=ref_idx)
    train.save_package(os.path.join(stage, "lr_seed42.joblib"),
                       model=m_lr, scaler=scaler, kind="lr", threshold=tau_lr,
                       config_dict=dict(class_weight="balanced"), train_scope="full_labeled",
                       seed=config.SEEDS[0], log_amount=True,
                       val_metrics=dict(ap=evaluate.ap(yva, s_va_lr)))
    mf["thresholds"] = {"IF-full": tau_if, "LOF-20k": tau_lof, "LR": tau_lr}
    log("模型包已写入本 run 的 models/ 暂存目录（一致性检查通过后才切换默认模型）")

    # ---------------- 实验 2：训练方式消融 ----------------
    log("实验 2 训练方式消融：正常样本 IF vs 混合样本 IF")
    rows_ab = []
    m_mix, t_mix = train.fit_with_timing(train.make_iforest(*if_cfg, config.SEEDS[0]), Xtr)
    run_locked_model("IF-full(混合样本)", "iforest", m_mix, t_mix, "normal+fraud",
                     config.SEEDS[0], dict(zip(("n_estimators", "max_samples"), if_cfg)), Xva, yva, Xte, yte, rows_ab)
    df_ablation_train = pd.concat([df_main.iloc[[0]], pd.DataFrame(rows_ab)], ignore_index=True)
    log("\n" + df_ablation_train[["model", "val_ap", "test_ap", "recall", "precision", "F2", "alerts"]].to_string(index=False))

    # ---------------- 实验 3：金额变换消融（预处理消融，与实验 6 特征消融分开记录） ----------------
    log("实验 3 预处理消融：Amount 原值 vs log1p")
    Xtr_raw, scaler_raw = features.make_training_matrix(train_df, normal_mask, log_amount=False)
    m_if_raw, t_raw = train.fit_with_timing(train.make_iforest(*if_cfg, config.SEEDS[0]), Xtr_raw[normal_mask])
    rows_amt = []
    run_locked_model("IF-full(正常样本)", "iforest", m_if_raw, t_raw, "normals_only",
                     config.SEEDS[0], dict(zip(("n_estimators", "max_samples"), if_cfg), amount="raw"),
                     features.transform(val_df, scaler_raw, False), yva,
                     features.transform(test_df, scaler_raw, False), yte, rows_amt)
    df_ablation_amt = pd.concat([df_main.iloc[[0]], pd.DataFrame(rows_amt)], ignore_index=True)
    log("\n" + df_ablation_amt[["model", "config", "val_ap", "test_ap", "recall", "F2"]].to_string(index=False))

    # ---------------- 实验 4：阈值分析 ----------------
    log("实验 4 阈值分析（主模型 IF-full，验证集定阈值、测试集观察）")
    taus = {"F2 最优": tau_if}
    for q in (0.95, 0.98, 0.99, 0.995, 0.999):
        taus[f"验证集 q{q}"] = float(np.quantile(s_va_if, q))
    rows_th = [dict(rule=k, val_threshold=round(v, 6), **{k2: v2 for k2, v2 in
                evaluate.metrics_at(yte, s_te_if, v).items() if k2 != "threshold"})
               for k, v in taus.items()]
    df_thresholds = pd.DataFrame(rows_th)
    rate_rows = evaluate.alert_rate_curve(yte, s_te_if)  # v1.1：含实际告警数
    log("\n" + df_thresholds.to_string(index=False))
    log("告警预算曲线（目标 vs 实际）:\n" + pd.DataFrame(rate_rows).to_string(index=False))

    # ---------------- 实验 5：随机性分析 ----------------
    log("实验 5 随机性分析（3 个预设种子，报均值与波动）")
    log("口径说明: if_full/if_20k 为固定参考子样本、仅变森林种子；lof_20k 为变参考子样本种子（波动来源不同，不混同解释）")
    rows_seed = []
    for seed in config.SEEDS:
        m1, t1 = train.fit_with_timing(train.make_iforest(*if_cfg, seed), Xn)
        ap1 = evaluate.ap(yva, train.anomaly_score(m1, Xva))
        m2, t2 = train.fit_with_timing(train.make_iforest(*if_cfg, seed), Xn_ref)
        ap2 = evaluate.ap(yva, train.anomaly_score(m2, Xva))
        ref_s = train.subsample_normal_indices(ytr, config.LOF_REF_SIZE, seed)
        m3, t3 = train.fit_with_timing(train.make_lof(lof_nn), Xtr[ref_s])
        ap3 = evaluate.ap(yva, train.anomaly_score(m3, Xva))
        rows_seed.append(dict(seed=seed, if_full_val_ap=ap1, if_20k_val_ap=ap2, lof_20k_val_ap=ap3))
    df_seeds = pd.DataFrame(rows_seed)
    seed_summary = {c: dict(mean=float(df_seeds[c].mean()), std=float(df_seeds[c].std()))
                    for c in df_seeds.columns if c != "seed"}
    log("\n" + df_seeds.to_string(index=False))
    log("均值±波动: " + json.dumps({k: f"{v['mean']:.4f}±{v['std']:.4f}" for k, v in seed_summary.items()}, ensure_ascii=False))

    # ---------------- 实验 6：PCA 基线 + 特征消融（v1.1 新增） ----------------
    log("实验 6 PCA 基线：重构误差异常评分，n_components ∈ {8,16,24}，验证集 AP 选型")
    pca_rows = []
    for nc in (8, 16, 24):
        row_pca, _, _, _, _ = run_pca_baseline(Xn, Xva, Xte, yva, yte, nc, config.SEEDS[0])
        pca_rows.append(row_pca)
        log(f"  PCA(n={nc}): 验证集 AP={row_pca['val_ap']:.4f}, 测试集 AP={row_pca['test_ap']:.4f}")
    best = max(pca_rows, key=lambda r: r["val_ap"])
    best_nc = int(best["config"].split("=")[1])
    log(f"  → 选定 n_components={best_nc}（验证集 AP={best['val_ap']:.4f}）")
    df_pca = pd.DataFrame(pca_rows)

    # 特征消融：29 特征 vs 仅 V1–V28（同一 n_components、同一缩放协议）
    log("实验 6b 特征消融：PCA 29 特征 vs 仅 V1–V28")
    Xv_all = train_df[data.V_COLS].to_numpy(dtype=float)
    scaler_v = RobustScaler().fit(Xv_all[normal_mask])  # 仅训练正常样本 fit
    Xv_n = scaler_v.transform(Xv_all[normal_mask])
    Xv_va = scaler_v.transform(val_df[data.V_COLS].to_numpy(dtype=float))
    Xv_te = scaler_v.transform(test_df[data.V_COLS].to_numpy(dtype=float))
    row_v, s_va_pca_v, s_te_pca_v, tau_pca_v, pca_v_model = run_pca_baseline(
        Xv_n, Xv_va, Xv_te, yva, yte, best_nc, config.SEEDS[0], label=f"PCA(n={best_nc}, 仅V1-V28)")
    best_29 = dict(best)
    best_29["model"] = f"PCA(n={best_nc}, 29特征)"
    df_pca_v = pd.DataFrame([best_29, row_v])
    log("\n" + df_pca_v.to_string(index=False))
    mf["pca"] = {"grid": df_pca.to_dict(orient="records"),
                 "feature_ablation": df_pca_v.to_dict(orient="records"),
                 "selected_n_components": best_nc}

    # PCA(V-only) 模型包（策划书 2026-11-05 §四方向一：研究结果接入系统）
    train.save_package(os.path.join(stage, "pca_v_seed42.joblib"),
                       model=pca_v_model, scaler=scaler_v, kind="pca_recon",
                       threshold=tau_pca_v, config_dict=dict(n_components=best_nc),
                       train_scope="pca_recon_normals", seed=config.SEEDS[0],
                       log_amount=False, val_metrics=dict(ap=row_v["val_ap"]),
                       feature_names=data.V_COLS)
    log(f"PCA(仅V) 模型包已写入暂存目录（阈值 {tau_pca_v:.6f}，28 维特征契约）")
    # 重载一致性：实验代码分数 vs 保存后重载推理分数
    pkg_pca = predict.load_model(os.path.join(stage, "pca_v_seed42.joblib"))
    reload_scores = predict.score_dataframe(test_df, pkg_pca)["anomaly_score"].to_numpy()
    pca_reload_diff = float(np.max(np.abs(reload_scores - s_te_pca_v)))
    pca_reload_ok = "PASS" if pca_reload_diff == 0.0 else f"FAIL (max_diff={pca_reload_diff})"
    log(f"PCA 模型包重载 vs 实验代码分数一致性: {pca_reload_ok}")
    mf["thresholds"]["PCA(V-only)"] = tau_pca_v
    mf["pca"]["reload_consistency"] = pca_reload_ok

    # ---------------- 实验 7：分数融合（优化方案 §四.3） ----------------
    log("实验 7 分数融合：rank 归一化等权平均（各组件分数在验证/测试集内各自归一化）")
    comp_us = {"IF-full": (s_va_if, s_te_if), "LOF-20k": (s_va_lof, s_te_lof),
               f"PCA(n={best_nc},仅V)": (s_va_pca_v, s_te_pca_v)}
    comp_ss = dict(comp_us, **{"LR(监督参照)": (s_va_lr, s_te_lr)})
    fusion_rows = [
        run_fusion("融合:IF+LOF+PCA(无监督)", comp_us, yva, yte),
        run_fusion("融合:IF+LOF+PCA+LR(含监督信号)", comp_ss, yva, yte, scope="fusion_rank_avg+lr"),
    ]
    df_fusion = pd.DataFrame(fusion_rows)
    log("\n" + df_fusion.to_string(index=False))
    mf["fusion"] = {"rows": df_fusion.to_dict(orient="records"),
                    "note": "rank 归一化等权平均；±LR 版本含监督信号，信息条件不同，不与无监督组混同比较"}

    # ---------------- 实验 8：少标签场景（优化方案 §四.3） ----------------
    log("实验 8 少标签：LR 仅用 k∈{10,50} 个训练欺诈标签（正常样本全量），5 次预注册抽样")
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
    mf["few_label"] = {"rows": df_few.to_dict(orient="records"),
                       "summary": few_summary.to_dict(orient="records"),
                       "note": "预注册种子 1000..1004，不挑选效果好的一次；对照为全标签 LR（342 个欺诈）"}

    # ---------------- 实验 9：评估协议增强（策划书 2026-11-05 §四方向三） ----------------
    log("实验 9 评估协议增强：主表 Wilson 区间 + 分时间段稳定性 + 误报漏报案例")
    # 9a. 主模型 precision/recall 的 Wilson 95% 区间（离散度提示，忽略时间相关）
    wilson_rows = []
    wilson_source = pd.concat([df_main, df_pca_v.iloc[[1]]], ignore_index=True)  # 含主模型 PCA(V)
    for _, r0 in wilson_source.iterrows():
        p_lo, p_hi = evaluate.wilson_interval(int(r0["TP"]), int(r0["TP"] + r0["FP"]))
        r_lo, r_hi = evaluate.wilson_interval(int(r0["TP"]), int(r0["TP"] + r0["FN"]))
        wilson_rows.append(dict(model=r0["model"], precision=f'{r0["precision"]:.4f}',
                                precision_ci95=f"[{p_lo:.3f}, {p_hi:.3f}]",
                                recall=f'{r0["recall"]:.4f}', recall_ci95=f"[{r_lo:.3f}, {r_hi:.3f}]"))
    df_wilson = pd.DataFrame(wilson_rows)
    log("\n" + df_wilson.to_string(index=False))
    log("口径: Wilson 区间仅反映计数离散（一条检出差异≈1/74≈1.35pp）；"
        "测试集为时间序列数据，区间忽略时间相关，不作为无条件置信证据。")

    # 9b. 分时间段稳定性（测试集按 Time 等宽 4 段；PCA(V) 与 LR 参照）
    t_te = test_df["Time"].to_numpy(dtype=float)
    segs = evaluate.time_segments(t_te, n_segments=4)
    seg_rows = []
    for name, s_te_x, tau_x in (("PCA(n=24,仅V)", s_te_pca_v, tau_pca_v), ("LR(监督参照)", s_te_lr, tau_lr)):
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
    mf["eval_protocol"] = {
        "wilson": df_wilson.to_dict(orient="records"),
        "wilson_note": "计数离散提示区间，忽略时间相关；测试集欺诈 74 条，一条≈1.35pp",
        "segments": df_segments.to_dict(orient="records"),
    }

    # 9c. 误报/漏报案例表（主模型 PCA(V)：FP top10 / FN 全部，含 Time/Amount/分数）
    te_res = test_df[["Time", "Amount"]].copy()
    te_res["score"] = s_te_pca_v
    te_res["pred"] = s_te_pca_v >= tau_pca_v
    fp_cases = te_res[(te_res["pred"]) & (yte == 0)].nlargest(10, "score")
    fp_cases = fp_cases.assign(case="FP（误报）")
    fn_cases = te_res[(~te_res["pred"]) & (yte == 1)].nlargest(10, "score")
    fn_cases = fn_cases.assign(case="FN（漏报）")
    df_cases = pd.concat([fp_cases, fn_cases], ignore_index=True)
    log(f"误报/漏报案例：FP top10 + FN {len(fn_cases)} 条（已写入 error_cases.csv）")


    # ---------------- 实验 10：冻结校准融合（策划书 2026-11-05 §四方向二） ----------------
    log("实验 10 冻结校准融合：训练期校准集建立分位映射（逐笔独立），验证集选权重")
    # 校准集：训练正常样本固定抽 10k（预注册 seed=100）。
    # 口径局限：IF-full 曾在全量训练正常样本上拟合，校准样本的 IF 分数分布偏低（见过训练数据），
    # 映射对未见数据偏保守；该局限如实记录，不影响"冻结映射、逐笔独立"的机制结论。
    calib_idx = train.subsample_normal_indices(ytr, 10_000, 100)
    Xc = Xtr[calib_idx]
    calib_scores = {
        "IF-full": train.anomaly_score(m_if, Xc),
        "LOF-20k": train.anomaly_score(m_lof, Xc),
        "PCA(n=24,仅V)": None,  # PCA 用 V-only 缩放矩阵，单独计算
    }
    Xc_v = scaler_v.transform(train_df.loc[train_df.index[calib_idx], data.V_COLS].to_numpy(dtype=float))
    calib_scores["PCA(n=24,仅V)"] = np.linalg.norm(
        Xc_v - pca_v_model.inverse_transform(pca_v_model.transform(Xc_v)), axis=1)

    # 冻结映射后的组件分数（验证/测试共享同一冻结校准分布 → 逐笔可独立评分）
    f_va = {k: frozen_percentile(v, calib_scores[k]) for k, (v, _) in comp_us.items()}
    f_te = {k: frozen_percentile(v, calib_scores[k]) for k, (_, v) in comp_us.items()}

    # 预注册权重网格（验证集 AP 选择）：等权 与 PCA 加权两档
    weight_grid = [("等权(1,1,1)", (1.0, 1.0, 1.0)), ("PCA×2(1,1,2)", (1.0, 1.0, 2.0))]
    keys = list(comp_us.keys())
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
        log(f"  冻结融合 {wname}: 验证 AP={freeze_rows[-1]['val_ap']:.4f}, 测试 AP={freeze_rows[-1]['test_ap']:.4f}, F2={m_fz['F2']:.4f}")
    best_fz = max(freeze_rows, key=lambda r: r["val_ap"])
    df_freeze = pd.DataFrame(freeze_rows + [dict(row_v, model="对照:PCA(n=24,仅V)")])
    log("冻结融合 vs PCA 对照:\n" + df_freeze[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_string(index=False))
    verdict = ("冻结融合优于 PCA（val_ap 与 test_ap 均更高）" if
               (best_fz["val_ap"] > row_v["val_ap"] and best_fz["test_ap"] > row_v["test_ap"])
               else "冻结融合不优于 PCA → 按停止条件保留为研究对照，不增加系统复杂度")
    log(f"停止条件判定: {verdict}")
    # 口径警示（同 test AP 比较）：批次排名融合测试 AP 0.340 > 冻结融合 0.311——
    # 冻结映射换来逐笔独立性，但排序质量相对按批排名口径下降；两者均远低于 PCA 0.695。
    mf["frozen_fusion"] = {"rows": df_freeze.to_dict(orient="records"), "verdict": verdict,
                           "calib_note": "校准集=训练正常样本 10k（seed=100 预注册）；IF-full 见过校准样本，其分位映射偏保守（如实记录）"}

    # ---------------- 一致性校验：逐条 vs 批量 ----------------
    pkg = predict.load_model(os.path.join(stage, "if_full_seed42.joblib"))
    sample = test_df.sample(200, random_state=0)
    batch_scores = predict.score_dataframe(sample, pkg)["anomaly_score"].to_numpy()
    single_scores = np.array([predict.score_single(r, pkg)["anomaly_score"] for _, r in sample.iterrows()])
    max_diff = float(np.max(np.abs(batch_scores - single_scores)))
    consistency = "PASS" if max_diff == 0.0 else f"FAIL (max_diff={max_diff})"
    log(f"逐条与批量评分一致性: {consistency}")
    # 发布（publish）在全部落盘之后执行，见 write_summary 之后。

    # ---------------- 图表 ----------------
    make_figures(fig_dir, yte, s_te_if, s_te_lof, s_te_lr, tau_if, df_thresholds)

    # ---------------- 落盘（全部写入本次 run 目录） ----------------
    df_main.to_csv(os.path.join(res_dir, "algo_comparison.csv"), index=False)
    df_ablation_train.to_csv(os.path.join(res_dir, "train_mode_ablation.csv"), index=False)
    df_ablation_amt.to_csv(os.path.join(res_dir, "amount_ablation.csv"), index=False)
    df_thresholds.to_csv(os.path.join(res_dir, "threshold_analysis.csv"), index=False)
    pd.DataFrame(rate_rows).to_csv(os.path.join(res_dir, "alert_rate_curve.csv"), index=False)
    df_seeds.to_csv(os.path.join(res_dir, "seed_stability.csv"), index=False)
    df_pca.to_csv(os.path.join(res_dir, "pca_baseline.csv"), index=False)
    df_pca_v.to_csv(os.path.join(res_dir, "pca_feature_ablation.csv"), index=False)
    df_fusion.to_csv(os.path.join(res_dir, "fusion.csv"), index=False)
    df_few.to_csv(os.path.join(res_dir, "few_label.csv"), index=False)
    few_summary.to_csv(os.path.join(res_dir, "few_label_summary.csv"), index=False)
    df_wilson.to_csv(os.path.join(res_dir, "wilson_intervals.csv"), index=False)
    df_segments.to_csv(os.path.join(res_dir, "time_segments.csv"), index=False)
    df_cases.to_csv(os.path.join(res_dir, "error_cases.csv"), index=False)
    df_freeze.to_csv(os.path.join(res_dir, "frozen_fusion.csv"), index=False)

    mf["timing"]["total_sec"] = round(time.perf_counter() - t_start, 2)
    mf["algo_comparison"] = df_main[["model", "threshold", "val_ap", "test_ap", "recall", "F2"]].to_dict(orient="records")
    mf["consistency"] = consistency
    manifest_mod.save(mf, os.path.join(run_dir, "manifest.json"))

    write_summary(run_dir, d, df_main, df_ablation_train, df_ablation_amt, df_thresholds,
                  df_seeds, seed_summary, consistency, if_cfg, lof_nn, run_id,
                  df_pca, df_pca_v, best_nc, df_fusion, df_few, few_summary,
                  df_wilson, df_segments, df_freeze, verdict)

    # ---------------- 全部落盘完成 → 最后才发布默认模型（保护闭合） ----------------
    # 发布置于 summary/manifest 之后：任何后续步骤失败时 run 标 failed，
    # models/ 默认包绝不会来自一个 status=failed 的运行。
    if consistency == "PASS" and pca_reload_ok == "PASS":
        publish_models(run_dir, run_id, config.MODELS_DIR)
        mf["models"] = {f: manifest_mod.sha256_file(os.path.join(config.MODELS_DIR, f))
                        for f in pkg_names}
        manifest_mod.save(mf, os.path.join(run_dir, "manifest.json"))
    else:
        raise RuntimeError(f"一致性检查未通过（逐条vs批量={consistency}；PCA重载={pca_reload_ok}），"
                           "默认模型保持未切换")
    log(f"全部结果、图表、manifest、summary 与默认模型发布均完成（status=completed）")


def make_figures(fig_dir, yte, s_if, s_lof, s_lr, tau_if, df_th):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, s in (("IF-full", s_if), ("LOF-20k", s_lof), ("LR 参照", s_lr)):
        r, p = evaluate.pr_curve_points(yte, s)
        ax.plot(r, p, label=f"{name} (AP={evaluate.ap(yte, s):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("测试集 PR 曲线")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pr_curves.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for cls, label in ((0, "正常"), (1, "欺诈")):
        ax.hist(s_if[yte == cls], bins=80, alpha=0.6, label=label, density=True)
    ax.axvline(tau_if, color="red", ls="--", label="验证集 F2 阈值")
    ax.set_xlabel("异常分数"); ax.set_ylabel("密度"); ax.set_title("测试集分数分布（IF-full）")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "score_dist.png"), dpi=150); plt.close(fig)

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
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "confusion.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(df_th["alerts"], df_th["recall"], marker="o", label="召回率")
    ax.plot(df_th["alerts"], df_th["precision"], marker="s", label="精确率")
    ax.set_xlabel("测试集告警数"); ax.set_ylabel("指标"); ax.set_title("阈值→告警量→召回/精确率")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "threshold_alerts.png"), dpi=150); plt.close(fig)


def write_summary(run_dir, d, df_main, df_tr, df_amt, df_th, df_seeds, seed_summary,
                  consistency, if_cfg, lof_nn, run_id, df_pca, df_pca_v, best_nc,
                  df_fusion, df_few, few_summary, df_wilson, df_segments, df_freeze, fz_verdict):
    lines = [
        "# 实验汇总（真实运行输出，v1.1）", "",
        f"- run_id: `{run_id}`（完整 manifest 见 manifest.json）",
        f"- 数据: SHA-256 `{d['sha256'][:16]}...`，原始 {d['raw_n']} 条 → 去重后 {d['dedup']['n_after']} 条（移除 {d['dedup']['removed']}）",
        f"- 划分: " + "; ".join(f"{k} {v['n']}条/欺诈{v['fraud']}" for k, v in d["report"].items()),
        f"- 锁定配置: IF {if_cfg}（验证集 AP 选择）; LOF n_neighbors={lof_nn}; 种子 {config.SEEDS}",
        f"- 阈值规则: v1.1 同分组修复（唯一分数值枚举；F2 最大 → FP 最少 → 阈值最高）",
        f"- 环境: {config.HARDWARE_NOTE}", "",
        "## 实验 1 算法比较（测试集，验证集 F2 阈值）", df_main.to_markdown(index=False), "",
        "## 实验 2 训练方式消融",
        df_tr[["model", "val_ap", "test_ap", "recall", "precision", "F2", "alerts"]].to_markdown(index=False), "",
        "## 实验 3 金额变换消融（预处理消融）",
        df_amt[["model", "config", "val_ap", "test_ap", "recall", "F2"]].to_markdown(index=False), "",
        "## 实验 4 阈值分析", df_th.to_markdown(index=False), "",
        "## 实验 5 随机性（验证集 AP，均值±波动；if_* 为固定参考集变森林种子，lof 为变参考子样本）",
        json.dumps({k: f"{v['mean']:.4f}±{v['std']:.4f}" for k, v in seed_summary.items()}, ensure_ascii=False, indent=2), "",
        f"## 实验 6 PCA 基线（n_components ∈ {{8,16,24}}，验证集 AP 选出 n={best_nc}）",
        df_pca.to_markdown(index=False), "",
        "## 实验 6b PCA 特征消融（29 特征 vs 仅 V1–V28）",
        df_pca_v.to_markdown(index=False), "",
        "## 实验 7 分数融合（rank 归一化等权平均；±LR 版含监督信号，信息条件不同）",
        df_fusion.to_markdown(index=False), "",
        "## 实验 8 少标签 LR（k 个训练欺诈标签，5 次预注册抽样）",
        df_few.to_markdown(index=False), "",
        "### 少标签汇总（均值±波动）",
        few_summary.to_markdown(index=False), "",
        "## 实验 9 评估协议增强（Wilson 区间 / 分时间段 / 误报漏报案例）",
        "### Wilson 95% 区间（计数离散提示，忽略时间相关，不作为无条件置信证据）",
        df_wilson.to_markdown(index=False), "",
        "### 分时间段稳定性（测试集 Time 等宽 4 段，固定阈值）",
        df_segments.to_markdown(index=False), "",
        "### 误报/漏报案例",
        "主模型 PCA(n=24, 仅V)：FP top10 与 FN 漏报见 results/error_cases.csv（含 Time/Amount/分数）。", "",
        "## 实验 10 冻结校准融合（分位映射逐笔独立；验证集选权重；不优于 PCA 则保留为对照）",
        df_freeze[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_markdown(index=False), "",
        f"停止条件判定: {fz_verdict}", "",
        f"- 逐条 vs 批量评分一致性: {consistency}", "",
        "说明: 主实验 IF/LOF 仅用训练集正常样本拟合（半监督设定）；LR 为使用全部标签的监督参照，"
        "两者信息条件不同。AP=average_precision_score；trapz PR-AUC 为梯形积分，单独列示。",
        "alert_rate_curve 为限额筛选视角（报告实际告警数，同分可超额），非单笔阈值判定。",
        "测试集欺诈仅 74 条，一条检出差异≈1.35 个百分点，小幅差异解释需注明样本限制。",
    ]
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
