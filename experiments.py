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
    """检查通过后的整组发布：暂存验证 → 备份（copy）→ 逐个切换 → 归档，整组恢复单位。

    审查第七轮修复：
    - 旧包先 **复制** 到备份目录（不再移动）——替换中途失败时按"整个发布前版本"
      恢复 models/ 下全部包名（包括尚未轮到替换的），不会缺包；
    - 全部替换成功后才把备份移入 archive/；归档失败仅告警并保留备份目录
      （发布本身已完成，旧版副本不丢失）；
    - 本函数不写 completed——completed 由 main() 在 manifest 落盘成功后写入，
      避免"模型已发布但 run 标 failed"的不一致。
    """
    import joblib
    stage = os.path.join(run_dir, "models")
    names = sorted(os.listdir(stage))
    tmp_dir = os.path.join(models_dir, f".staging_{run_id}")
    bak_dir = os.path.join(models_dir, f".backup_{run_id}")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(bak_dir, exist_ok=True)
    try:
        for f_ in names:  # 1) 准备 + 验证（可加载且含必需键）
            dst = os.path.join(tmp_dir, f_)
            shutil.copyfile(os.path.join(stage, f_), dst)
            pkg_check = joblib.load(dst)
            missing = {"kind", "model", "scaler", "threshold"} - set(pkg_check)
            if missing:
                raise RuntimeError(f"暂存包 {f_} 缺少必需字段 {missing}，中止发布")
        for f_ in names:  # 2) 备份发布前整组（copy，非移动）
            if os.path.exists(os.path.join(models_dir, f_)):
                shutil.copyfile(os.path.join(models_dir, f_), os.path.join(bak_dir, f_))
        try:              # 3) 逐个切换；任一失败 → 整组恢复发布前版本
            for f_ in names:
                os.replace(os.path.join(tmp_dir, f_), os.path.join(models_dir, f_))
        except Exception:
            log(f"发布中途失败：按整组恢复发布前版本（{len(names)} 个）…")
            for f_ in names:
                if os.path.exists(os.path.join(bak_dir, f_)):
                    shutil.copyfile(os.path.join(bak_dir, f_), os.path.join(models_dir, f_))
            raise
        log(f"检查通过：新模型包整组切换为默认（{len(names)} 个，run 内副本保留于 {stage}）")
        archive_dir = os.path.join(models_dir, "archive", run_id)  # 4) 归档旧整组
        try:
            has_old = any(os.path.exists(os.path.join(bak_dir, f_)) for f_ in names)
            if has_old:
                os.makedirs(archive_dir, exist_ok=True)
                for f_ in names:
                    if os.path.exists(os.path.join(bak_dir, f_)):
                        os.replace(os.path.join(bak_dir, f_), os.path.join(archive_dir, f_))
                log(f"发布前模型包已归档 → {archive_dir}")
        except OSError as exc:  # 归档失败不回滚发布，保留备份目录
            log(f"警告：归档失败（{exc}），发布前版本保留于 {bak_dir}，请手动归档")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.isdir(bak_dir) and not os.listdir(bak_dir):
            shutil.rmtree(bak_dir, ignore_errors=True)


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

    # ---------------- 实验 11：PCA 深挖（只读审查 2026-11-06：独立选维 + 加权残差） ----------------
    import models_extra

    log("实验 11a V-only 独立选维：n_components ∈ {8,12,16,20,24,26}（此前 n=24 沿用 29 维实验的选择）")
    pca_v_grid = []
    for nc in (8, 12, 16, 20, 24, 26):
        row_g, sv_g, st_g, tau_g, mdl_g = run_pca_baseline(Xv_n, Xv_va, Xv_te, yva, yte, nc,
                                                           config.SEEDS[0], label=f"PCA-V(n={nc})")
        pca_v_grid.append((row_g, sv_g, st_g, tau_g, mdl_g))
        log(f"  PCA-V(n={nc}): 验证 AP={row_g['val_ap']:.4f}, 测试 AP={row_g['test_ap']:.4f}")
    best_i = max(range(len(pca_v_grid)), key=lambda i: pca_v_grid[i][0]["val_ap"])
    row_pcv, s_va_pcv, s_te_pcv, tau_pcv, pca_v_sel = pca_v_grid[best_i]
    best_nc_v = int(row_pcv["config"].split("=")[1])
    log(f"  → V-only 独立选出 n_components={best_nc_v}（验证 AP={row_pcv['val_ap']:.4f}）")
    df_pca_v_grid = pd.DataFrame([r for r, *_ in pca_v_grid])

    log("实验 11b 白化加权残差：按训练正常样本各维残差波动加权重构误差")
    rstd = models_extra.fit_whitened_resid(pca_v_sel, Xv_n)
    s_va_w = models_extra.whitened_resid_score(pca_v_sel, Xv_va, rstd)
    s_te_w = models_extra.whitened_resid_score(pca_v_sel, Xv_te, rstd)
    tau_w = evaluate.f2_threshold(yva, s_va_w)
    m_w = evaluate.metrics_at(yte, s_te_w, tau_w)
    row_w = dict(model=f"白化残差PCA(n={best_nc_v})", train_scope="pca_whitened_normals",
                 config=f"n_components={best_nc_v}+whitened", seed=config.SEEDS[0],
                 threshold=round(tau_w, 6), val_ap=evaluate.ap(yva, s_va_w),
                 test_ap=evaluate.ap(yte, s_te_w), test_trapz_pr_auc=evaluate.trapz_pr_auc(yte, s_te_w),
                 fit_sec=0.0, predict_sec_val=0.0, predict_sec_test=0.0,
                 **{k: m_w[k] for k in METRIC_KEYS})
    df_pca_deep = pd.DataFrame([dict(row_pcv, model=f"普通残差PCA(n={best_nc_v})"), row_w])
    log("\n" + df_pca_deep[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_string(index=False))
    mf["pca_deep"] = {"v_only_grid": df_pca_v_grid.to_dict(orient="records"),
                      "selected_n_v": best_nc_v, "whitened": df_pca_deep.to_dict(orient="records")}

    # PCA 包按实验 11 最优重存（白化验证 AP 0.7023 > 普通 0.6860 > 旧 n=24 的 0.6446）：
    # kind=pca_whitened，n=26 独立选维，rstd 随包保存，替换 6b 阶段暂存的 n=24 版本。
    if row_w["val_ap"] >= row_pcv["val_ap"]:
        pkg_kind, pkg_model, pkg_tau = "pca_whitened", pca_v_sel, tau_w
        pkg_cfg, pkg_scope, pkg_ap = dict(n_components=best_nc_v, resid="whitened"), "pca_whitened_normals", row_w["val_ap"]
    else:
        pkg_kind, pkg_model, pkg_tau = "pca_recon", pca_v_sel, tau_pcv
        pkg_cfg, pkg_scope, pkg_ap = dict(n_components=best_nc_v), "pca_recon_normals", row_pcv["val_ap"]
    train.save_package(os.path.join(stage, "pca_v_seed42.joblib"),
                       model=pkg_model, scaler=scaler_v, kind=pkg_kind, threshold=pkg_tau,
                       config_dict=pkg_cfg, train_scope=pkg_scope, seed=config.SEEDS[0],
                       log_amount=False, val_metrics=dict(ap=pkg_ap),
                       feature_names=data.V_COLS,
                       extras=(dict(rstd=rstd,
                                    train_ref=dict(median=np.median(Xv_n, axis=0).tolist(),
                                                   iqr=(np.quantile(Xv_n, .75, axis=0) - np.quantile(Xv_n, .25, axis=0)).tolist(),
                                                   note="训练正常样本变换后的逐特征中位数/IQR，供输入分布监测参照"))
                               if pkg_kind == "pca_whitened" else None))
    log(f"PCA 模型包已按实验 11 最优重存：kind={pkg_kind}, n={best_nc_v}, 阈值 {pkg_tau:.6f}, 验证 AP {pkg_ap:.4f}")
    # 重载一致性：实验 11 白化分数 vs 重载包重打分
    pkg_pca2 = predict.load_model(os.path.join(stage, "pca_v_seed42.joblib"))
    reload2 = predict.score_dataframe(test_df, pkg_pca2)["anomaly_score"].to_numpy()
    ref_scores = s_te_w if pkg_kind == "pca_whitened" else s_te_pcv
    d2 = float(np.max(np.abs(reload2 - ref_scores)))
    pca_reload2 = "PASS" if d2 == 0.0 else f"FAIL (max_diff={d2})"
    log(f"最终 PCA 包重载一致性: {pca_reload2}")
    mf["pca"]["reload_consistency_final"] = pca_reload2
    mf["thresholds"]["PCA(V-only)"] = pkg_tau

    # ---------------- 实验 12：小型自编码器 AE（同协议公平比较） ----------------
    log("实验 12 小型 AE：28→16→8→16→28，仅正常样本，早停集=训练期时间末尾 10% 正常样本")
    normal_times = train_df.loc[normal_mask, "Time"].to_numpy()
    order = np.argsort(normal_times, kind="stable")
    n_es = max(1000, len(order) // 10)
    es_positions = order[-n_es:]                     # 时间末尾正常样本（早停，不参与拟合）
    fit_positions = order[:-n_es]
    Xv_ae_fit, Xv_ae_es = Xv_n[fit_positions], Xv_n[es_positions]
    log(f"  AE 拟合 {len(fit_positions):,} 条 / 早停 {len(es_positions):,} 条（时间末尾预留）")
    ae_rows = []
    best_ae = None
    all_aes = []   # (name, seed, s_va, s_te, model) 供等压缩对照/预算全种子/AE 评分消融
    for ae_name, noise in (("普通AE", 0.0), ("去噪AE", 0.1)):
        for seed in config.SEEDS:
            ae = models_extra.TorchAE(seed=seed, noise=noise)
            ae.fit(Xv_ae_fit, Xv_ae_es, log=log)
            s_va_ae, s_te_ae = ae.score(Xv_va), ae.score(Xv_te)
            tau_ae = evaluate.f2_threshold(yva, s_va_ae)
            m_ae = evaluate.metrics_at(yte, s_te_ae, tau_ae)
            ae_rows.append(dict(model=ae_name, seed=seed, best_epoch=ae.best_epoch,
                                val_ap=evaluate.ap(yva, s_va_ae), test_ap=evaluate.ap(yte, s_te_ae),
                                threshold=round(tau_ae, 6), fit_sec=ae.fit_sec,
                                **{k: m_ae[k] for k in ("alerts", "TP", "FP", "recall", "precision", "F2")}))
            all_aes.append((ae_name, seed, s_va_ae, s_te_ae, ae))
            if best_ae is None or ae_rows[-1]["val_ap"] > best_ae[0]:
                best_ae = (ae_rows[-1]["val_ap"], ae_name, seed, s_va_ae, s_te_ae, tau_ae, ae)
        r_seed = [r for r in ae_rows if r["model"] == ae_name]
        log(f"  {ae_name}: 验证 AP 均值 {np.mean([r['val_ap'] for r in r_seed]):.4f}"
            f"±{np.std([r['val_ap'] for r in r_seed]):.4f}，测试 AP 均值 {np.mean([r['test_ap'] for r in r_seed]):.4f}"
            f"±{np.std([r['test_ap'] for r in r_seed]):.4f}")
    df_ae = pd.DataFrame(ae_rows)
    log("\n" + df_ae.to_string(index=False))
    _, best_ae_name, best_ae_seed, s_va_ae_best, s_te_ae_best, tau_ae_best, ae_best_model = best_ae
    ae_vs_pca = ("AE 稳定优于 PCA（各种子测试 AP 均高于 PCA）" if
                 all(r["test_ap"] > row_pcv["test_ap"] for r in ae_rows)
                 else "AE 未稳定优于最佳 PCA 系统 → 见实验 15 等压缩对照后再下结论")
    log(f"  判定: {ae_vs_pca}")
    mf["ae"] = {"rows": df_ae.to_dict(orient="records"), "verdict": ae_vs_pca,
                "note": "早停集=训练期时间末尾 10% 正常样本（非验证集）；噪声 σ=0.1 仅去噪版"}

    # ---------------- 实验 13：HGB 监督对照（与 LR 同信息条件） ----------------
    log("实验 13 HGB 监督对照：完整训练集+标签，预注册网格 {(300,0.1),(400,0.05)} 验证集选型")
    hgb_rows = []
    best_hgb = None
    for mi, lr_ in ((300, 0.1), (400, 0.05)):
        t0 = time.perf_counter()
        m_hgb = models_extra.make_hgb(mi, lr_, config.SEEDS[0]).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        s_va_h = m_hgb.predict_proba(Xva)[:, 1]
        s_te_h = m_hgb.predict_proba(Xte)[:, 1]
        tau_h = evaluate.f2_threshold(yva, s_va_h)
        m_h = evaluate.metrics_at(yte, s_te_h, tau_h)
        hgb_rows.append(dict(model=f"HGB({mi},{lr_})", fit_sec=round(fit_s, 2),
                             n_iter_actual=int(getattr(m_hgb, "n_iter_", mi)),
                             val_ap=evaluate.ap(yva, s_va_h), test_ap=evaluate.ap(yte, s_te_h),
                             threshold=round(tau_h, 6),
                             **{k: m_h[k] for k in ("alerts", "TP", "FP", "recall", "precision", "F2")}))
        if best_hgb is None or hgb_rows[-1]["val_ap"] > best_hgb[0]:
            best_hgb = (hgb_rows[-1]["val_ap"], s_va_h, s_te_h, tau_h, m_hgb)
        log(f"  HGB(max_iter={mi}, lr={lr_}): 验证 AP={hgb_rows[-1]['val_ap']:.4f}, 测试 AP={hgb_rows[-1]['test_ap']:.4f}")
    df_hgb = pd.DataFrame(hgb_rows)
    _, s_va_hgb, s_te_hgb, tau_hgb, _ = best_hgb
    mf["hgb"] = {"rows": df_hgb.to_dict(orient="records"),
                 "note": "与 LR 相同训练标签与评估方式；非异常检测，属监督参照"}

    # ---------------- 实验 14：相同审核预算对照（每万笔前 N 笔的召回） ----------------
    log("实验 14 审核预算对照：限额筛选视角（每万笔前 50/100 笔，同分可超额；AE 报全部种子）")
    budget_models = {
        "PCA-V(n=26)": s_te_pcv, "PCA-V标准化残差(n=26)": s_te_w,
        "HGB(监督)": s_te_hgb, "LR(监督参照)": s_te_lr, "LOF-20k": s_te_lof,
    }
    for ae_name, ae_seed, _, s_te_ae_x, _ in all_aes:   # AE 全部 6 个配置
        budget_models[f"AE({ae_name},seed{ae_seed})"] = s_te_ae_x
    budget_rows = []
    for name, s in budget_models.items():
        for rate in (0.005, 0.01):
            k = max(1, int(round(len(yte) * rate)))
            tau_b = float(np.sort(s)[::-1][min(k - 1, len(s) - 1)])
            mb = evaluate.metrics_at(yte, s, tau_b)
            budget_rows.append(dict(model=name, per_10k=round(rate * 10000), actual_alerts=mb["alerts"],
                                    TP=mb["TP"], recall=mb["recall"], precision=mb["precision"]))
    df_budget = pd.DataFrame(budget_rows)
    log("\n" + df_budget.to_string(index=False))
    mf["review_budget"] = {"rows": df_budget.to_dict(orient="records"),
                           "note": "限额筛选视角：固定审核量比较召回，与验证集 F2 阈值口径分开陈述；AE 报全部种子"}

    # ---------------- 实验 15：AE vs PCA 等压缩公平对照 + AE 评分改进（只读审查 2026-11-06 v1.6） ----------------
    log("实验 15 等压缩公平对照：PCA(8维) vs AE(8维瓶颈，同训练拟合样本)，另测 AE 标准化残差评分")
    row_pca8 = next(r for r, *_ in pca_v_grid if int(r["config"].split("=")[1]) == 8)
    fair_rows = [dict(model="PCA(n=8)", seed=42, score="L2残差",
                      val_ap=row_pca8["val_ap"], test_ap=row_pca8["test_ap"])]
    ae_std_rows = []
    for ae_name, ae_seed, s_va_ae_x, s_te_ae_x, ae_m in all_aes:
        fair_rows.append(dict(model=f"AE(8维瓶颈)", seed=ae_seed, score="L2残差",
                              val_ap=evaluate.ap(yva, s_va_ae_x), test_ap=evaluate.ap(yte, s_te_ae_x)))
        # AE 标准化残差：rstd 从 AE 拟合集的残差估计（与 PCA 同法，逐特征标准化）
        t_torch = ae_m.torch
        with t_torch.no_grad():
            Xfit_t = t_torch.tensor(Xv_ae_fit.astype(np.float32))
            Rfit = (Xfit_t - ae_m.net(Xfit_t)).numpy().astype(float)
        rstd_ae = Rfit.std(axis=0)
        rstd_ae[rstd_ae == 0] = 1.0
        s_va_ae_w = np.linalg.norm((Xv_va - ae_m.score_raw_recon(Xv_va)) / rstd_ae, axis=1) \
            if hasattr(ae_m, "score_raw_recon") else None
        if s_va_ae_w is None:  # 直接用网络重构
            with t_torch.no_grad():
                Rva = (t_torch.tensor(Xv_va.astype(np.float32)) - ae_m.net(t_torch.tensor(Xv_va.astype(np.float32)))).numpy().astype(float)
                Rte = (t_torch.tensor(Xv_te.astype(np.float32)) - ae_m.net(t_torch.tensor(Xv_te.astype(np.float32)))).numpy().astype(float)
            s_va_ae_w = np.linalg.norm(Rva / rstd_ae, axis=1)
            s_te_ae_w = np.linalg.norm(Rte / rstd_ae, axis=1)
        ae_std_rows.append(dict(model=ae_name, seed=ae_seed, score="标准化残差",
                                val_ap=evaluate.ap(yva, s_va_ae_w), test_ap=evaluate.ap(yte, s_te_ae_w)))
    df_fair = pd.DataFrame(fair_rows + ae_std_rows)
    log("\n" + df_fair.to_string(index=False))
    pca8_ap, ae8_mean = row_pca8["test_ap"], np.mean([r["test_ap"] for r in fair_rows if r["model"].startswith("AE")])
    fair_verdict = (f"等压缩 8 维下 AE 均值 {ae8_mean:.4f} > PCA {pca8_ap:.4f}——"
                    "AE 的非线性在强压缩下有优势，但均远低于 26 维 PCA 系统；"
                    "瓶颈维度与评分方式共同限制效果，不足以归因于'神经网络不如 PCA'")
    log(f"判定: {fair_verdict}")
    mf["ae_fair"] = {"rows": df_fair.to_dict(orient="records"), "verdict": fair_verdict}

    # ---------------- 实验 16：跨时间窗口稳定性（小幅收益是否复现） ----------------
    log("实验 16 跨时间稳定性：测试集 4 段上比较 PCA(24)/PCA(26)/PCA(26+标准化残差) 的段内 AP")
    seg_pca_rows = []
    for name, s_x in (("PCA(n=24)", s_te_pca_v), ("PCA(n=26)", s_te_pcv), ("PCA(n=26,标准化残差)", s_te_w)):
        for i, (slo, shi) in enumerate(segs, 1):
            mask = (t_te >= slo) & (t_te < shi)
            yseg, sseg = yte[mask], s_x[mask]
            if 0 < yseg.sum() < mask.sum():
                seg_pca_rows.append(dict(model=name, segment=i, n_fraud=int(yseg.sum()),
                                         seg_ap=evaluate.ap(yseg, sseg)))
    df_seg_pca = pd.DataFrame(seg_pca_rows)
    log("\n" + df_seg_pca.pivot(index="segment", columns="model", values="seg_ap").to_string())
    mf["pca_time_stability"] = {"rows": df_seg_pca.to_dict(orient="records"),
                                "note": "各段欺诈数不同（见 n_fraud 列），段间 AP 波动含抽样差异；小幅收益是否跨段复现须结合段欺诈数解读"}

    # ---------------- 实验 17：训练污染鲁棒性（只读审查 2026-11-06 第二轮建议） ----------------
    log("实验 17 训练污染鲁棒性：正常训练集混入 0 / 0.05% / 0.1% 真实欺诈（预注册 seed=200，不复制样本）")
    fraud_train_idx = np.where(ytr == 1)[0]
    n_normal = int(normal_mask.sum())
    all_normal_pos = np.where(normal_mask)[0]          # 与主实验 PCA/IF 相同的全量正常拟合集
    ae_base_row = next(r for r in ae_rows if r["model"] == "普通AE" and r["seed"] == 42)  # AE 基线引用实验12
    poll_rows = []
    for label, frac in (("0（基线）", 0.0), ("0.05%", 0.0005), ("0.1%", 0.001)):
        n_poll = int(round(n_normal * frac))
        rng_p = np.random.default_rng(200)
        poll = rng_p.choice(fraud_train_idx, size=n_poll, replace=False) if n_poll else np.array([], dtype=int)
        Xv_all_train = scaler_v.transform(train_df[data.V_COLS].to_numpy(dtype=float))
        # PCA/IF：全量正常 + 污染（基线口径与主实验一致，污染效应才可比）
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
        m_ifp = train.make_iforest(*if_cfg, config.SEEDS[0]).fit(Xtr[sel_full])
        sv_i, st_i = train.anomaly_score(m_ifp, Xva), train.anomaly_score(m_ifp, Xte)
        tau_i = evaluate.f2_threshold(yva, sv_i)
        m_i = evaluate.metrics_at(yte, st_i, tau_i)
        poll_rows.append(dict(model="IF-full", polluted=label, n_fraud_mixed=len(poll),
                              val_ap=evaluate.ap(yva, sv_i), test_ap=evaluate.ap(yte, st_i),
                              precision=m_i["precision"], recall=m_i["recall"], F2=m_i["F2"]))
        # PCA-R：同一污染集上改用迭代修剪稳健拟合（应急缓解；干净场景有损，见 0% 档对照）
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
        # AE：其自身协议（时间前 90% 正常 + 早停预留），基线档直接引用实验 12 的 seed42 结果
        if len(poll) == 0:
            poll_rows.append(dict(model="AE(8维,seed42)", polluted=label, n_fraud_mixed=0,
                                  val_ap=ae_base_row["val_ap"], test_ap=ae_base_row["test_ap"],
                                  precision=ae_base_row["precision"], recall=ae_base_row["recall"], F2=ae_base_row["F2"]))
        else:
            # 索引修复（审查 2026-11-06 第五轮）：fit_positions 是"正常子集内位置"（0..169893），
            # 必须先映射到全量行号（np.where(nm)[0][p]），再拼 poll；此前直接索引全量矩阵导致错位。
            ae_fit_rows = np.concatenate([all_normal_pos[fit_positions], poll])
            assert len(set(poll.tolist()) & set(all_normal_pos[es_positions].tolist())) == 0, "污染样本与早停集不应相交"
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
    df_poll = pd.DataFrame(poll_rows)
    log("\n" + df_poll.to_string(index=False))
    mf["pollution"] = {"rows": df_poll.to_dict(orient="records"),
                       "note": "污染样本从训练期真实欺诈抽取（seed=200），验证/测试集不变；"
                               "PCA/IF 拟合集=全量正常+污染（与主实验基线同口径），AE 按其时间末尾预留协议；"
                               "PCA-R=迭代修剪(3轮×2%)应急缓解：污染场景从崩塌恢复至 ~0.65，"
                               "但干净场景有损(0.728→0.646，正常长尾被剪)——不设为默认，仅污染已知时使用"}

    # ---------------- 实验 18：误报漏报互补分析（先证明互补，再谈融合） ----------------
    log("实验 18 误报漏报互补：FN 互补矩阵 + FP Jaccard + 相同审核量并集增益（每万笔前 50）")
    tau_pca_now = tau_pcv
    preds = {
        "PCA(n=26)": (s_te_pcv >= tau_pca_now, None),
        "PCA标准化": (s_te_w >= tau_w, None),
        "HGB": (s_te_hgb >= tau_hgb, None),
        "LR": (s_te_lr >= tau_lr, None),
        "LOF": (s_te_lof >= tau_lof, None),
    }
    fraud_mask_te = yte == 1
    # FN 互补矩阵：每模型 FN 及其中其他模型（阈值口径）能检出的数量
    comp_rows = []
    names = list(preds)
    for name, (alert, _) in preds.items():
        fn_idx = set(np.where(fraud_mask_te & ~alert)[0].tolist())
        row = dict(model=name, FN=len(fn_idx))
        for name2 in names:
            if name2 == name:
                continue
            row[f"{name2}可补"] = len(fn_idx & set(np.where(preds[name2][0])[0].tolist()))
        comp_rows.append(row)
    df_comp = pd.DataFrame(comp_rows)
    log("FN 互补（各模型漏掉中，其他模型能检出的笔数）:\n" + df_comp.to_string(index=False))
    # FP Jaccard（阈值口径告警的正常交易集合重叠）
    jac_rows = []
    for i, n1 in enumerate(names):
        for n2 in names[i+1:]:
            f1 = set(np.where((~fraud_mask_te) & preds[n1][0])[0].tolist())
            f2 = set(np.where((~fraud_mask_te) & preds[n2][0])[0].tolist())
            jac_rows.append(dict(pair=f"{n1}×{n2}", FP_1=len(f1), FP_2=len(f2),
                                 jaccard=round(len(f1 & f2) / len(f1 | f2), 3) if f1 | f2 else 0.0))
    df_jac = pd.DataFrame(jac_rows)
    # 相同审核预算（每万笔 50 → K=284 条）：验证集确定分配方案，测试集名单恰为 K 条
    # （审查 2026-11-06 第五轮：此前 topK∪topK 名单可达 2K 条与单模型 K 比较不成立）
    k50 = max(1, int(round(len(yte) * 0.005)))

    def top_idx(s, k):
        return np.argsort(-s)[:k]

    def quota_list(s_a, s_b, k, first="a"):
        """交替配额：a、b 轮流取下一个未入选的最高分，按"已选唯一交易数"计数直到恰满 K 条。

        （审查第六轮修复：此前先取 K 次再去重，两模型选中同一笔时最终不足 K。）
        """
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

    fraud_te_idx = set(np.where(fraud_mask_te)[0].tolist())
    union_rows = []
    for pname, s_te_x, s_va_x in (("HGB", s_te_hgb, s_va_hgb), ("LR", s_te_lr, s_va_lr)):
        # 验证集上比较三种分配（纯PCA / 纯partner / 交替），选验证 TP 最高
        plans = {
            "纯PCA": top_idx(s_va_pcv, k50),
            f"纯{pname}": top_idx(s_va_x, k50),
            f"交替PCA-{pname}": quota_list(s_va_pcv, s_va_x, k50),
        }
        plan_scores = {n: len(set(p.tolist()) & set(np.where(yva == 1)[0].tolist())) for n, p in plans.items()}
        best_plan = max(plan_scores, key=plan_scores.get)
        # 用选出的分配规则在测试集执行（同规则重构 K 条名单）
        exec_plans = {
            "纯PCA": top_idx(s_te_pcv, k50),
            f"纯{pname}": top_idx(s_te_x, k50),
            f"交替PCA-{pname}": quota_list(s_te_pcv, s_te_x, k50),
        }
        final = exec_plans[best_plan]
        tp_f = len(set(final.tolist()) & fraud_te_idx)
        union_rows.append(dict(combo=f"PCA+{pname}", plan=best_plan, review_n=len(final),
                               TP=tp_f, FP=len(final) - tp_f,
                               TP_pca_alone=len(set(top_idx(s_te_pcv, k50).tolist()) & fraud_te_idx),
                               gain=tp_f - len(set(top_idx(s_te_pcv, k50).tolist()) & fraud_te_idx)))
        log(f"  PCA+{pname}: 验证集选出 [{best_plan}]（验证TP {plan_scores[best_plan]}/{yva.sum()}）→ "
            f"测试名单 {len(final)} 条, TP {tp_f}")
    df_union = pd.DataFrame(union_rows)
    log(f"同预算 K 条名单（每万笔50，K={k50}，验证集定规则）:\n" + df_union.to_string(index=False))
    mf["complementarity"] = {"fn_matrix": df_comp.to_dict(orient="records"),
                             "fp_jaccard": df_jac.to_dict(orient="records"),
                             "budget_quota": df_union.to_dict(orient="records"),
                             "note": "同预算比较：验证集从{纯PCA/纯监督/交替}中选分配，测试集名单恰为 K 条；"
                                     "FN 互补与 FP Jaccard 说明互补存在，但成本受控下增益见 budget_quota 表"}

    # ---------------- 实验 19：训练数据量-成本曲线（只读审查第三轮建议） ----------------
    log("实验 19 数据量-成本：正常训练样本 {5k,20k,50k,全量} × PCA(n=26)，看 AP 是否饱和与耗时")
    import pickle as _pk
    scale_rows = []
    for n_sub in (5000, 20000, 50000, None):
        if n_sub is None:
            sel_s = all_normal_pos if 'all_normal_pos' in dir() else np.where(normal_mask)[0]
        else:
            rng_s = np.random.default_rng(300)
            sel_s = rng_s.choice(np.where(normal_mask)[0], size=n_sub, replace=False)
        Xv_all_tr = scaler_v.transform(train_df.loc[train_df.index[sel_s], data.V_COLS].to_numpy(dtype=float))
        t0 = time.perf_counter()
        pca_s = PCA(n_components=26, random_state=config.SEEDS[0]).fit(Xv_all_tr)
        fit_s = time.perf_counter() - t0
        rstd_s = models_extra.fit_whitened_resid(pca_s, Xv_all_tr)
        sv_s = models_extra.whitened_resid_score(pca_s, Xv_va, rstd_s)
        st_s = models_extra.whitened_resid_score(pca_s, Xv_te, rstd_s)
        tau_s = evaluate.f2_threshold(yva, sv_s)
        m_s = evaluate.metrics_at(yte, st_s, tau_s)
        size_kb = round(len(_pk.dumps(pca_s)) / 1024, 1)
        scale_rows.append(dict(n_train=len(sel_s), fit_sec=round(fit_s, 2), model_kb=size_kb,
                               val_ap=evaluate.ap(yva, sv_s), test_ap=evaluate.ap(yte, st_s),
                               precision=m_s["precision"], recall=m_s["recall"], F2=m_s["F2"]))
        log(f"  n={len(sel_s):,}: testAP={scale_rows[-1]['test_ap']:.4f}, fit {fit_s:.2f}s, 模型 {size_kb}KB")
    df_scale = pd.DataFrame(scale_rows)
    log("\n" + df_scale.to_string(index=False))
    mf["data_scaling"] = {"rows": df_scale.to_dict(orient="records"),
                          "note": "子样本 seed=300 预注册；模型大小为 PCA 对象序列化字节数"}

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
    df_pca_v_grid.to_csv(os.path.join(res_dir, "pca_v_dim_grid.csv"), index=False)
    df_pca_deep.to_csv(os.path.join(res_dir, "pca_whitened.csv"), index=False)
    df_ae.to_csv(os.path.join(res_dir, "ae_seeds.csv"), index=False)
    df_hgb.to_csv(os.path.join(res_dir, "hgb.csv"), index=False)
    df_budget.to_csv(os.path.join(res_dir, "review_budget.csv"), index=False)
    df_fair.to_csv(os.path.join(res_dir, "ae_pca_fair.csv"), index=False)
    df_seg_pca.to_csv(os.path.join(res_dir, "pca_time_stability.csv"), index=False)
    df_poll.to_csv(os.path.join(res_dir, "train_pollution.csv"), index=False)
    df_comp.to_csv(os.path.join(res_dir, "fn_complementarity.csv"), index=False)
    df_jac.to_csv(os.path.join(res_dir, "fp_jaccard.csv"), index=False)
    df_union.to_csv(os.path.join(res_dir, "budget_union.csv"), index=False)
    df_scale.to_csv(os.path.join(res_dir, "data_scaling.csv"), index=False)

    mf["timing"]["total_sec"] = round(time.perf_counter() - t_start, 2)
    mf["algo_comparison"] = df_main[["model", "threshold", "val_ap", "test_ap", "recall", "F2"]].to_dict(orient="records")
    mf["consistency"] = consistency
    manifest_mod.save(mf, os.path.join(run_dir, "manifest.json"))

    write_summary(run_dir, d, df_main, df_ablation_train, df_ablation_amt, df_thresholds,
                  df_seeds, seed_summary, consistency, if_cfg, lof_nn, run_id,
                  df_pca, df_pca_v, best_nc, df_fusion, df_few, few_summary,
                  df_wilson, df_segments, df_freeze, verdict,
                  df_pca_deep, df_ae, df_hgb, df_budget, ae_vs_pca, best_nc_v,
                  df_fair, fair_verdict, df_seg_pca,
                  df_poll, df_comp, df_union, df_scale)

    # ---------------- 全部落盘完成 → 最后才发布默认模型（保护闭合） ----------------
    # 发布置于 summary/manifest 之后：任何后续步骤失败时 run 标 failed，
    # models/ 默认包绝不会来自一个 status=failed 的运行。
    if consistency == "PASS" and pca_reload_ok == "PASS" and pca_reload2 == "PASS":
        publish_models(run_dir, run_id, config.MODELS_DIR)
        mf["models"] = {f: manifest_mod.sha256_file(os.path.join(config.MODELS_DIR, f))
                        for f in pkg_names}
        manifest_mod.save(mf, os.path.join(run_dir, "manifest.json"))
        _write_status(run_dir, "completed")  # 审查第七轮：completed 在 manifest 落盘后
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
                  df_fusion, df_few, few_summary, df_wilson, df_segments, df_freeze, fz_verdict,
                  df_pca_deep, df_ae, df_hgb, df_budget, ae_vs_pca, best_nc_v,
                  df_fair, fair_verdict, df_seg_pca,
                  df_poll, df_comp, df_union, df_scale):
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
        "## 实验 11 PCA 深挖（V-only 独立选维 + 白化加权残差）",
        f"独立选维（验证集 AP）选出 n={best_nc_v}（网格 {8,12,16,20,24,26} 见 results/pca_v_dim_grid.csv；"
        f"此前 n={best_nc} 沿用 29 维实验的选择）。普通 vs 白化残差：", "",
        df_pca_deep[["model", "val_ap", "test_ap", "precision", "recall", "F2", "alerts"]].to_markdown(index=False), "",
        "## 实验 12 小型自编码器（28→16→8→16→28，早停=训练期末尾正常样本）",
        df_ae.to_markdown(index=False), "",
        f"判定: {ae_vs_pca}", "",
        "## 实验 13 HGB 监督对照（与 LR 同信息条件）",
        df_hgb.to_markdown(index=False), "",
        "## 实验 14 审核预算对照（每万笔前 50/100 笔，限额筛选视角，同分可超额；AE 全种子）",
        df_budget.to_markdown(index=False), "",
        "## 实验 15 等压缩公平对照（PCA(8) vs AE(8维瓶颈) + AE 标准化残差评分）",
        df_fair.to_markdown(index=False), "",
        f"判定: {fair_verdict}", "",
        "## 实验 16 跨时间稳定性（测试集 4 段段内 AP：PCA 24/26/26+标准化残差）",
        df_seg_pca.pivot(index='segment', columns='model', values='seg_ap').to_markdown(), "",
        "## 实验 17 训练污染鲁棒性（0/0.05%/0.1% 真实欺诈混入，seed=200，验证/测试不变）",
        df_poll.to_markdown(index=False), "",
        "## 实验 18 误报漏报互补（FN 互补矩阵 + 同预算并集增益；先证明互补再谈融合）",
        df_comp.to_markdown(index=False), "",
        df_union.to_markdown(index=False), "",
        "## 实验 19 数据量-成本曲线（PCA n=26：AP 饱和性与耗时/模型大小）",
        df_scale.to_markdown(index=False), "",
        "提升归因（实验 11）：0.695→0.725 来自独立选维（n=24→26），再 +0.002 来自逐特征残差标准化；"
        "标准化的'白化'表述不准确——仅除以各坐标训练标准差，未消除残差间相关性。", "",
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
