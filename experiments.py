# -*- coding: utf-8 -*-
"""实验主入口（experiments.py）：编排全部实验、组装 manifest、发布模型包。

流程顺序与发布约束：
  建唯一 run 目录(status=running) → 数据/特征 → 验证集选型 → 实验 1..19
  → 一致性校验 → 图表/CSV/summary/manifest 全部落盘 → 最后才发布默认模型
  → manifest 补写模型哈希 → status=completed。
发布或 manifest 写入失败时按整组回滚（见 run_lifecycle），models/ 不会停留在
半新半旧状态；status=failed 的 run 不会成为默认模型来源。

环境变量 SKIP_PUBLISH=1：完整执行实验与落盘但不切换默认模型（等价性验证用）。

运行：python experiments.py
"""

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
import data
import evaluate
import features
import manifest as manifest_mod
import predict
import train
from experiment_baselines import (exp_ablations, exp_algorithm_comparison,
                                  exp_pca_baselines, exp_pca_deep,
                                  exp_seed_stability, exp_threshold_analysis)
from experiment_comparisons import (exp_budget_quota, exp_few_label, exp_frozen_fusion,
                                    exp_fusion, exp_hgb, exp_review_budget,
                                    frozen_percentile)
from experiment_reports import (RunOutputs, make_figures, save_results, write_summary)
from experiment_robustness import (exp_ae, exp_ae_fair, exp_complementarity,
                                   exp_data_scaling, exp_eval_protocol, exp_pollution,
                                   exp_time_stability)
from run_lifecycle import (_write_status, log, mark_failed, publish_models,
                           rollback_publish, stage_models_dir)

import models_extra  # noqa: F401  （实验 10/12/17 等依赖）

_CURRENT_RUN_DIR = None


@dataclass
class BaselineContext:
    """各实验共享的只读上下文：数据划分、特征矩阵、锁定配置与目录。"""
    run_id: str
    run_dir: str
    res_dir: str
    fig_dir: str
    stage: str
    dataset: dict
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    ytr: np.ndarray
    yva: np.ndarray
    yte: np.ndarray
    normal_mask: np.ndarray
    Xtr: np.ndarray
    scaler: object
    Xn: np.ndarray
    Xn_ref: np.ndarray
    Xva: np.ndarray
    Xte: np.ndarray
    if_cfg: tuple
    lof_nn: int
    ref_idx: np.ndarray
    v_only: dict = field(default_factory=dict)   # 由 exp_pca_baselines 填充


def main():
    """入口：失败时标记 status=failed（保留证据）后重抛；成功路径在 manifest 后置 completed。"""
    global _CURRENT_RUN_DIR
    try:
        _run()
    except Exception as exc:
        if _CURRENT_RUN_DIR:
            mark_failed(_CURRENT_RUN_DIR, exc)
        raise


def _run():
    global _CURRENT_RUN_DIR
    t_start = time.perf_counter()
    for dir_ in (config.MODELS_DIR, config.RUNS_DIR):
        os.makedirs(dir_, exist_ok=True)
    log(f"硬件与环境: {config.HARDWARE_NOTE}")

    # ---------------- 唯一 run 目录（不覆盖历史结果） ----------------
    run_id = manifest_mod.new_run_id()
    run_dir = os.path.join(config.RUNS_DIR, run_id)
    res_dir, fig_dir = os.path.join(run_dir, "results"), os.path.join(run_dir, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    stage = stage_models_dir(run_dir)   # status=running；模型包先入 run 目录
    _CURRENT_RUN_DIR = run_dir
    log(f"run_id: {run_id} → {run_dir}（status=running）")

    # ---------------- 数据与特征 ----------------
    t0 = time.perf_counter()
    dataset = data.load_and_prepare(config.DATA_PATH, log=log)
    t_data = time.perf_counter() - t0
    train_df, val_df, test_df = (dataset["splits"][k] for k in ("train", "val", "test"))
    ytr, yva, yte = (p["Class"].to_numpy() for p in (train_df, val_df, test_df))
    normal_mask = ytr == 0
    log(f"训练正常样本 {normal_mask.sum()} 条（仅此类参与主实验 IF/LOF 拟合）")
    Xtr, scaler = features.make_training_matrix(train_df, normal_mask, log_amount=True)
    Xn, Xva, Xte = Xtr[normal_mask], features.transform(val_df, scaler, True), \
        features.transform(test_df, scaler, True)

    # ---------------- 验证集选型（锁定配置） ----------------
    t0 = time.perf_counter()
    log("IF 配置选择（验证集 AP）")
    if_cfg, _ = train.select_if_config(Xn, Xva, yva, config.SEEDS[0], log=log)
    ref_idx = train.subsample_normal_indices(ytr, config.LOF_REF_SIZE, config.SEEDS[0])
    Xn_ref = Xtr[ref_idx]
    log(f"参考子样本: 训练正常样本中固定抽取 {len(ref_idx)} 条（seed={config.SEEDS[0]}，索引随模型包保存）")
    lof_nn, _ = train.select_lof_neighbors(Xn_ref, Xva, yva, log=log)
    t_select = time.perf_counter() - t0

    # ---------------- manifest（骨架，随实验逐步补充） ----------------
    run_manifest = manifest_mod.generate(config.DATA_PATH, splits_report=dataset["report"],
                                          if_cfg=if_cfg, lof_nn=lof_nn, seeds=config.SEEDS)
    run_manifest["run_id"] = run_id
    run_manifest["run_dir"] = run_dir
    run_manifest["timing"] = {"data_load_sec": round(t_data, 2),
                              "config_select_sec": round(t_select, 2)}
    manifest_mod.save(run_manifest, os.path.join(run_dir, "manifest.json"))

    ctx = BaselineContext(run_id=run_id, run_dir=run_dir, res_dir=res_dir, fig_dir=fig_dir,
                          stage=stage, dataset=dataset, train_df=train_df, val_df=val_df,
                          test_df=test_df, ytr=ytr, yva=yva, yte=yte, normal_mask=normal_mask,
                          Xtr=Xtr, scaler=scaler, Xn=Xn, Xn_ref=Xn_ref, Xva=Xva, Xte=Xte,
                          if_cfg=if_cfg, lof_nn=lof_nn, ref_idx=ref_idx)

    # ---------------- 实验 1：算法比较 + 基础模型包 ----------------
    log("实验 1 算法比较")
    algo = exp_algorithm_comparison(ctx, log=log)
    run_manifest["thresholds"] = dict(algo.thresholds)

    # ---------------- 实验 2/3：消融 ----------------
    df_ablation_train, df_ablation_amt = exp_ablations(ctx, algo.df_main, log=log)

    # ---------------- 实验 4/5：阈值与随机性 ----------------
    sv_if, st_if = algo.scores["IF-full"]
    df_thresholds, rate_rows = exp_threshold_analysis(
        yva, yte, sv_if, st_if, algo.thresholds["IF-full"], log=log)
    df_seeds, seed_summary = exp_seed_stability(ctx, log=log)

    # ---------------- 实验 6/6b：PCA 基线与特征消融 ----------------
    log("实验 6 PCA 基线：重构误差异常评分，n_components ∈ {8,16,24}，验证集 AP 选型")
    baselines = exp_pca_baselines(ctx, log=log)
    ctx.v_only = baselines.v_only
    run_manifest["pca"] = {"grid": baselines.df_pca.to_dict(orient="records"),
                           "feature_ablation": baselines.df_pca_v.to_dict(orient="records"),
                           "selected_n_components": baselines.best_nc,
                           "reload_consistency": baselines.reload_consistency}
    run_manifest["thresholds"]["PCA(V-only)"] = baselines.v_only["tau"]

    # ---------------- 实验 7：分数融合 ----------------
    log("实验 7 分数融合：rank 归一化等权平均（各组件分数在验证/测试集内各自归一化）")
    comp_us = {"IF-full": algo.scores["IF-full"], "LOF-20k": algo.scores["LOF-20k"],
               f"PCA(n={baselines.best_nc},仅V)": (baselines.v_only["sv"], baselines.v_only["st"])}
    df_fusion = exp_fusion(comp_us, algo.scores["LR"], yva, yte, baselines.best_nc, log=log)
    run_manifest["fusion"] = {"rows": df_fusion.to_dict(orient="records"),
                              "note": "rank 归一化等权平均；±LR 版本含监督信号，信息条件不同，"
                                      "不与无监督组混同比较"}

    # ---------------- 实验 8：少标签 ----------------
    log("实验 8 少标签：LR 仅用 k∈{10,50} 个训练欺诈标签（正常样本全量），5 次预注册抽样")
    df_few, few_summary = exp_few_label(Xtr, ytr, normal_mask, Xva, yva, Xte, yte, log=log)
    run_manifest["few_label"] = {"rows": df_few.to_dict(orient="records"),
                                 "summary": few_summary.to_dict(orient="records"),
                                 "note": "预注册种子 1000..1004，不挑选效果好的一次；"
                                         "对照为全标签 LR（342 个欺诈）"}

    # ---------------- 实验 9：评估协议增强 ----------------
    log("实验 9 评估协议增强：主表 Wilson 区间 + 分时间段稳定性 + 误报漏报案例")
    t_te = test_df["Time"].to_numpy(dtype=float)
    segs = evaluate.time_segments(t_te, n_segments=4)
    df_wilson, df_segments, df_cases = exp_eval_protocol(
        algo.df_main, baselines.df_pca_v.iloc[1], baselines.v_only["st"],
        baselines.v_only["tau"], algo.scores["LR"][1], algo.thresholds["LR"],
        yte, test_df, t_te, segs, log=log)
    df_cases.to_csv(os.path.join(res_dir, "error_cases.csv"), index=False)
    run_manifest["eval_protocol"] = {
        "wilson": df_wilson.to_dict(orient="records"),
        "wilson_note": "计数离散提示区间，忽略时间相关；测试集欺诈 74 条，一条≈1.35pp",
        "segments": df_segments.to_dict(orient="records")}

    # ---------------- 实验 10：冻结校准融合 ----------------
    log("实验 10 冻结校准融合：训练期校准集建立分位映射（逐笔独立），验证集选权重")
    calib_idx = train.subsample_normal_indices(ytr, 10_000, 100)
    Xc = Xtr[calib_idx]
    calib_scores = {"IF-full": train.anomaly_score(algo.if_model, Xc),
                    "LOF-20k": train.anomaly_score(algo.lof_model, Xc)}
    Xc_v = baselines.v_only["scaler_v"].transform(
        train_df.loc[train_df.index[calib_idx], data.V_COLS].to_numpy(dtype=float))
    pca_24 = baselines.v_only["model"]
    calib_scores["PCA(n=24,仅V)"] = np.linalg.norm(
        Xc_v - pca_24.inverse_transform(pca_24.transform(Xc_v)), axis=1)
    df_freeze, fz_verdict = exp_frozen_fusion(calib_scores, comp_us, yva, yte,
                                              baselines.v_only["row"], log=log)
    run_manifest["frozen_fusion"] = {
        "rows": df_freeze.to_dict(orient="records"), "verdict": fz_verdict,
        "calib_note": "校准集=训练正常样本 10k（seed=100 预注册）；IF-full 见过校准样本，"
                      "其分位映射偏保守（如实记录）"}

    # ---------------- 实验 11：PCA 深挖 + 最优包重存 ----------------
    log("实验 11a V-only 独立选维：n_components ∈ {8,12,16,20,24,26}")
    deep = exp_pca_deep(ctx, baselines.v_only, log=log)
    run_manifest["pca_deep"] = {"v_only_grid": deep.df_grid.to_dict(orient="records"),
                                "selected_n_v": deep.best_nc_v,
                                "whitened": deep.df_deep.to_dict(orient="records")}
    run_manifest["pca"]["reload_consistency_final"] = deep.reload_consistency
    run_manifest["thresholds"]["PCA(V-only)"] = deep.package_tau

    # ---------------- 实验 12：小型 AE ----------------
    log("实验 12 小型 AE：28→16→8→16→28，仅正常样本，早停集=训练期时间末尾 10% 正常样本")
    ae = exp_ae(train_df, baselines.v_only["Xv_n"], baselines.v_only["Xv_va"],
                baselines.v_only["Xv_te"], yva, yte, normal_mask,
                deep.plain["row"]["test_ap"], log=log)
    run_manifest["ae"] = {"rows": ae.df.to_dict(orient="records"), "verdict": ae.verdict,
                          "note": "早停集=训练期时间末尾 10% 正常样本（非验证集）；噪声 σ=0.1 仅去噪版"}

    # ---------------- 实验 13：HGB ----------------
    log("实验 13 HGB 监督对照：完整训练集+标签，预注册网格 {(300,0.1),(400,0.05)} 验证集选型")
    df_hgb, sv_hgb, st_hgb, tau_hgb = exp_hgb(Xtr, ytr, Xva, yva, Xte, yte, log=log)
    run_manifest["hgb"] = {"rows": df_hgb.to_dict(orient="records"),
                           "note": "与 LR 相同训练标签与评估方式；非异常检测，属监督参照"}

    # ---------------- 实验 14：审核预算 ----------------
    log("实验 14 审核预算对照：限额筛选视角（每万笔前 50/100 笔，同分可超额；AE 报全部种子）")
    budget_models = {"PCA-V(n=26)": deep.plain["st"],
                     "PCA-V标准化残差(n=26)": deep.whitened["st"],
                     "HGB(监督)": st_hgb, "LR(监督参照)": algo.scores["LR"][1],
                     "LOF-20k": algo.scores["LOF-20k"][1]}
    for ae_name, ae_seed, _, s_te_ae_x, _ in ae.all_aes:
        budget_models[f"AE({ae_name},seed{ae_seed})"] = s_te_ae_x
    df_budget = exp_review_budget(budget_models, yte, log=log)
    run_manifest["review_budget"] = {"rows": df_budget.to_dict(orient="records"),
                                     "note": "限额筛选视角：固定审核量比较召回，与验证集 F2 阈值"
                                             "口径分开陈述；AE 报全部种子"}

    # ---------------- 实验 15：等压缩公平对照 ----------------
    log("实验 15 等压缩公平对照：PCA(8维) vs AE(8维瓶颈，同训练拟合样本)，另测 AE 标准化残差评分")
    pca8_row = next(r for r, *_ in deep.plain["grid"] if int(r["config"].split("=")[1]) == 8)
    Xv_ae_fit = baselines.v_only["Xv_n"][ae.fit_rows]
    df_fair, fair_verdict = exp_ae_fair(ae.all_aes, Xv_ae_fit, baselines.v_only["Xv_va"],
                                        baselines.v_only["Xv_te"], yva, yte, pca8_row,
                                        deep.whitened["row"]["test_ap"], log=log)
    run_manifest["ae_fair"] = {"rows": df_fair.to_dict(orient="records"), "verdict": fair_verdict}

    # ---------------- 实验 16：跨时间稳定性 ----------------
    log("实验 16 跨时间稳定性：测试集 4 段上比较 PCA(24)/PCA(26)/PCA(26+标准化残差) 的段内 AP")
    df_seg_pca = exp_time_stability(segs, t_te, yte,
                                    {"PCA(n=24)": baselines.v_only["st"],
                                     "PCA(n=26)": deep.plain["st"],
                                     "PCA(n=26,标准化残差)": deep.whitened["st"]}, log=log)
    run_manifest["pca_time_stability"] = {
        "rows": df_seg_pca.to_dict(orient="records"),
        "note": "各段欺诈数不同（见 n_fraud 列），段间 AP 波动含抽样差异"}

    # ---------------- 实验 17：训练污染鲁棒性 ----------------
    log("实验 17 训练污染鲁棒性：正常训练集混入 0 / 0.05% / 0.1% 真实欺诈（预注册 seed=200）")
    ae_base_row = next(r for r in ae.df.to_dict(orient="records")
                       if r["model"] == "普通AE" and r["seed"] == 42)
    pollution_results = exp_pollution(ctx, ae, ae_base_row, ae.fit_rows, ae.early_stop_rows,
                                      log=log)
    run_manifest["pollution"] = {
        "rows": pollution_results.to_dict(orient="records"),
        "note": "污染样本从训练期真实欺诈抽取（seed=200），验证/测试集不变；比较口径为相同混入"
                "数量；PCA/IF 拟合集=全量正常+污染（与主实验基线同口径），AE 按其时间末尾预留协议；"
                "PCA-R=迭代修剪(3轮×2%)应急缓解：污染场景从崩塌恢复至 ~0.65，但干净场景有损"
                "（0.728→0.646，正常长尾被剪）——不设为默认，仅污染已知时使用"}

    # ---------------- 实验 18：误报漏报互补 ----------------
    log("实验 18 误报漏报互补：FN 互补矩阵 + FP Jaccard + 相同审核量并集增益（每万笔前 50）")
    preds = {"PCA(n=26)": deep.plain["st"] >= deep.plain["tau"],
             "PCA标准化": deep.whitened["st"] >= deep.whitened["tau"],
             "HGB": st_hgb >= tau_hgb,
             "LR": algo.scores["LR"][1] >= algo.thresholds["LR"],
             "LOF": algo.scores["LOF-20k"][1] >= algo.thresholds["LOF-20k"]}
    df_comp, df_jac = exp_complementarity(preds, yte, log=log)
    df_union = exp_budget_quota((deep.plain["sv"], deep.plain["st"]),
                                {"HGB": (sv_hgb, st_hgb),
                                 "LR": (algo.scores["LR"][0], algo.scores["LR"][1])},
                                yva, yte, log=log)
    run_manifest["complementarity"] = {
        "fn_matrix": df_comp.to_dict(orient="records"),
        "fp_jaccard": df_jac.to_dict(orient="records"),
        "budget_quota": df_union.to_dict(orient="records"),
        "note": "同预算比较：验证集从{纯PCA/纯监督/交替}中选分配，测试集名单恰为 K 条"}

    # ---------------- 实验 19：数据量-成本 ----------------
    log("实验 19 数据量-成本：正常训练样本 {5k,20k,50k,全量} × PCA(n=26)")
    df_scale = exp_data_scaling(ctx, log=log)
    run_manifest["data_scaling"] = {"rows": df_scale.to_dict(orient="records"),
                                    "note": "子样本 seed=300 预注册；模型大小为 PCA 对象序列化字节数"}

    # ---------------- 一致性校验：逐条 vs 批量 ----------------
    pkg = predict.load_model(os.path.join(stage, "if_full_seed42.joblib"))
    sample = test_df.sample(200, random_state=0)
    batch_scores = predict.score_dataframe(sample, pkg)["anomaly_score"].to_numpy()
    single_scores = np.array([predict.score_single(r, pkg)["anomaly_score"]
                              for _, r in sample.iterrows()])
    max_diff = float(np.max(np.abs(batch_scores - single_scores)))
    consistency = "PASS" if max_diff == 0.0 else f"FAIL (max_diff={max_diff})"
    log(f"逐条与批量评分一致性: {consistency}")

    # ---------------- 图表与落盘 ----------------
    make_figures(fig_dir, yte, st_if, algo.scores["LOF-20k"][1], algo.scores["LR"][1],
                 algo.thresholds["IF-full"], df_thresholds)
    outputs = RunOutputs(
        df_main=algo.df_main, df_ablation_train=df_ablation_train,
        df_ablation_amt=df_ablation_amt, df_thresholds=df_thresholds, df_seeds=df_seeds,
        df_pca=baselines.df_pca, df_pca_v=baselines.df_pca_v, df_pca_v_grid=deep.df_grid,
        df_fusion=df_fusion, df_few=df_few, df_wilson=df_wilson, df_segments=df_segments,
        df_freeze=df_freeze, df_pca_deep=deep.df_deep, df_ae=ae.df, df_hgb=df_hgb,
        df_budget=df_budget, df_fair=df_fair, df_seg_pca=df_seg_pca,
        pollution_results=pollution_results, df_comp=df_comp, df_jac=df_jac,
        df_union=df_union, df_scale=df_scale)
    save_results(res_dir, outputs, rate_rows, few_summary)

    run_manifest["timing"]["total_sec"] = round(time.perf_counter() - t_start, 2)
    run_manifest["algo_comparison"] = algo.df_main[
        ["model", "threshold", "val_ap", "test_ap", "recall", "F2"]].to_dict(orient="records")
    run_manifest["consistency"] = consistency
    manifest_mod.save(run_manifest, os.path.join(run_dir, "manifest.json"))
    write_summary(run_dir, dataset, run_id, outputs, seed_summary, consistency,
                  if_cfg, lof_nn, baselines.best_nc, deep.best_nc_v, few_summary,
                  fz_verdict, ae.verdict, fair_verdict)

    # ---------------- 全部落盘完成 → 发布（可被 SKIP_PUBLISH 跳过） ----------------
    if not (consistency == "PASS" and baselines.reload_consistency == "PASS"
            and deep.reload_consistency == "PASS"):
        raise RuntimeError(f"一致性检查未通过（逐条vs批量={consistency}；"
                           f"PCA重载={baselines.reload_consistency}/{deep.reload_consistency}），"
                           "默认模型保持未切换")
    if os.environ.get("SKIP_PUBLISH") == "1":
        log("SKIP_PUBLISH=1：实验与落盘完成，不切换默认模型（status 保持 running）")
        return
    pkg_names = ("if_full_seed42.joblib", "lof_20k_seed42.joblib", "lr_seed42.joblib",
                 "pca_v_seed42.joblib")
    try:
        published = publish_models(run_dir, run_id, config.MODELS_DIR)
        run_manifest["models"] = {f: manifest_mod.sha256_file(os.path.join(config.MODELS_DIR, f))
                                  for f in published}
        manifest_mod.save(run_manifest, os.path.join(run_dir, "manifest.json"))
    except Exception:
        # 发布成功但后续 manifest 写入失败：从归档回滚发布前整组，
        # 避免出现"默认模型来自 status=failed 运行"的状态
        rollback_publish(run_dir, run_id, config.MODELS_DIR, pkg_names)
        raise
    try:
        _write_status(run_dir, "completed")   # completed 只在发布与 manifest 全部落盘后
    except Exception:
        # completed 写入失败：回滚发布，避免"模型已切换但 run 标记失败"的不一致
        rollback_publish(run_dir, run_id, config.MODELS_DIR, pkg_names)
        raise
    log("全部结果、图表、manifest、summary 与默认模型发布均完成（status=completed）")


if __name__ == "__main__":
    main()
