# -*- coding: utf-8 -*-
"""污染鲁棒性扩展实验入口（E1/E3/E5）：python experiment_contamination_ext.py

输出目录：outputs/contamination_ext/<时间戳>/
  e1_contamination_sweep.csv        逐种子结果
  e1_contamination_sweep_summary.csv 论文表用（均值/SD/最小/最大）
  e3_trim_sensitivity.csv
  e5_budget_under_contamination.csv
  manifest.json                     数据/代码哈希、参数、种子

与主实验流程（experiments.py）相互独立：这里只做论文 4.9 节的补充实验，
不发布模型、不写 run 目录，失败不动主实验产物。
"""
import hashlib
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn

import config
import data
import experiment_contamination as ec
import features

OUT_ROOT = os.path.join(config.OUTPUTS_DIR, "contamination_ext")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(log=print):
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)
    log(f"扩展实验输出: {out_dir}")

    dataset = data.load_and_prepare(config.DATA_PATH, log=log)
    train_df, val_df, test_df = (dataset["splits"][k] for k in ("train", "val", "test"))
    ytr, yva, yte = (p["Class"].to_numpy() for p in (train_df, val_df, test_df))
    normal_mask = ytr == 0
    Xtr, scaler = features.make_training_matrix(train_df, normal_mask, log_amount=True)
    # 仅 V 特征契约（与实验 17 / PCA-R 一致）：缩放器只在训练正常样本的 V 特征上拟合
    Xv_all = train_df[features.V_COLS].to_numpy(dtype=float)
    scaler_v = features.fit_scaler(Xv_all[normal_mask])
    Xtr_v = scaler_v.transform(Xv_all)
    Xva_v = scaler_v.transform(val_df[features.V_COLS].to_numpy(dtype=float))
    Xte_v = scaler_v.transform(test_df[features.V_COLS].to_numpy(dtype=float))
    ctx = type("Ctx", (), dict(ytr=ytr, yva=yva, yte=yte, normal_mask=normal_mask, Xtr=Xtr_v))()

    log("E1 污染率扫描（种子 200/201/202）")
    df_sweep = ec.exp_contamination_sweep(ctx, Xva_v, Xte_v, log=log)
    df_sweep.to_csv(os.path.join(out_dir, "e1_contamination_sweep.csv"), index=False)
    summary = ec.summarize_sweep(df_sweep)
    summary.to_csv(os.path.join(out_dir, "e1_contamination_sweep_summary.csv"), index=False)
    log("\n" + summary.to_string(index=False))

    log("\nE3 修剪比例敏感性（种子 200）")
    df_trim = ec.exp_trim_sensitivity(ctx, Xva_v, Xte_v, log=log)
    df_trim.to_csv(os.path.join(out_dir, "e3_trim_sensitivity.csv"), index=False)

    log("\nE5 污染 × 审核预算（种子 200）")
    df_budget = ec.exp_budget_under_contamination(ctx, Xva_v, Xte_v, log=log)
    df_budget.to_csv(os.path.join(out_dir, "e5_budget_under_contamination.csv"), index=False)

    record = dict(run_id=run_id, created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                  data_path=config.DATA_PATH, data_sha256=sha256(config.DATA_PATH),
                  source_sha256={name: sha256(os.path.join(config.BASE_DIR, name))
                                 for name in ("experiment_contamination.py", "models_extra.py", "data.py", "features.py")},
                  python_version=platform.python_version(), sklearn_version=sklearn.__version__,
                  sweep_levels=list(ec.SWEEP_LEVELS), sweep_seeds=list(ec.SWEEP_SEEDS),
                  trim_levels=list(ec.TRIM_LEVELS), budgets=list(ec.BUDGETS),
                  n_components=26, robust_rounds=3,
                  note="与实验 17 同口径：污染样本来自训练期真实欺诈；验证/测试集不含污染；"
                       "PCA/PCA-R 拟合集=全量训练正常+污染；阈值由验证集 F2 选定")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    log(f"\n完成：{out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
