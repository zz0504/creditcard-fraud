# -*- coding: utf-8 -*-
"""跨数据集零迁移检查：把本项目模型直接用于另一个来源的交易数据，观察是否失效。

数据：第三方公开数据集的 0.1% 抽样（6,379 笔，10 笔欺诈），来自
juniorcl/transaction-fraud-detection 仓库 data/raw/fraud_0.1origbase.csv
（Bank Account Fraud 系数据的样本）；存放于 datasets/external/，SHA-256 见下文常量。

这是**适用范围检查**，不是效果评价：两张表来自不同机构、不同特征体系
（名称/金额/余额 vs V1–V28 匿名主成分），本项目模型不应被期待在上面有效。
脚本只负责把"失效"与"特征体系不兼容"的区别跑成可复现的数字，不进实验流程。

用法：PYTHONPATH=. .venv/bin/python tools/check_external_transfer.py
"""
import numpy as np
import pandas as pd

import config
import evaluate
import predict

DATA_PATH = "datasets/external/fraud_0.1origbase.csv"
DATA_SHA256 = "cffe894e4f326700f2144cb01137de4ae87072c2ed89faa41f604334679d7126"


def build_proxy_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """把业务字段映射到模型契约接受的 V1–V28 + Amount 位置（仅用于零迁移检查）。

    映射刻意保守：余额类字段放到 V1–V4，其余 V 列填常数 1.0，Amount 用原金额。
    这样模型看到的是"完全陌生的特征分布"，检查的正是特征语义不匹配的后果，
    而不是通过调参硬凑一个好看的数字。
    """
    raw = raw.dropna().reset_index(drop=True)
    frame = pd.DataFrame(1.0, index=raw.index, columns=[f"V{i}" for i in range(1, 29)])
    frame["V1"] = np.log1p(raw["oldbalanceOrg"])
    frame["V2"] = np.log1p(raw["newbalanceOrig"])
    frame["V3"] = np.log1p(raw["oldbalanceDest"])
    frame["V4"] = np.log1p(raw["newbalanceDest"])
    frame, amount = frame, raw["amount"].clip(lower=0)
    out = frame.copy()
    out["Amount"] = amount
    out["Class"] = raw["isFraud"].astype(int)
    return out


def main():
    raw = pd.read_csv(DATA_PATH)
    frame = build_proxy_frame(raw)
    y = frame["Class"].to_numpy()
    print(f"外部样本 {len(frame):,} 笔，欺诈 {int(y.sum())} 笔（{y.mean()*100:.3f}%），SHA-256 {DATA_SHA256[:16]}…")
    for name in ("pca_v_seed42", "if_full_seed42", "lof_20k_seed42", "lr_seed42"):
        pkg = predict.load_model(f"{config.MODELS_DIR}/{name}.joblib")
        score = predict.score_dataframe(frame, pkg)["anomaly_score"].to_numpy()
        ok = 0 < y.sum() < len(y)
        print(f"  {name:18s} AP={evaluate.ap(y, score) if ok else float('nan'):.4f}  "
              f"告警={int((score >= pkg['threshold']).sum())}")


if __name__ == "__main__":
    main()
