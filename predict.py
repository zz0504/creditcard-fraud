# -*- coding: utf-8 -*-
"""推理（predict.py）：加载模型包，对批量/逐条交易评分并导出。

纪律：推理只调用 transform 与评分函数，不重新 fit 缩放器；
同一模型包下逐条与批量评分结果一致（experiments.py 中有校验）。
"""

import os

import numpy as np
import pandas as pd

import features
import train


def load_model(path: str) -> dict:
    return train.load_package(path)


def check_columns(df: pd.DataFrame) -> None:
    """输入须包含 29 个特征列；缺列明确报错（不静默删除）。"""
    missing = [c for c in features.FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入缺少特征列: {missing}")
    for c in features.FEATURE_COLS:
        converted = pd.to_numeric(df[c], errors="coerce")
        bad = df.index[np.isnan(converted) | ~np.isfinite(converted)].tolist()
        if bad:
            raise ValueError(f"特征列 {c} 第 {bad[:10]} 行存在非数值/非有限值")


def score_dataframe(df: pd.DataFrame, pkg: dict, threshold: float | None = None) -> pd.DataFrame:
    """批量评分：返回原行 + anomaly_score / is_suspicious / model_version。"""
    check_columns(df)
    X = features.transform(df, pkg["scaler"], pkg["log_amount"])
    if pkg["kind"] == "lr":
        scores = pkg["model"].predict_proba(X)[:, 1]
    else:
        scores = -pkg["model"].score_samples(X)
    tau = pkg["threshold"] if threshold is None else float(threshold)
    out = df.copy()
    out["anomaly_score"] = scores
    out["is_suspicious"] = scores >= tau
    out["threshold"] = tau
    out["model_version"] = f"{pkg['kind']}-{pkg['config']}-seed{pkg['seed']}"
    return out


def score_single(row: pd.Series | dict, pkg: dict) -> dict:
    """逐条评分（单笔检测）：与批量结果严格一致。"""
    df = pd.DataFrame([row])
    res = score_dataframe(df, pkg)
    return dict(anomaly_score=float(res["anomaly_score"].iloc[0]),
                is_suspicious=bool(res["is_suspicious"].iloc[0]),
                threshold=float(res["threshold"].iloc[0]),
                model_version=res["model_version"].iloc[0])


def export_csv(result_df: pd.DataFrame, path: str, row_id_col: str = "input_row") -> None:
    """导出：行号、分数、可疑标记、阈值与模型版本，保证可追溯。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    export = result_df.copy()
    if row_id_col not in export.columns:
        export.insert(0, row_id_col, range(len(export)))
    keep = [row_id_col, "anomaly_score", "is_suspicious", "threshold", "model_version"]
    export[keep + [c for c in ("Time", "Amount", "Class") if c in export.columns]].to_csv(path, index=False)
