# -*- coding: utf-8 -*-
"""推理（predict.py）：加载模型包，对批量/逐条交易评分并导出。

纪律：推理只调用 transform 与评分函数，不重新 fit 缩放器；
同一模型包下逐条与批量评分结果一致（experiments.py 中有校验）。

v1.1 修复（优化方案 §二.2 / §二.3 / §三.3）：
- check_columns 增加 Amount 非负、Class（存在时）0/1 校验；
- 新增 apply_threshold：对已评分结果原子更新 threshold 与 is_suspicious，
  界面调阈值、图表、导出与运行记录引用同一结果对象，不再重复评分。
"""

import os

import numpy as np
import pandas as pd

import features
import train


def load_model(path: str) -> dict:
    return train.load_package(path)


def check_columns(df: pd.DataFrame, feature_cols=None, require_class: bool = False) -> None:
    """输入须包含特征契约声明的列；缺列明确报错（不静默删除）。

    feature_cols 默认为 29 特征（V1–V28+Amount）；仅 V 特征的模型包传 28 列契约，
    此时 Amount 不再是必需列。同时校验：特征列为有限数值；Amount 在契约内时非负；
    Class 列存在时取值须为 0/1。require_class=True 时额外要求 Class 列必须存在。
    """
    if df is None or len(df) == 0:
        raise ValueError("输入为空表或零行")
    cols = list(features.FEATURE_COLS if feature_cols is None else feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"输入缺少特征列: {missing}")

    for c in cols:
        converted = pd.to_numeric(df[c], errors="coerce").astype(float)
        bad = df.index[converted.isna() | ~np.isfinite(converted)].tolist()
        if bad:
            raise ValueError(f"特征列 {c} 第 {bad[:10]} 行存在非数值/非有限值")

    if "Amount" in cols:
        amt = pd.to_numeric(df["Amount"], errors="coerce").astype(float)
        neg = df.index[amt < 0].tolist()
        if neg:
            raise ValueError(f"Amount 存在负值，行号 {neg[:10]}（真实交易金额不得为负）")

    if "Class" in df.columns:
        cls = pd.to_numeric(df["Class"], errors="coerce")
        bad_cls = df.index[~cls.isin([0, 1])].tolist()
        if bad_cls:
            raise ValueError(f"Class 列存在非 0/1 值，行号 {bad_cls[:10]}")
    elif require_class:
        raise ValueError("输入缺少 Class 列（require_class=True）")


def score_dataframe(df: pd.DataFrame, pkg: dict, threshold: float | None = None) -> pd.DataFrame:
    """批量评分：按模型包特征契约取列，返回 anomaly_score / is_suspicious / threshold / model_version。

    kind='pca_recon'：分数 = 缩放后特征的 L2 重构误差（与实验代码同式），逐笔独立、
    不依赖同批其他交易。
    """
    contract = list(pkg.get("feature_names") or features.FEATURE_COLS)
    check_columns(df, feature_cols=contract)
    X = features.transform_contract(df, pkg["scaler"], contract, pkg.get("log_amount", True))
    if pkg["kind"] == "pca_recon":
        m = pkg["model"]
        scores = np.linalg.norm(X - m.inverse_transform(m.transform(X)), axis=1)
    elif pkg["kind"] == "pca_whitened":
        import models_extra
        if "rstd" not in pkg:
            raise ValueError("白化 PCA 包缺少 rstd（各维残差标准差），无法评分")
        scores = models_extra.whitened_resid_score(pkg["model"], X, np.asarray(pkg["rstd"], dtype=float))
    elif pkg["kind"] == "lr":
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


def apply_threshold(result_df: pd.DataFrame, tau: float) -> pd.DataFrame:
    """对已评分结果原子应用新阈值：threshold 与 is_suspicious 一起更新并返回新对象。

    界面/导出/运行记录应引用同一返回对象，保证三者一致；不修改入参。
    """
    tau = float(tau)
    out = result_df.copy()
    out["threshold"] = tau
    out["is_suspicious"] = out["anomaly_score"].to_numpy() >= tau
    return out


def score_single(row: pd.Series | dict, pkg: dict) -> dict:
    """逐条评分（单笔检测）：与批量结果严格一致。"""
    df = pd.DataFrame([row])
    res = score_dataframe(df, pkg)
    return dict(anomaly_score=float(res["anomaly_score"].iloc[0]),
                is_suspicious=bool(res["is_suspicious"].iloc[0]),
                threshold=float(res["threshold"].iloc[0]),
                model_version=res["model_version"].iloc[0])


def explain_row(row: pd.Series | dict, pkg: dict, top_k: int = 3):
    """检测理由（仅 PCA 类模型包）：返回 top-k 标准化重构残差维度及数值。

    措辞约束：V1–V28 为匿名特征，解释只说"重构偏差大"，不得引申为业务原因；
    异常分数不解释为欺诈概率。
    """
    if pkg["kind"] not in ("pca_recon", "pca_whitened"):
        return None
    import models_extra
    df = pd.DataFrame([row])
    contract = list(pkg["feature_names"])
    check_columns(df, feature_cols=contract)
    X = features.transform_contract(df, pkg["scaler"], contract, pkg.get("log_amount", True))
    if pkg["kind"] == "pca_whitened":
        rstd = np.asarray(pkg["rstd"], dtype=float)
    else:
        rstd = np.ones(X.shape[1])
    return models_extra.explain_recon(pkg["model"], X, rstd, contract, top_k=top_k)[0]


def export_csv(result_df: pd.DataFrame, path: str, row_id_col: str = "input_row") -> None:
    """导出：行号、分数、可疑标记、阈值与模型版本，保证可追溯。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    export = result_df.copy()
    if row_id_col not in export.columns:
        export.insert(0, row_id_col, range(len(export)))
    keep = [row_id_col, "anomaly_score", "is_suspicious", "threshold", "model_version"]
    export[keep + [c for c in ("Time", "Amount", "Class") if c in export.columns]].to_csv(path, index=False)
