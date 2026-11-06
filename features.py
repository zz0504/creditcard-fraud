# -*- coding: utf-8 -*-
"""特征流程（features.py）：V1-V28 + Amount 共 29 个输入，log1p + RobustScaler。

纪律（任务书 §4.2 / 策划案 §三.3）：
- 所有需要学习参数的预处理只在允许的训练数据上 fit，验证/测试/新数据只 transform；
- 训练与预测共用同一函数，推理时不得重新 fit；
- 特征清单、log 开关、缩放器随模型包一起版本化保存。
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from data import V_COLS

FEATURE_COLS = V_COLS + ["Amount"]


def build_X(df: pd.DataFrame, log_amount: bool = True) -> pd.DataFrame:
    """取 29 个输入特征；Amount 可选 log1p 变换（压缩长尾）。Time 不进入特征。"""
    X = df[FEATURE_COLS].astype(float).copy()
    if log_amount:
        X["Amount"] = np.log1p(X["Amount"])
    return X


def fit_scaler(X: pd.DataFrame) -> RobustScaler:
    return RobustScaler().fit(X)


def transform(df: pd.DataFrame, scaler: RobustScaler, log_amount: bool = True) -> np.ndarray:
    """与 build_X 配套：输入为含原始 Amount 的 DataFrame，仅做变换、不重新拟合。"""
    return scaler.transform(build_X(df, log_amount=log_amount))


# ---------------- 特征契约（策划书 2026-11-05 §四方向一） ----------------

def build_X_contract(df: pd.DataFrame, feature_names, log_amount: bool = True) -> pd.DataFrame:
    """按模型包声明的特征契约构建输入列；契约外列不参与，Amount 在契约内才做 log1p。"""
    cols = list(feature_names)
    X = df[cols].astype(float).copy()
    if "Amount" in cols and log_amount:
        X["Amount"] = np.log1p(X["Amount"])
    return X


def transform_contract(df: pd.DataFrame, scaler: RobustScaler, feature_names, log_amount: bool = True) -> np.ndarray:
    """契约化变换：先核对缩放器维度与契约一致（防止 29 维缩放器套入 28 维模型）。

    按缩放器拟合时的输入形态传参（DataFrame-fit 带 feature_names、ndarray-fit 不带），
    避免两类模型包互相触发 sklearn 特征名警告。
    """
    X = build_X_contract(df, feature_names, log_amount)
    n_expected = getattr(scaler, "n_features_in_", None)
    if n_expected is not None and int(n_expected) != X.shape[1]:
        raise ValueError(
            f"缩放器维度（{int(n_expected)}）与模型特征契约（{X.shape[1]} 列）不一致："
            "不得将 29 特征缩放器用于仅 V 特征模型，反之亦然")
    return scaler.transform(X if hasattr(scaler, "feature_names_in_") else X.to_numpy())


def make_training_matrix(train_df: pd.DataFrame, normal_mask: np.ndarray,
                         log_amount: bool = True) -> tuple[np.ndarray, RobustScaler]:
    """在「允许使用的训练数据」（如训练集正常样本）上拟合缩放器并变换。"""
    X_train = build_X(train_df, log_amount)
    scaler = fit_scaler(X_train[normal_mask])
    return scaler.transform(X_train), scaler
