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


def make_training_matrix(train_df: pd.DataFrame, normal_mask: np.ndarray,
                         log_amount: bool = True) -> tuple[np.ndarray, RobustScaler]:
    """在「允许使用的训练数据」（如训练集正常样本）上拟合缩放器并变换。"""
    X_train = build_X(train_df, log_amount)
    scaler = fit_scaler(X_train[normal_mask])
    return scaler.transform(X_train), scaler
