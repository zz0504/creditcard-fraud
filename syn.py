# -*- coding: utf-8 -*-
"""合成分布漂移场景（原型，未接入界面）：用测试期真实正常交易构造"变了但策略未变"的批次。

用途（只用于演示与敏感性分析，不参与训练、不进入正式实验数字）：
- 场景叠加在真实交易之上，不凭空生成特征，标签继承原交易；
- 每个场景只改**业务上可解释的少数几个特征方向与幅度**（例如夜间签名偏移），
  用于观察 PCA 重构误差这类"偏离即告警"的评分是否会随分布漂移误报；
- 场景按名义笔数从真实正常交易中按固定随机种子抽样，同样的代码与种子得到同样的批次，
  便于复现与答辩现场重跑。

数据来源说明：V1–V28 均为匿名主成分，没有业务含义；本模块的"金额放大""签名偏移"
只是对匿名特征做固定幅度的平移，不宣称对应真实业务原因。

状态：原型。只用于探索"传感器/口径变化会不会让固定阈值失效"，所得观察尚未纳入
论文实验（论文中的漂移讨论见第 4 章 §4.10.2 分段分析与 §4.10.4 适用范围）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features

BRANCH_SIGNATURE_COLUMNS = ("V3", "V10", "V14", "V17")
BRANCH_SIGNATURE_SHIFT_SD = 5.0


def _normals(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["Class"] == 0].copy() if "Class" in df else df.copy()


def _resample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    return df.iloc[np.sort(idx)].copy()


def scale_shift(df: pd.DataFrame, n: int, factor: float = 3.0, seed: int = 7) -> pd.DataFrame:
    """金额整体放大：模拟客单价/汇率口径变化（Amount 只看业务值，不改 V）。"""
    out = _resample(_normals(df), n, np.random.default_rng(seed))
    out["Amount"] = out["Amount"] * float(factor)
    return out


def branch_signature(df: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """分支机构签名偏移：少数特征方向整体平移固定标准差。

    现实中更换收单机构/设备指纹版本，会让同一批正常交易的设备类特征整体偏移；
    这里只平移固定列，幅度固定，不做任何按标签挑选。
    """
    out = _resample(_normals(df), n, np.random.default_rng(seed))
    sd = df[list(BRANCH_SIGNATURE_COLUMNS)].std()
    dirs = np.sign(df[list(BRANCH_SIGNATURE_COLUMNS)].mean() - df[list(BRANCH_SIGNATURE_COLUMNS)].median())
    dirs = dirs.where(dirs != 0, 1.0)
    for col in BRANCH_SIGNATURE_COLUMNS:
        out[col] = out[col] + dirs[col] * BRANCH_SIGNATURE_SHIFT_SD * sd[col]
    return out


SCENARIOS = {
    "scale": ("金额放大 3 倍", scale_shift, dict(factor=3.0)),
    "branch": ("分支特征签名偏移", branch_signature, {}),
}
