# -*- coding: utf-8 -*-
"""训练（train.py）：孤立森林、LOF、逻辑回归监督参照；验证集选型；模型包管理。

设定说明（任务书 §4.3-4 / 策划案 §四）：
- 主实验：训练集「正常样本」拟合 IF/LOF（用标签筛选训练样本，属半监督异常检测）；
- LR 监督参照使用完整训练集与标签，与半监督方法信息条件不同，不混称同一竞赛；
- 参数配置与阈值均由验证集选择，最终测试前锁定；流程含验证标签校准，
  不得表述为完全无监督学习。
"""

import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor

import config
import evaluate
import features


# ---------------- 模型构造 ----------------

def make_iforest(n_estimators: int, max_samples: int, seed: int) -> IsolationForest:
    return IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                           contamination="auto", random_state=seed, n_jobs=-1)


def make_lof(n_neighbors: int) -> LocalOutlierFactor:
    return LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)


def anomaly_score(model, X: np.ndarray) -> np.ndarray:
    """统一约定：分数越大越异常（IF/LOF 取 -score_samples）。"""
    return -model.score_samples(X)


def make_lr(seed: int) -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)


# ---------------- 参考子样本 ----------------

def subsample_normal_indices(y_train: np.ndarray, size: int, seed: int) -> np.ndarray:
    """从训练集正常样本中固定随机抽取参考子样本（记录索引与种子，不挑选效果好的子集）。"""
    normal_idx = np.where(y_train == 0)[0]
    rng = np.random.default_rng(seed)
    return rng.choice(normal_idx, size=min(size, len(normal_idx)), replace=False)


# ---------------- 验证集选型 ----------------

def select_if_config(Xn: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
                     seed: int, log=print) -> tuple[tuple[int, int], float]:
    """IF 四组配置按验证集 AP 选择；返回 ((n_estimators, max_samples), val_ap)。"""
    best_cfg, best_ap = None, -1.0
    for ne, ms in config.IF_GRID:
        m = make_iforest(ne, ms, seed).fit(Xn)
        a = evaluate.ap(yva, anomaly_score(m, Xva))
        log(f"  IF(n_estimators={ne}, max_samples={ms}): 验证集 AP={a:.4f}")
        if a > best_ap:
            best_cfg, best_ap = (ne, ms), a
    log(f"  → 选定 IF 配置 {best_cfg}（验证集 AP={best_ap:.4f}）")
    return best_cfg, best_ap


def select_lof_neighbors(Xn_ref: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
                         log=print) -> tuple[int, float]:
    """LOF n_neighbors∈{20,50} 按验证集 AP 选择。"""
    best_nn, best_ap = None, -1.0
    for nn in config.LOF_NEIGHBORS:
        m = make_lof(nn).fit(Xn_ref)
        a = evaluate.ap(yva, anomaly_score(m, Xva))
        log(f"  LOF(n_neighbors={nn}): 验证集 AP={a:.4f}")
        if a > best_ap:
            best_nn, best_ap = nn, a
    log(f"  → 选定 LOF n_neighbors={best_nn}（验证集 AP={best_ap:.4f}）")
    return best_nn, best_ap


# ---------------- 模型包 ----------------

def save_package(path: str, *, model, scaler, kind: str, threshold: float,
                 config_dict: dict, train_scope: str, seed: int, log_amount: bool,
                 val_metrics: dict, ref_indices=None, feature_names=None,
                 extras: dict = None) -> str:
    payload = dict(
        model=model, scaler=scaler, kind=kind, threshold=threshold,
        config=config_dict, train_scope=train_scope, seed=seed, log_amount=log_amount,
        feature_names=list(features.FEATURE_COLS if feature_names is None else feature_names),
        val_metrics=val_metrics,
        ref_sample_indices=(np.asarray(ref_indices) if ref_indices is not None else None),
        sklearn_version=sklearn.__version__, created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    if extras:
        payload.update(extras)
    joblib.dump(payload, path)
    return path


def load_package(path: str) -> dict:
    return joblib.load(path)


# ---------------- 训练入口 ----------------

def fit_with_timing(model, X: np.ndarray, y: np.ndarray = None) -> tuple[object, float]:
    t0 = time.perf_counter()
    model.fit(X) if y is None else model.fit(X, y)
    return model, time.perf_counter() - t0


def score_with_timing(model, X: np.ndarray, kind: str, batch: int = 8192) -> tuple[np.ndarray, float]:
    """分批推理并计时；LR 用 predict_proba，其余用 -score_samples。"""
    t0 = time.perf_counter()
    out = []
    for s in range(0, len(X), batch):
        xb = X[s:s + batch]
        if kind == "lr":
            out.append(model.predict_proba(xb)[:, 1])
        else:
            out.append(-model.score_samples(xb))
    return np.concatenate(out), time.perf_counter() - t0
