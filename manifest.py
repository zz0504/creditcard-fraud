# -*- coding: utf-8 -*-
"""运行 manifest（manifest.py）：每次实验生成唯一 run_id 与完整元数据。

记录：数据 SHA-256、源码文件 SHA-256、运行环境与依赖版本、特征与预处理协议、
时间边界、划分核对、随机种子、参考样本量、锁定配置、各阶段耗时、模型文件摘要
与验证集阈值。任一导出结果可经 run_id → manifest.json 追溯到准确的
「模型 + 输入数据 + 阈值 + 运行环境」。
"""

import hashlib
import importlib.metadata
import json
import os
import platform as _platform
import sys
import time
import uuid

import sklearn

import config
import data


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_digests(base_dir: str) -> dict[str, str]:
    out = {}
    for name in ("config.py", "data.py", "features.py", "train.py",
                 "evaluate.py", "predict.py", "models_extra.py", "experiments.py",
                 "experiment_baselines.py", "experiment_comparisons.py",
                 "experiment_robustness.py", "experiment_reports.py",
                 "run_lifecycle.py", "ui_logic.py", "app.py", "manifest.py"):
        p = os.path.join(base_dir, name)
        if os.path.exists(p):
            out[name] = sha256_file(p)
    return out


def _runtime_deps() -> dict[str, str]:
    out = {}
    for p in ("scikit-learn", "numpy", "pandas", "joblib", "scipy", "matplotlib", "torch"):
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = "N/A"
    return out


def new_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


def generate(data_path: str = config.DATA_PATH, base_dir: str | None = None,
             splits_report: dict | None = None, if_cfg=None, lof_nn=None,
             seeds=None, lof_ref_size: int | None = None) -> dict:
    """构造 manifest 骨架；阈值、模型摘要、耗时等由调用方在运行中/结束后追加。"""
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        data_sha = data.sha256_of(data_path)
    except OSError:
        data_sha = "UNAVAILABLE"
    return {
        "run_id": new_run_id(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code_version": "v1.1",
        "git_note": "见 git log；源码逐文件 SHA-256 如下",
        "data_path": data_path,
        "data_sha256": data_sha,
        "source_sha256": _source_digests(base_dir),
        "python_version": sys.version.split()[0],
        "platform": _platform.platform(),
        "sklearn_version": sklearn.__version__,
        "deps": _runtime_deps(),
        "protocol": {
            "time_boundary": {"train_max": config.TRAIN_TIME_MAX,
                              "val_max": config.VAL_TIME_MAX},
            "features": data.V_COLS + ["Amount"],
            "amount_transform": "log1p + RobustScaler（缩放器仅在训练正常样本 fit）",
            "threshold_rule": "验证集唯一分数值枚举；并列 F2 最大 → FP 最少 → 阈值最高（v1.1）",
            "selection": "验证集 AP 选型，测试集一次性评价",
        },
        "splits": splits_report or {},
        "seeds": list(seeds or config.SEEDS),
        "if_grid": [list(c) for c in config.IF_GRID],
        "lof_neighbors": list(config.LOF_NEIGHBORS),
        "lof_ref_size": lof_ref_size if lof_ref_size is not None else config.LOF_REF_SIZE,
        "selected_if_config": list(if_cfg) if if_cfg else None,
        "selected_lof_neighbors": lof_nn,
    }


def save(mf: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mf, f, ensure_ascii=False, indent=2)
    return path
