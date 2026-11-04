# -*- coding: utf-8 -*-
"""全局配置：路径、固定划分边界、随机种子与参数网格（与任务书/策划案一致）。"""

import os
import platform

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = "/Users/m17/Downloads/creditcard.csv"
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
RUNS_DIR = os.path.join(OUTPUTS_DIR, "runs")   # v1.1：每次实验的独立 run 目录（含 manifest.json）
DB_PATH = os.path.join(BASE_DIR, "app.db")

# 固定时间边界（策划案：去重后 Time 不跨集合）
TRAIN_TIME_MAX = 120_393   # Time <= 120393 → 训练集
VAL_TIME_MAX = 145_233     # 120394~145233 → 验证集；>= 145234 → 测试集
EXPECTED_COUNTS = {        # 去重后核对参照
    "train": (170_236, 342), "val": (56_744, 57), "test": (56_746, 74),
}

# 随机种子（预注册，不挑最好的一次）
SEEDS = [42, 52, 62]

# 参数网格（任务书：预先确定有限范围，验证集 AP 选择）
IF_GRID = [  # (n_estimators, max_samples)
    (100, 256), (100, 1024), (200, 256), (200, 1024),
]
LOF_NEIGHBORS = [20, 50]
LOF_REF_SIZE = 20_000      # LOF / 对照 IF 的固定参考样本量（训练正常样本中抽取）

# 阈值准则：验证集 F2 最大；并列时先取误报更少者，再取较高阈值
F2_BETA = 2

HARDWARE_NOTE = f"{platform.platform()} | python {platform.python_version()} | 批量评分 8192 行/批"
