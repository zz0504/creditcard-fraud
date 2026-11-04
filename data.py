# -*- coding: utf-8 -*-
"""数据核验、SHA-256、去重与固定时间划分（data.py）。

规则（任务书 §4.1 / 策划案 §三.1-2）：
- 原始文件只读不改，记录 SHA-256 与行数；
- 训练数据全字段去重保留首条（缺唯一交易号，仅为防重复样本影响实验的约定）；
- 按 Time 固定边界切分，相同 Time 不跨集合；
- Class 仅作标签，不作为输入特征。

v1.1 修复（优化方案 §二.3 / §三.1）：
- Class 的 0/1 检查基于原始值（在调用方 cast int 之前），0.7 等不再被截断混入；
- Amount 先统一 pd.to_numeric 转换，再做有限性/非负检查，字符串金额不再触发 TypeError；
- 显式拒绝空表/零行、重复列名；
- require_class=False 时不再要求 Class 列（修复旧逻辑仍强制 Class 的问题）；
- load_and_prepare 顺序改为 validate(原始) → cast(Class=int) → 去重 → 划分。
"""

import hashlib

import numpy as np
import pandas as pd

import config

V_COLS = [f"V{i}" for i in range(1, 29)]
REQUIRED_COLS = ["Time"] + V_COLS + ["Amount", "Class"]
FEATURE_ONLY_COLS = ["Time"] + V_COLS + ["Amount"]  # 预测模式（require_class=False）所需


def sha256_of(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate(df: pd.DataFrame, require_class: bool = True, max_bad: int = 20) -> dict:
    """字段与数值核验（基于原始值；调用方不得先对 Class 做 astype(int)）。

    返回 dict(ok, problems, n_rows)；problems 含前 max_bad 个坏行行号与原因。
    无效输入只返回报告，不抛 TypeError。
    """
    problems = []

    def bad(reason, rows):
        for r in rows[:max_bad]:
            problems.append(f"行 {r}: {reason}")

    if df is None or len(df) == 0:
        return dict(ok=False, problems=["输入为空表或零行"], n_rows=0)

    dup = df.columns[df.columns.duplicated()].tolist()
    if dup:
        return dict(ok=False, problems=[f"存在重复列名: {sorted(set(dup))}"], n_rows=len(df))

    need = REQUIRED_COLS if require_class else FEATURE_ONLY_COLS
    missing = [c for c in need if c not in df.columns]
    if missing:
        return dict(ok=False, problems=[f"缺少列: {missing}"], n_rows=len(df))

    for c in FEATURE_ONLY_COLS:
        conv = pd.to_numeric(df[c], errors="coerce").astype(float)
        bad_rows = df.index[conv.isna() | ~np.isfinite(conv)].tolist()
        if bad_rows:
            bad(f"列 {c} 存在非数值/非有限值", bad_rows)
        if c == "Amount":
            neg = df.index[conv < 0].tolist()
            if neg:
                bad("Amount 为负", neg)

    if "Class" in df.columns:
        cls = pd.to_numeric(df["Class"], errors="coerce")
        bad_cls = df.index[~cls.isin([0, 1])].tolist()
        if bad_cls:
            bad("Class 取值不是 0/1（按原始值判定，未做整数截断）", bad_cls)

    return dict(ok=len(problems) == 0, problems=problems, n_rows=len(df))


def dedup_keep_first(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """全字段去重保留首条；预测数据不调用本函数。"""
    n_before = len(df)
    fraud_before = int(df["Class"].sum())
    df2 = df.drop_duplicates(subset=REQUIRED_COLS, keep="first").reset_index(drop=True)
    report = dict(n_before=n_before, n_after=len(df2), removed=n_before - len(df2),
                  fraud_before=fraud_before, fraud_after=int(df2["Class"].sum()))
    return df2, report


def time_split(df: pd.DataFrame) -> dict:
    """按固定 Time 边界切分（不跨集合），返回各集合与核对报告。"""
    train = df[df["Time"] <= config.TRAIN_TIME_MAX]
    val = df[(df["Time"] > config.TRAIN_TIME_MAX) & (df["Time"] <= config.VAL_TIME_MAX)]
    test = df[df["Time"] > config.VAL_TIME_MAX]
    report = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        exp_n, exp_f = config.EXPECTED_COUNTS[name]
        report[name] = dict(n=len(part), fraud=int(part["Class"].sum()),
                            expected=(exp_n, exp_f),
                            match=(len(part) == exp_n and int(part["Class"].sum()) == exp_f))
    return dict(train=train.reset_index(drop=True), val=val.reset_index(drop=True),
                test=test.reset_index(drop=True), report=report)


def load_and_prepare(path: str = config.DATA_PATH, log=print) -> dict:
    """完整入口：validate(原始) → cast(Class=int) → 去重 → 时间划分。"""
    df = pd.read_csv(path)
    v = validate(df)
    if not v["ok"]:
        raise ValueError("数据核验失败: " + "; ".join(v["problems"]))
    df["Class"] = pd.to_numeric(df["Class"]).astype(int)
    digest = sha256_of(path)
    df2, dedup_report = dedup_keep_first(df)
    parts = time_split(df2)
    log(f"SHA-256: {digest[:16]}...  原始 {len(df)} 条 → 去重后 {len(df2)} 条"
        f"（移除 {dedup_report['removed']} 条，欺诈 {dedup_report['fraud_before']}→{dedup_report['fraud_after']}）")
    for name in ("train", "val", "test"):
        r = parts["report"][name]
        flag = "OK" if r["match"] else "与策划案参照不一致"
        log(f"{name}: {r['n']} 条 / 欺诈 {r['fraud']}（参照 {r['expected'][0]}/{r['expected'][1]}）{flag}")
    return dict(sha256=digest, raw_n=len(df), dedup=dedup_report,
                splits=parts, report=parts["report"])
