# -*- coding: utf-8 -*-
"""回归测试（正确性）—— 优化方案 §二 的反例与边界条件。

运行：.venv/bin/python tests/test_correctness.py
覆盖：
1) evaluate.f2_threshold 同分组反例 / 换序不变性 / 无正样本 / 非有限分数 / 暴力一致性
2) evaluate.alert_rate_curve 全部同分时报告实际告警数
3) data.validate：Class=0.7、字符串金额、负金额、空表、缺列、NaN/Inf、重复列、合法通过
4) predict.check_columns：负金额 / 非法 Class；predict.apply_threshold 原子更新
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import data
import evaluate
import features
import predict


def assert_eq(actual, expected, label):
    assert actual == expected, f"{label}: 期望 {expected}, 实际 {actual}"


# ---------------- 1. f2_threshold ----------------

def test_f2_threshold_tie_groups():
    """方案 §二.1 反例：y=[1,1,0×9]，score=[2,1×10] → 应返回 2.0。"""
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    assert_eq(evaluate.f2_threshold(y, score), 2.0, "同分组反例阈值")
    rng = np.random.default_rng(0)
    for _ in range(50):
        perm = rng.permutation(len(y))
        assert_eq(evaluate.f2_threshold(y[perm], score[perm]), 2.0, "换序后阈值不变")


def test_f2_threshold_no_positive():
    """验证集无正样本 → 拒绝。"""
    y = np.zeros(10, dtype=int)
    score = np.random.RandomState(0).rand(10)
    try:
        evaluate.f2_threshold(y, score)
        raise AssertionError("应抛 ValueError")
    except ValueError:
        pass


def test_f2_threshold_non_finite():
    """分数含 NaN/Inf → 入口拒绝。"""
    y = np.array([1, 0, 0])
    for bad in (np.nan, np.inf):
        score = np.array([bad, 0.5, 0.2])
        try:
            evaluate.f2_threshold(y, score)
            raise AssertionError("应抛 ValueError")
        except ValueError:
            pass


def test_f2_threshold_empty():
    try:
        evaluate.f2_threshold(np.array([]), np.array([]))
        raise AssertionError("应抛 ValueError")
    except ValueError:
        pass


def _brute_force_f2_threshold(y, score):
    """独立实现：枚举全部唯一分数 + 不发告警候选。"""
    n_pos = int((y == 1).sum())
    cands = list(np.unique(score)) + [np.inf]
    best_key, best_tau = None, None
    for t in cands:
        if np.isinf(t):
            key = (0.0, 0, np.inf)
        else:
            m = evaluate.metrics_at(y, score, float(t))
            key = (round(m["F2"], 12), -m["FP"], float(t))
        if best_key is None or key > best_key:
            best_key, best_tau = key, t
    return best_tau


def test_f2_threshold_consistency_with_brute_force():
    """与独立暴力枚举一致；含离散分数制造同分并列。"""
    rng = np.random.RandomState(42)
    for trial in range(60):
        n = rng.randint(30, 300)
        y = (rng.rand(n) < 0.1).astype(int)
        if y.sum() == 0:
            y[0] = 1
        score = rng.randn(n)
        if trial % 2 == 0:  # 离散化 → 大量同分组
            score = np.round(score, 1)
        fast = evaluate.f2_threshold(y, score)
        brute = _brute_force_f2_threshold(y, score)
        assert fast == brute, f"trial={trial}: fast={fast}, brute={brute}"


# ---------------- 2. alert_rate_curve ----------------

def test_alert_rate_curve_all_tied():
    """全部同分时报告实际告警数（=全部记录），并保留目标值。"""
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.ones(10) * 0.5
    rows = evaluate.alert_rate_curve(y, score, rates=(0.1, 0.5))
    assert len(rows) == 2
    for r in rows:
        assert_eq(r["actual_alerts"], 10, "全部同分时实际告警数")
        assert "target_alerts" in r, "应保留目标每万笔字段"


# ---------------- 3. data.validate ----------------

def _full_df(**over):
    df = pd.DataFrame({c: [0.0] for c in data.REQUIRED_COLS})
    for k, v in over.items():
        df[k] = v
    return df


def test_data_valid_passes():
    r = data.validate(_full_df())
    assert r["ok"], f"合法数据应通过: {r}"


def test_data_class_float_rejected():
    r = data.validate(_full_df(Class=[0.7]))
    assert not r["ok"], f"Class=0.7 应被拒绝（不得截断为 0）: {r}"


def test_data_negative_amount_rejected():
    r = data.validate(_full_df(Amount=[-5.0]))
    assert not r["ok"], f"负金额应被拒绝: {r}"


def test_data_string_amount_no_typeerror():
    """不可解析字符串 → 拒绝且不抛 TypeError；可解析的 "10" 按统一数值转换接受。"""
    try:
        r_bad = data.validate(_full_df(Amount=["abc"]))
    except TypeError as e:
        raise AssertionError(f"不得抛 TypeError: {e}")
    assert not r_bad["ok"], f"不可解析字符串金额应被拒绝: {r_bad}"
    r_ok = data.validate(_full_df(Amount=["10"]))
    assert r_ok["ok"], f"可解析字符串金额按统一数值转换应接受: {r_ok}"


def test_data_empty_rejected():
    r = data.validate(pd.DataFrame(columns=data.REQUIRED_COLS))
    assert not r["ok"], f"空表应被拒绝: {r}"


def test_data_missing_cols_rejected():
    r = data.validate(pd.DataFrame({"Time": [1.0], "Amount": [10.0], "Class": [0]}))
    assert not r["ok"], "缺 V1-V28 应被拒绝"


def test_data_nan_inf_rejected():
    r = data.validate(_full_df(Amount=[np.inf]))
    assert not r["ok"], "Inf 应被拒绝"


def test_data_duplicate_columns_rejected():
    df = _full_df()
    df.columns = data.REQUIRED_COLS[:-1] + ["Amount"]  # Class 被换成 Amount → 重复
    r = data.validate(df)
    assert not r["ok"], f"重复列名应被拒绝: {r}"


def test_data_require_class_false():
    """require_class=False：无 Class 列可通过，非法 Class 仍拒绝。"""
    df = _full_df().drop(columns=["Class"])
    assert data.validate(df, require_class=False)["ok"], "无 Class 的预测输入应通过"
    df2 = _full_df(Class=[2])
    assert not data.validate(df2, require_class=False)["ok"], "Class=2 存在时仍应拒绝"


# ---------------- 4. predict ----------------

def test_predict_negative_amount_rejected():
    df = pd.DataFrame({c: [1.0] for c in features.FEATURE_COLS})
    df["Amount"] = [-0.5]
    try:
        predict.check_columns(df)
        raise AssertionError("负金额应被拒绝")
    except ValueError as e:
        assert "Amount" in str(e) or "负" in str(e), f"错误信息应指向 Amount: {e}"


def test_predict_invalid_class_rejected():
    df = pd.DataFrame({c: [1.0] for c in features.FEATURE_COLS})
    df["Class"] = [2]
    try:
        predict.check_columns(df)
        raise AssertionError("Class=2 应被拒绝")
    except ValueError:
        pass


def test_apply_threshold_atomic():
    base = pd.DataFrame({"anomaly_score": [0.1, 0.5, 0.9]})
    out = predict.apply_threshold(base, 0.5)
    assert_eq(out["threshold"].tolist(), [0.5, 0.5, 0.5], "threshold 列")
    assert_eq(out["is_suspicious"].tolist(), [False, True, True], "is_suspicious 列")
    assert "threshold" not in base.columns, "原 DataFrame 不得被修改"
    out2 = predict.apply_threshold(base, 0.95)
    assert_eq(out2["is_suspicious"].tolist(), [False, False, False], "换阈值重判")


if __name__ == "__main__":
    tests = sorted(k for k in dir() if k.startswith("test_"))
    failed = []
    for name in tests:
        print(f"{name} ... ", end="", flush=True)
        try:
            globals()[name]()
            print("PASS")
        except Exception as e:
            print(f"FAIL  {e}")
            failed.append((name, e))
    print(f"\n共 {len(tests)} 个用例，通过 {len(tests) - len(failed)}，失败 {len(failed)}")
    for name, e in failed:
        print(f"  ✗ {name}: {e}")
    sys.exit(1 if failed else 0)
