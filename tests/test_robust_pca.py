# -*- coding: utf-8 -*-
"""稳健 PCA（迭代修剪）回归测试：剔除高残差、干净数据无损、污染恢复。"""

import unittest

import numpy as np

import models_extra as me


def _make_data(n=6000, n_outlier=60, seed=7):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (n, 10)) @ rng.normal(0, 1, (10, 10)) * 0.3
    out = rng.normal(8, 1, (n_outlier, 10))  # 远离正常的污染点
    return np.vstack([base, out]), n


class TestRobustPCA(unittest.TestCase):

    def test_trims_high_residual_rows(self):
        X, n_clean = _make_data()
        _, kept = me.fit_robust_pca(X, n_components=5, rounds=3, trim=0.02)
        kept_fraud = (kept >= n_clean).sum()
        self.assertLessEqual(kept_fraud, 6, f"污染点应基本被剔除（残留 {kept_fraud}）")

    def test_clean_data_no_harm(self):
        """干净数据上稳健拟合不应明显劣于直接拟合（同分布测试集 AP 差 < 0.02）。"""
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(3)
        A = rng.normal(0, 1, (10, 10))
        Xtr = rng.normal(0, 1, (8000, 10)) @ A
        Xte = rng.normal(0, 1, (3000, 10)) @ A
        y = (np.abs(Xte[:, 0]) > 2.5).astype(int)  # 人造"异常"
        def ap_of(p):
            r = np.linalg.norm(Xte - p.inverse_transform(p.transform(Xte)), axis=1)
            order = np.argsort(-r)
            ranks = np.empty_like(order); ranks[order] = np.arange(len(r))
            return (y[order][: y.sum()].sum()) / max(y.sum(), 1)
        p_plain = PCA(n_components=6, random_state=42).fit(Xtr)
        p_rob, _ = me.fit_robust_pca(Xtr, n_components=6, rounds=3, trim=0.02)
        self.assertGreaterEqual(ap_of(p_rob), ap_of(p_plain) - 1e-9)

    def test_returns_valid_pca(self):
        from sklearn.decomposition import PCA
        X, _ = _make_data(n=2000, n_outlier=0)
        p, kept = me.fit_robust_pca(X, n_components=4)
        self.assertIsInstance(p, PCA)
        self.assertLess(len(kept), len(X))       # 确实发生修剪
        self.assertGreater(len(kept), len(X) * 0.85)


if __name__ == "__main__":
    unittest.main(verbosity=2)
