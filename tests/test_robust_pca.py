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

    def test_clean_synthetic_no_harm(self):
        """合成高斯数据上稳健拟合不差于直接拟合（precision@异常集口径）。

        注意：这只验证合成场景下的相对关系；真实数据上修剪有损
        （0.728→0.646，见实验 17 的 0% 档），本测试不用于支持"干净无损"结论。
        """
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(3)
        A = rng.normal(0, 1, (10, 10))
        Xtr = rng.normal(0, 1, (8000, 10)) @ A
        Xte = rng.normal(0, 1, (3000, 10)) @ A
        y = (np.abs(Xte[:, 0]) > 2.5).astype(int)  # 人造"异常"（远离主成分方向）

        def hit_rate(p):
            r = np.linalg.norm(Xte - p.inverse_transform(p.transform(Xte)), axis=1)
            top = np.argsort(-r)[: int(y.sum())]   # 取与异常数等长的名单，报命中率
            return y[top].sum() / max(y.sum(), 1)

        p_plain = PCA(n_components=6, random_state=42).fit(Xtr)
        p_rob, _ = me.fit_robust_pca(Xtr, n_components=6, rounds=3, trim=0.02)
        # 容差 0.05：合成场景下两者命中率应基本一致（不要求严格相等）
        self.assertGreaterEqual(hit_rate(p_rob), hit_rate(p_plain) - 0.05)

    def test_returns_valid_pca(self):
        from sklearn.decomposition import PCA
        X, _ = _make_data(n=2000, n_outlier=0)
        p, kept = me.fit_robust_pca(X, n_components=4)
        self.assertIsInstance(p, PCA)
        self.assertLess(len(kept), len(X))       # 确实发生修剪
        self.assertGreater(len(kept), len(X) * 0.85)


if __name__ == "__main__":
    unittest.main(verbosity=2)
