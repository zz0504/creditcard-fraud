# -*- coding: utf-8 -*-
"""冻结分位数映射测试（策划书 2026-11-05 §四方向二）。

验收条款：对同一交易进行单笔、分块、换序和追加其他交易后，原分数保持一致；
不得把每个新批次重新排名作为单笔评分。
"""

import unittest

import numpy as np

from experiments import frozen_percentile


class TestFrozenPercentile(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.calib = rng.normal(0, 1, 5000)  # 冻结校准分布
        cls.queries = rng.normal(0.2, 1.5, 200)

    def test_batch_order_and_neighbors_do_not_change_score(self):
        """换序、分块、追加其他查询后，原分数逐位不变（无批次依赖）。"""
        base = frozen_percentile(self.queries, self.calib)
        shuffled = frozen_percentile(self.queries[::-1], self.calib)[::-1]
        np.testing.assert_array_equal(base, shuffled)
        chunked = np.concatenate([frozen_percentile(self.queries[i:i+7], self.calib)
                                  for i in range(0, len(self.queries), 7)])
        np.testing.assert_array_equal(base, chunked)
        extra = np.random.default_rng(9).normal(50, 10, 100)  # 追加极端异常查询
        combined = frozen_percentile(np.concatenate([self.queries, extra]), self.calib)
        np.testing.assert_array_equal(base, combined[:len(self.queries)])

    def test_monotone_in_query(self):
        """映射对查询分数单调不减（保序）。"""
        qs = np.array([-3.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0])
        out = frozen_percentile(qs, self.calib)
        self.assertTrue(np.all(np.diff(out) >= 0), f"非单调: {out}")

    def test_output_bounded_and_finite(self):
        out = frozen_percentile(np.array([-1e9, 0.0, 1e9]), self.calib)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
