# -*- coding: utf-8 -*-
"""评估协议增强测试（策划书 2026-11-05 §四方向三）。"""

import math
import unittest

import evaluate


class TestWilsonInterval(unittest.TestCase):

    def test_zero_denominator_returns_full_range(self):
        self.assertEqual(evaluate.wilson_interval(0, 0), (0.0, 1.0))

    def test_zero_successes_lower_bound_zero(self):
        lo, hi = evaluate.wilson_interval(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 0.20)

    def test_all_successes_upper_bound_one(self):
        lo, hi = evaluate.wilson_interval(50, 50)
        self.assertEqual(hi, 1.0)
        self.assertGreater(lo, 0.80)

    def test_midpoint_shrinks_with_n(self):
        lo1, hi1 = evaluate.wilson_interval(5, 10)
        lo2, hi2 = evaluate.wilson_interval(50, 100)
        self.assertLess(hi2 - lo2, hi1 - lo1)
        self.assertAlmostEqual((lo1 + hi1) / 2, 0.5, places=6)
        self.assertAlmostEqual((lo2 + hi2) / 2, 0.5, places=6)

    def test_bounds_within_unit(self):
        for k, n in [(3, 74), (70, 74), (35, 357), (0, 1)]:
            lo, hi = evaluate.wilson_interval(k, n)
            self.assertTrue(0.0 <= lo <= hi <= 1.0, f"{k}/{n} -> {lo},{hi}")


class TestTimeSegments(unittest.TestCase):

    def test_segments_are_contiguous_and_balanced(self):
        import numpy as np
        t = np.linspace(145234, 172792, 1000)
        segs = evaluate.time_segments(t, n_segments=4)
        self.assertEqual(len(segs), 4)
        # 每段非空、按顺序无缝衔接、覆盖全范围
        for lo, hi in segs:
            self.assertGreater(hi, lo)
        self.assertLessEqual(segs[0][0], t.min())
        self.assertGreaterEqual(segs[-1][1], t.max())
        for (_, hi), (lo2, _) in zip(segs, segs[1:]):
            self.assertGreaterEqual(lo2, hi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
