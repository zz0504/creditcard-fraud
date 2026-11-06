# -*- coding: utf-8 -*-
"""PCA 接入回归测试（策划书 2026-11-05 §四方向一）。

验收条款：
- 推理按模型包声明的特征契约选择输入（28 维 PCA 包不要求 Amount 列）；
- 29 维缩放器/特征清单不得套入仅 V 特征的 PCA 包（入口拒绝）；
- 单笔、批量、分块、换序、追加其他交易后，同一交易的 PCA 分数保持一致；
- 模型身份（model_version）正确反映 kind 与配置。
"""

import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

import features
import predict
import ui_logic as ui


def _make_v_frame(n=40, seed=7):
    rng = np.random.default_rng(seed)
    data = {f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)}
    df = pd.DataFrame(data)
    df["Amount"] = rng.uniform(0, 500, n)
    df["Time"] = np.arange(n)
    return df


def _make_pca_pkg(df):
    """按实验 6b 的真实流程构造 28 维 PCA 包。"""
    X = df[features.V_COLS].to_numpy(dtype=float)
    scaler = RobustScaler().fit(X)
    Xs = scaler.transform(X)
    model = PCA(n_components=24, random_state=42).fit(Xs)
    pkg = dict(model=model, scaler=scaler, kind="pca_recon", threshold=1.0,
               config={"n_components": 24}, train_scope="pca_recon_normals",
               seed=42, log_amount=False, feature_names=list(features.V_COLS),
               val_metrics={"ap": 0.6446}, sklearn_version="test")
    return pkg, Xs


class TestFeatureContract(unittest.TestCase):

    def test_pca_pkg_does_not_require_amount(self):
        """28 维契约：缺 Amount 列也能评分（Amount 不进入特征）。"""
        df = _make_v_frame().drop(columns=["Amount"])
        pkg, _ = _make_pca_pkg(_make_v_frame())
        res = predict.score_dataframe(df, pkg)
        self.assertEqual(len(res), len(df))
        self.assertTrue(np.isfinite(res["anomaly_score"]).all())

    def test_29_feature_scaler_rejected_for_v_only_pca(self):
        """29 特征缩放器（含 Amount）套入 28 维契约必须被拒绝。"""
        df = _make_v_frame()
        pkg, _ = _make_pca_pkg(df)
        pkg["scaler"] = RobustScaler().fit(df[features.FEATURE_COLS].to_numpy())  # 29 维
        with self.assertRaises(ValueError):
            predict.score_dataframe(df, pkg)

    def test_missing_v_column_rejected(self):
        df = _make_v_frame().drop(columns=["V28"])
        pkg, _ = _make_pca_pkg(_make_v_frame())
        with self.assertRaises(ValueError):
            predict.score_dataframe(df, pkg)


class TestPcaScoreConsistency(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _make_v_frame(60, seed=11)
        cls.pkg, _ = _make_pca_pkg(cls.df)

    def test_single_equals_batch(self):
        single = predict.score_single(self.df.iloc[3].to_dict(), self.pkg)
        batch = predict.score_dataframe(self.df, self.pkg)
        self.assertAlmostEqual(single["anomaly_score"], batch["anomaly_score"].iloc[3], places=12)

    def test_chunked_equals_whole(self):
        whole = predict.score_dataframe(self.df, self.pkg)
        chunked = ui.score_in_batches(self.df, self.pkg, batch_size=13)
        np.testing.assert_array_equal(whole["anomaly_score"], chunked["anomaly_score"])

    def test_order_and_neighbors_do_not_change_score(self):
        """换序、追加其他交易后，原交易分数保持不变（无批次排名依赖）。"""
        base = predict.score_dataframe(self.df, self.pkg)
        shuffled = self.df.sample(frac=1.0, random_state=3)
        res_shuffled = predict.score_dataframe(shuffled, self.pkg).sort_index()
        np.testing.assert_array_equal(base["anomaly_score"], res_shuffled["anomaly_score"])
        extra = _make_v_frame(25, seed=99)
        extra["Time"] = 10_000 + np.arange(len(extra))
        combined = pd.concat([self.df, extra], ignore_index=True)
        res_comb = predict.score_dataframe(combined, self.pkg)
        np.testing.assert_array_equal(base["anomaly_score"], res_comb["anomaly_score"].iloc[:len(self.df)])

    def test_score_matches_direct_reconstruction(self):
        """分数定义即 L2 重构误差（与实验代码同式）。"""
        Xs = self.pkg["scaler"].transform(self.df[features.V_COLS].to_numpy(dtype=float))
        m = self.pkg["model"]
        direct = np.linalg.norm(Xs - m.inverse_transform(m.transform(Xs)), axis=1)
        res = predict.score_dataframe(self.df, self.pkg)
        np.testing.assert_allclose(direct, res["anomaly_score"], rtol=0, atol=1e-12)

    def test_model_version_identity(self):
        res = predict.score_dataframe(self.df, self.pkg)
        self.assertEqual(res["model_version"].iloc[0], "pca_recon-{'n_components': 24}-seed42")


class TestUiPackageValidation(unittest.TestCase):

    def test_pca_kind_accepted_with_v_contract(self):
        pkg, _ = _make_pca_pkg(_make_v_frame())
        ui.validate_package(pkg)  # 不抛错即通过

    def test_mismatched_feature_names_rejected(self):
        pkg, _ = _make_pca_pkg(_make_v_frame())
        pkg["feature_names"] = list(features.FEATURE_COLS)  # 29 维清单冒充
        with self.assertRaises(ValueError):
            ui.validate_package(pkg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
