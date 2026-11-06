# -*- coding: utf-8 -*-
"""白化残差 PCA 包回归测试（实验 11 接入，只读审查 2026-11-06 方向）。"""

import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

import features
import models_extra
import predict
import ui_logic as ui


def _setup(n=50):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)})
    X = df[features.V_COLS].to_numpy(dtype=float)
    scaler = RobustScaler().fit(X)
    Xs = scaler.transform(X)
    pca = PCA(n_components=26, random_state=42).fit(Xs)
    rstd = models_extra.fit_whitened_resid(pca, Xs)
    pkg = dict(model=pca, scaler=scaler, kind="pca_whitened", threshold=5.0,
               config={"n_components": 26, "resid": "whitened"}, train_scope="pca_whitened_normals",
               seed=42, log_amount=False, feature_names=list(features.V_COLS),
               val_metrics={"ap": 0.7}, rstd=rstd)
    return df, Xs, pkg


class TestWhitenedPca(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df, cls.Xs, cls.pkg = _setup()

    def test_score_matches_direct_formula(self):
        ref = models_extra.whitened_resid_score(self.pkg["model"], self.Xs, self.pkg["rstd"])
        res = predict.score_dataframe(self.df, self.pkg)
        np.testing.assert_allclose(ref, res["anomaly_score"], rtol=0, atol=1e-12)

    def test_single_batch_and_order_consistent(self):
        batch = predict.score_dataframe(self.df, self.pkg)["anomaly_score"].to_numpy()
        single = predict.score_single(self.df.iloc[7].to_dict(), self.pkg)["anomaly_score"]
        self.assertAlmostEqual(single, batch[7], places=10)
        shuffled = predict.score_dataframe(self.df.sample(frac=1, random_state=1), self.pkg).sort_index()
        np.testing.assert_array_equal(batch, shuffled["anomaly_score"].to_numpy())

    def test_missing_rstd_rejected(self):
        bad = dict(self.pkg)
        bad.pop("rstd")
        with self.assertRaises(ValueError):
            predict.score_dataframe(self.df, bad)

    def test_ui_accepts_whitened_kind(self):
        ui.validate_package(self.pkg)
        self.assertEqual(ui.MODEL_NAMES["pca_whitened"], "白化残差 PCA · 仅V特征")


if __name__ == "__main__":
    unittest.main(verbosity=2)
