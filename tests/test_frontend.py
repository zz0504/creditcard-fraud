"""Regression checks for the guided UI. Run from project root with python -B."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import features
import predict
import ui_logic as ui


class FrontendContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = ui.demo_transactions(config.DATA_PATH, config.VAL_TIME_MAX, 4)

    def test_csv_without_labels(self):
        parsed = ui.read_transactions(self.df[features.FEATURE_COLS].to_csv(index=False).encode())
        self.assertNotIn('Class', parsed)
        self.assertEqual(parsed['_source_row'].tolist(), [2, 3, 4, 5])

    def test_duplicate_headers_and_empty(self):
        for raw in (b'', b'Amount,Amount\n1,2\n'):
            with self.assertRaises(ValueError):
                ui.read_transactions(raw)

    def test_invalid_data_rejected(self):
        for col, value in [('Amount', -0.5), ('Class', 0.7), ('V1', np.inf)]:
            invalid = self.df.copy().astype(float)
            invalid.loc[0, col] = value
            with self.assertRaises(ValueError):
                ui.read_transactions(invalid.to_csv(index=False).encode())

    def test_each_model_batch_single_and_reload(self):
        for path in Path(config.MODELS_DIR).glob('*.joblib'):
            with self.subTest(model=path.name):
                pkg = predict.load_model(str(path))
                batch = ui.score_in_batches(self.df, pkg, batch_size=2)
                single = [predict.score_single(row, pkg)['anomaly_score'] for _,row in self.df.iterrows()]
                reload = ui.score_in_batches(self.df, predict.load_model(str(path)))
                np.testing.assert_allclose(batch.anomaly_score, single, atol=1e-12)
                np.testing.assert_allclose(batch.anomaly_score, reload.anomaly_score, atol=1e-12)
                self.assertTrue((batch.threshold == pkg['threshold']).all())

    def test_constant_and_out_of_range_threshold_remain_model_default(self):
        base = pd.DataFrame({'anomaly_score':[1.,1.], 'threshold':[2.,2.]})
        result = ui.threshold_result(base, 2.)
        self.assertFalse(result.is_suspicious.any())
        self.assertTrue((result.threshold == 2.).all())

    def test_export_matches_threshold_and_original_row(self):
        pkg = predict.load_model(str(next(Path(config.MODELS_DIR).glob('*.joblib'))))
        base = ui.score_in_batches(self.df, pkg)
        result = ui.threshold_result(base, float(base.anomaly_score.max()) + 1)
        exported = pd.read_csv(io.BytesIO(ui.export_bytes(result,'run','input','model')))
        self.assertFalse(exported.is_suspicious.any())
        self.assertEqual(exported.input_row.tolist(), self.df['_source_row'].tolist())
        self.assertEqual(exported.threshold.tolist(),result.threshold.tolist())
        self.assertTrue((exported.model_sha256 == 'model').all())

    def test_incomplete_run_not_available(self):
        # 自建临时 run 目录验证 completed/incomplete 判定，不依赖本地历史 run
        import tempfile, json as _json
        from pathlib import Path as _P
        with tempfile.TemporaryDirectory() as td:
            r1 = _P(td) / "20261107_ok_run"; (r1 / "results").mkdir(parents=True)
            (r1 / "results" / "a.csv").write_text("x")
            (r1 / "summary.md").write_text("# s")
            (r1 / "manifest.json").write_text(_json.dumps({"consistency": "PASS"}))
            r2 = _P(td) / "20261107_bad_run"; (r2 / "results").mkdir(parents=True)
            (r2 / "manifest.json").write_text(_json.dumps({"consistency": "FAIL"}))
            done, incomplete = ui.completed_runs(td)
            self.assertIn("20261107_ok_run", [p.name for p in done])
            self.assertIn("20261107_bad_run", [p.name for p in incomplete])
        self.assertIn('20261105_162635_5a096d05', [p.name for p in incomplete])


class GuidedFlow(unittest.TestCase):
    def test_demo_threshold_reset_and_model_change(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=60).run()
        self.assertFalse(at.exception)
        next(b for b in at.button if b.label == '体验示例检测 →').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['page'],'检测结果')
        default = at.session_state['result_meta']['default_threshold']
        self.assertEqual(float(at.session_state['result'].threshold.iloc[0]),default)
        with patch('ui_logic.score_in_batches',side_effect=AssertionError('Unexpected rescore')):
            at.number_input[0].set_value(1000.)
            next(b for b in at.button if b.label == '应用阈值').click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.session_state['result'].is_suspicious.any())
            next(b for b in at.button if b.label == '恢复模型默认值').click().run()
            self.assertFalse(at.exception)
            self.assertEqual(float(at.session_state['result'].threshold.iloc[0]),default)
        at.button(key='nav_交易检测').click().run()
        self.assertFalse(at.exception)
        # Selection widget values are model filenames, labels are descriptive names.
        at.selectbox(key='model_choice').set_value('lr_seed42.joblib').run()
        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state['result'])
        at.button(key='run_detect').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['result_meta']['kind'],'lr')
        at.run()
        self.assertIsNotNone(at.session_state['result'])
        self.assertEqual(at.session_state['selected_model'],'lr_seed42.joblib')
        at.button(key='nav_研究资料').click().run()
        self.assertFalse(at.exception)
        at.button(key='nav_使用帮助').click().run()
        self.assertFalse(at.exception)
        at.button(key='nav_开始使用').click().run()
        next(b for b in at.button if b.label == '上传我的交易').click().run()
        self.assertEqual(at.session_state['source_mode'],'上传 CSV')
        self.assertEqual(at.session_state['result_meta']['kind'],'lr')


if __name__ == '__main__':
    unittest.main(verbosity=2)
