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
        for col, value in [('Amount', -0.5), ('Class', 0.7), ('V1', np.inf), ('V1', -np.inf)]:
            invalid = self.df.copy().astype(float)
            invalid.loc[0, col] = value
            with self.assertRaises(ValueError):
                ui.read_transactions(invalid.to_csv(index=False).encode())

    def test_missing_values_rejected(self):
        """空单元格（pandas 读成 NaN）不是合法数值，必须在入口拒绝。"""
        for col in ('V1', 'Amount'):
            raw = self.df[features.FEATURE_COLS].to_csv(index=False).encode().splitlines(keepends=True)
            header = raw[0].decode().strip().split(',')
            row = raw[1].decode().strip().split(',')
            row[header.index(col)] = ''
            broken = b''.join([raw[0], (','.join(row) + '\n').encode()] + raw[2:])
            with self.assertRaises(ValueError, msg=f'{col} 空值应被拒绝'):
                ui.read_transactions(broken)

    def test_missing_value_text_tokens_rejected(self):
        """显式写成 nan / NA 的单元格同样拒绝。"""
        for token in ('nan', 'NaN', 'NA', 'null'):
            raw = self.df[features.FEATURE_COLS].to_csv(index=False).encode().splitlines(keepends=True)
            header = raw[0].decode().strip().split(',')
            row = raw[1].decode().strip().split(',')
            row[header.index('V2')] = token
            broken = b''.join([raw[0], (','.join(row) + '\n').encode()] + raw[2:])
            with self.assertRaises(ValueError, msg=f'{token} 应被拒绝'):
                ui.read_transactions(broken)

    def test_column_count_mismatch_rejected(self):
        """29 列表头配 30 个值时 pandas 会把多余值并进 Amount（"29"→"999"），必须逐行拒绝。"""
        base = self.df[features.FEATURE_COLS]
        header = ','.join(base.columns)
        body = '\n'.join(','.join(str(v) for v in r) for r in base.values)
        for extra in (',999', ):
            raw = (header + '\n' + body.splitlines()[0] + extra + '\n').encode()
            with self.assertRaises(ValueError) as cm:
                ui.read_transactions(raw)
            self.assertIn('第 [2] 行', str(cm.exception))
            self.assertIn('30 列', str(cm.exception))
        short = (header + '\n' + ','.join(body.splitlines()[0].split(',')[:-1]) + '\n').encode()
        with self.assertRaises(ValueError) as cm:
            ui.read_transactions(short)
        self.assertIn('28 列', str(cm.exception))
        header_only = (header + '\n').encode()
        with self.assertRaises(ValueError):
            ui.read_transactions(header_only)

    def test_quoted_fields_still_valid(self):
        base = self.df[features.FEATURE_COLS]
        vals = ['0.1'] * len(base.columns)
        vals[0], vals[-1] = '"1.5"', '"29.99"'
        raw = ','.join(base.columns) + '\n' + ','.join(vals) + '\n'
        parsed = ui.read_transactions(raw.encode())
        self.assertEqual(len(parsed), 1)
        self.assertAlmostEqual(float(parsed['Amount'].iloc[0]), 29.99)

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
            self.assertNotIn("20261107_bad_run", [p.name for p in done])


class DemoWindow(unittest.TestCase):
    """The demo the headline button runs must show alerts and real metrics."""

    def test_demo_window_drives_recommended_model(self):
        df = ui.demo_transactions(config.DATA_PATH, config.VAL_TIME_MAX)
        self.assertEqual(len(df), 3000)
        # CSV line numbers must be the file lines, not chunk-local positions.
        self.assertEqual(df['_source_row'].tolist(), list(range(df['_source_row'].iloc[0], df['_source_row'].iloc[0] + len(df))))
        with open(config.DATA_PATH, 'rb') as fh:
            line = df['_source_row'].iloc[0]
            for _ in range(line - 1):
                fh.readline()
            first = fh.readline().decode().split(',')
        self.assertAlmostEqual(float(first[0]), float(df["Time"].iloc[0]))
        pkg = predict.load_model(str(Path(config.MODELS_DIR) / 'pca_v_seed42.joblib'))
        result = ui.threshold_result(ui.score_in_batches(df, pkg), pkg['threshold'])
        self.assertGreater(int(result.is_suspicious.sum()), 0)
        self.assertGreater(int(pd.to_numeric(result['Class']).sum()), 0)


class ReviewState(unittest.TestCase):
    def test_review_set_clear_and_export(self):
        df = ui.demo_transactions(config.DATA_PATH, config.VAL_TIME_MAX, 20)
        pkg = predict.load_model(str(Path(config.MODELS_DIR) / 'pca_v_seed42.joblib'))
        base = ui.threshold_result(ui.score_in_batches(df, pkg), pkg['threshold'])
        result = ui.set_review(base, [], '')
        self.assertEqual(ui.review_counts(result)['未复核'], len(df))
        rows = [int(result['_source_row'].iloc[0]), int(result['_source_row'].iloc[2])]
        marked = ui.set_review(result, rows, '误报', '客户确认正常')
        self.assertEqual(ui.review_counts(marked)['误报'], 2)
        self.assertEqual(ui.review_counts(result)['误报'], 0)  # 原对象不被修改
        cleared = ui.set_review(marked, rows[:1], '')
        self.assertEqual(ui.review_counts(cleared)['误报'], 1)
        exported = pd.read_csv(io.BytesIO(ui.export_bytes(marked, 'run', 'in', 'model')))
        self.assertEqual(exported['review_status'].value_counts().get('误报'), 2)
        self.assertEqual(exported.input_row.tolist(), df['_source_row'].tolist())


class GuidedFlow(unittest.TestCase):
    def test_workbench_navigation(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'), default_timeout=90).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['page'], '工作台')
        at.button(key='nav_交易检测').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['page'], '交易检测')
        at.button(key='nav_工作台').run().run()
        self.assertFalse(at.exception)


class UploadModeSwitch(unittest.TestCase):
    """上传 1 行 -> 切演示 -> 切回上传（同一文件）-> 检测的必须是那 1 行。

    复现自评审：只比较"上次解析过的摘要"时，切回上传模式会把 3,000 笔演示样本当成
    用户的 1 行 CSV 去检测。这里把完整操作顺序固化成回归用例。
    """

    def _single_row(self):
        df = ui.demo_transactions(config.DATA_PATH, config.VAL_TIME_MAX, 1)
        return df[features.FEATURE_COLS].to_csv(index=False).encode()

    def _open_detect_upload(self, at, raw, name='mine.csv'):
        at.button(key='nav_交易检测').click().run()
        at.radio(key='source_mode').set_value('上传 CSV').run()
        at.file_uploader(key='transaction_file').set_value((name, raw, 'text/csv')).run()
        self.assertFalse(at.exception)

    def test_switch_back_to_upload_never_detects_demo(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=120).run()
        raw = self._single_row()
        self._open_detect_upload(at, raw)
        self.assertEqual(len(at.session_state['dataset']), 1)
        self.assertEqual(at.session_state['source_name'], 'mine.csv')
        at.radio(key='source_mode').set_value('使用演示数据').run()
        self.assertEqual(len(at.session_state['dataset']), 3000)
        at.radio(key='source_mode').set_value('上传 CSV').run()
        self.assertFalse(at.exception)
        # 切回上传后、重新上传之前，待检测数据不能是演示样本
        self.assertIsNone(at.session_state['dataset'])
        at.file_uploader(key='transaction_file').set_value(('mine.csv', raw, 'text/csv')).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state['dataset']), 1)
        at.button(key='run_detect').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state['result']), 1)
        self.assertEqual(at.session_state['result_meta']['source_name'], 'mine.csv')

    def test_stale_snapshot_from_demo_overwritten_by_same_file(self):
        """即使待检测快照被演示样本覆盖，只要传入的还是这个文件，就必须重新解析。"""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=120).run()
        raw = self._single_row()
        self._open_detect_upload(at, raw)
        self.assertEqual(len(at.session_state['dataset']), 1)
        # 模拟"上传 -> 演示 -> 回上传"过程中控件仍持有文件的状态：快照被演示样本覆盖
        at.radio(key='source_mode').set_value('使用演示数据').run()
        self.assertEqual(len(at.session_state['dataset']), 3000)
        at.radio(key='source_mode').set_value('上传 CSV').run()
        at.session_state['dataset'], at.session_state['input_digest'] = None, None
        at.session_state['source_name'] = None
        at.file_uploader(key='transaction_file').set_value(('mine.csv', raw, 'text/csv')).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state['dataset']), 1)


class EndToEndFlow(unittest.TestCase):
    def test_demo_queue_threshold_and_model_switch(self):
        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'), default_timeout=120).run()
        self.assertFalse(at.exception)
        next(b for b in at.button if b.label == '载入示例并检测').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['page'], '复核队列')
        meta = at.session_state['result_meta']
        result = at.session_state['result']
        self.assertEqual(float(result.threshold.iloc[0]), meta['default_threshold'])
        self.assertGreater(int(result.is_suspicious.sum()), 0)
        self.assertEqual(ui.review_counts(result)['未复核'], len(result))
        # 改阈值不重新评分，也不丢复核标记
        at.session_state['result'] = ui.set_review(result, [int(result['_source_row'].iloc[0])], '已确认')
        with patch('ui_logic.score_in_batches', side_effect=AssertionError('Unexpected rescore')):
            at.number_input[0].set_value(1e9)
            next(b for b in at.button if b.label == '应用').click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.session_state['result'].is_suspicious.any())
            self.assertEqual(ui.review_counts(at.session_state['result'])['已确认'], 1)
            next(b for b in at.button if b.label == '恢复默认').click().run()
            self.assertFalse(at.exception)
        self.assertEqual(float(at.session_state['result'].threshold.iloc[0]), meta['default_threshold'])
        at.button(key='nav_交易检测').click().run()
        self.assertFalse(at.exception)
        at.selectbox(key='model_choice').set_value('lr_seed42.joblib').run()
        self.assertIsNone(at.session_state['result'])
        at.button(key='run_detect').click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state['result_meta']['kind'], 'lr')


if __name__ == '__main__':
    unittest.main(verbosity=2)
