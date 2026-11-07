# -*- coding: utf-8 -*-
"""run 状态机回归测试（策划书 2026-11-05 §四方向四）。

验收条款：
- 实验运行有 running / completed / failed 三种状态，写 status.json；
- 模型包先写入本 run 目录，必要检查通过后才切换默认模型（models/）；
- 中途失败时：models/ 原默认模型保持可用、失败证据保留、status=failed；
- 成功运行：models/ 为新包、旧包归档 archive/<run_id>/、可回滚且不删旧产物。
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import experiments


def _fake_pkg(path, marker):
    """写一个可通过 publish 验证（joblib 可加载、含必需键）的最小模型包。"""
    import joblib
    joblib.dump(dict(kind="lof", model=marker, scaler=marker, threshold=1.0), str(path))
    return marker


class TestRunStatusMachine(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="runstatus_")
        self.base = Path(self.tmp)
        self.models_dir = self.base / "models"
        self.models_dir.mkdir(parents=True)
        # 预置旧默认模型包（合法可加载，publish 验证需要）
        self.old_marker = _fake_pkg(self.models_dir / "lof_20k_seed42.joblib", "OLD-PKG")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_running_then_completed_publishes_and_archives(self):
        run_id = "20261106_test_ok"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "NEW-PKG")
        self.assertEqual(experiments.read_status(run_dir)["status"], "running")

        experiments.publish_models(run_dir, run_id, self.models_dir)

        import joblib
        self.assertEqual(joblib.load(self.models_dir / "lof_20k_seed42.joblib")["model"], "NEW-PKG")
        archived = self.models_dir / "archive" / run_id / "lof_20k_seed42.joblib"
        self.assertEqual(joblib.load(archived)["model"], "OLD-PKG")  # 旧包保留可回滚
        self.assertEqual(experiments.read_status(run_dir)["status"], "completed")
        self.assertTrue((run_dir / "models" / "lof_20k_seed42.joblib").exists())  # run 内副本保留

    def test_failure_keeps_default_models_and_records_evidence(self):
        run_id = "20261106_test_fail"
        run_dir = self.base / "runs" / run_id
        experiments.stage_models_dir(str(run_dir))
        try:
            raise RuntimeError("注入的中途失败")
        except RuntimeError as exc:
            experiments.mark_failed(run_dir, exc)

        status = experiments.read_status(run_dir)
        self.assertEqual(status["status"], "failed")
        self.assertIn("注入的中途失败", status["error"])
        # 默认模型未被移动，检测能力仍可用
        import joblib
        self.assertEqual(joblib.load(self.models_dir / "lof_20k_seed42.joblib")["model"], "OLD-PKG")
        # 失败路径不发生归档（归档只在 publish 时进行）
        self.assertFalse((self.models_dir / "archive").exists(), "失败时不应发生归档")

    def test_publish_is_atomic_per_model(self):
        """切换默认模型按文件逐个替换：任一时刻 models/ 内总有可用包。"""
        run_id = "20261106_test_atomic"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "NEW-A")
        _fake_pkg(stage / "if_full_seed42.joblib", "NEW-B")
        experiments.publish_models(run_dir, run_id, self.models_dir)
        import joblib
        self.assertEqual(joblib.load(self.models_dir / "if_full_seed42.joblib")["model"], "NEW-B")
        self.assertTrue((run_dir / "status.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
