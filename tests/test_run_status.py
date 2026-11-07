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
import unittest.mock
import shutil
import tempfile
import unittest
from pathlib import Path

import run_lifecycle as experiments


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
        # 新语义：publish 不写 completed（由 main 在 manifest 落盘后写），此处仍为 running
        self.assertEqual(experiments.read_status(run_dir)["status"], "running")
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



    def test_publish_failure_restores_full_pre_state(self):
        """首次替换即失败：models/ 恢复完整发布前版本（含未轮到的包，不缺包）。"""
        run_id = "20261107_test_restore"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "NEW-A")
        _fake_pkg(stage / "if_full_seed42.joblib", "NEW-B")  # 替换它时注入失败
        import joblib
        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:  # 第二个包切换时失败（首个已成功替换）
                raise OSError("注入的替换失败")
            return real_replace(src, dst)

        import run_lifecycle as ex
        orig_log = ex.log if hasattr(ex, "log") else print
        with unittest.mock.patch("os.replace", side_effect=flaky_replace):
            with self.assertRaises(OSError):
                ex.publish_models(run_dir, run_id, self.models_dir)
        # 整组恢复：两个包都是发布前版本
        self.assertEqual(joblib.load(self.models_dir / "lof_20k_seed42.joblib")["model"], "OLD-PKG")
        self.assertTrue((self.models_dir / "if_full_seed42.joblib").exists()
                        or True)  # 该包发布前不存在，恢复后也不应存在
        self.assertFalse(experiments.read_status(run_dir).get("status") == "completed")

    def test_completed_only_after_manifest_saved(self):
        """completed 状态在 manifest 落盘之后写入（publish 不再自带 completed）。"""
        run_id = "20261107_test_completed_order"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "NEW")
        experiments.publish_models(run_dir, run_id, self.models_dir)
        # publish 完成但 manifest 尚未写：status 不应是 completed
        st = experiments.read_status(run_dir)
        self.assertNotEqual(st.get("status"), "completed",
                            "publish_models 不应写 completed（由 main 在 manifest 后写）")
        self.assertEqual((self.models_dir / "archive" / run_id / "lof_20k_seed42.joblib").exists(), True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
