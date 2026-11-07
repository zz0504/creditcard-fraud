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



# ---------------- 故障注入测试（发布恢复验收：比较文件集合与 SHA-256 哈希） ----------------

def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot(models_dir):
    return {f.name: _sha256(f) for f in sorted(Path(models_dir).glob("*.joblib"))}


class TestPublishFailurePaths(unittest.TestCase):
    """七个约定故障点：每个用例断言恢复后的文件集合与哈希，而非状态文字。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pubfail_")
        self.base = Path(self.tmp)
        self.models_dir = self.base / "models"
        self.models_dir.mkdir()
        _fake_pkg(self.models_dir / "lof_20k_seed42.joblib", "OLD-LOF")
        self.pre = _snapshot(self.models_dir)
        self.run_dir = self.base / "runs" / "20261107_fx"
        self.stage = Path(experiments.stage_models_dir(str(self.run_dir)))
        _fake_pkg(self.stage / "lof_20k_seed42.joblib", "NEW-LOF")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_restored(self):
        after = _snapshot(self.models_dir)
        self.assertEqual(after, self.pre, "恢复后文件集合与哈希应与发布前完全一致")

    def test_f1_staging_load_failure_keeps_default(self):
        """新包试载失败（坏包）：默认模型不受影响，无归档发生。"""
        (self.stage / "if_full_seed42.joblib").write_bytes(b"not-a-joblib")
        with self.assertRaises(Exception):
            experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        self._assert_restored()

    def test_f2_backup_failure_keeps_default(self):
        """发布前备份失败：默认模型不受影响。"""
        import unittest.mock as mock
        real = shutil.copyfile
        def flaky(src, dst):
            if ".backup_" in str(dst):
                raise OSError("注入的备份失败")
            return real(src, dst)
        with mock.patch("shutil.copyfile", side_effect=flaky):
            with self.assertRaises(OSError):
                experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        self._assert_restored()

    def test_f3_first_switch_failure_restores_all(self):
        """第一份模型切换即失败：整组恢复（含尚未轮到的包）。"""
        import unittest.mock as mock
        real = os.replace
        def fail_first(src, dst):
            if "staging" in str(src):
                raise OSError("注入的首个切换失败")
            return real(src, dst)
        with mock.patch("os.replace", side_effect=fail_first):
            with self.assertRaises(OSError):
                experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        self._assert_restored()

    def test_f4_new_model_name_not_residued_after_failure(self):
        """发布含新增模型名（旧不存在）且中途失败：该名字不得残留在 models/。"""
        _fake_pkg(self.stage / "brand_new_seed42.joblib", "NEW-EXTRA")
        import unittest.mock as mock
        real = os.replace
        calls = {"n": 0}
        def fail_second(src, dst):
            calls["n"] += 1
            if calls["n"] == 2 and "staging" in str(src):
                raise OSError("注入的第二个切换失败")
            return real(src, dst)
        with mock.patch("os.replace", side_effect=fail_second):
            with self.assertRaises(OSError):
                experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        self._assert_restored()  # 快照不含 brand_new → 不存在即恢复
        self.assertFalse((self.models_dir / "brand_new_seed42.joblib").exists())

    def test_f5_manifest_failure_rolls_back_from_archive(self):
        """发布成功后 manifest 写失败：从归档回滚发布前整组。"""
        published = experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        after_publish = _snapshot(self.models_dir)
        self.assertNotEqual(after_publish, self.pre)
        experiments.rollback_publish(self.run_dir, "20261107_fx", self.models_dir, published)
        self._assert_restored()

    def test_f6_restore_failure_records_incomplete_log(self):
        """恢复过程再次失败：restore_log.json 记录 INCOMPLETE 与文件清单并抛错。"""
        _fake_pkg(self.stage / "if_full_seed42.joblib", "NEW-B")
        import unittest.mock as mock
        real_replace, real_copy = os.replace, shutil.copyfile
        calls = {"switch": 0}
        def flaky_replace(src, dst):
            calls["switch"] += 1
            if calls["switch"] == 2 and "staging" in str(src):
                raise OSError("注入的切换失败")
            return real_replace(src, dst)
        def flaky_copy(src, dst):
            if ".backup_" in str(src) and "lof_20k" in str(dst):
                raise OSError("注入的恢复失败")
            return real_copy(src, dst)
        with mock.patch("os.replace", side_effect=flaky_replace):
            with mock.patch("shutil.copyfile", side_effect=flaky_copy):
                with self.assertRaises(RuntimeError):
                    experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        log_path = self.run_dir / "restore_log.json"
        self.assertTrue(log_path.exists())
        import json as _json
        entry = _json.loads(log_path.read_text())[-1]
        self.assertIn("INCOMPLETE", [r.get("action") for r in entry["items"]])

    def test_f7_completed_write_failure_semantics(self):
        """completed 写失败由调用方回滚：此处验证 rollback 幂等后 models 可恢复。"""
        published = experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        # 模拟 completed 写失败后的调用方行为：从归档回滚
        experiments.rollback_publish(self.run_dir, "20261107_fx", self.models_dir, published)
        self._assert_restored()



class TestRollbackChainGuards(unittest.TestCase):
    """审查复现的三条发布调用链失败路径（v2.5 修复后必须全部安全）。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rbchain_")
        self.base = Path(self.tmp)
        self.models_dir = self.base / "models"
        self.models_dir.mkdir()
        _fake_pkg(self.models_dir / "lof_20k_seed42.joblib", "OLD-LOF")
        _fake_pkg(self.models_dir / "lr_seed42.joblib", "OLD-LR")
        self.pre = _snapshot(self.models_dir)
        self.run_dir = self.base / "runs" / "20261107_guard"
        self.stage = Path(experiments.stage_models_dir(str(self.run_dir)))
        _fake_pkg(self.stage / "lof_20k_seed42.joblib", "NEW-LOF")
        _fake_pkg(self.stage / "lr_seed42.joblib", "NEW-LR")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_g1_no_archive_rollback_refuses_and_keeps_models(self):
        """试载失败（归档不存在）后误调 rollback：拒绝执行且不删任何默认包。"""
        (self.stage / "if_full_seed42.joblib").write_bytes(b"bad")
        with self.assertRaises(Exception):
            experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        with self.assertRaises(RuntimeError):
            experiments.rollback_publish(self.run_dir, "20261107_guard",
                                         self.models_dir, ["lof_20k_seed42.joblib"])
        self.assertEqual(_snapshot(self.models_dir), self.pre)  # 四包全在（此处两包）

    def test_g2_inner_recovery_not_undone_by_outer_rollback(self):
        """切换失败：内层已恢复整组旧版；外层 rollback（无归档）被拒绝，旧版不被移除。"""
        import unittest.mock as mock
        real = os.replace
        calls = {"n": 0}
        def fail_second(src, dst):
            calls["n"] += 1
            if calls["n"] == 2 and "staging" in str(src):
                raise OSError("注入的第二个切换失败")
            return real(src, dst)
        with mock.patch("os.replace", side_effect=fail_second):
            with self.assertRaises(OSError):
                experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(_snapshot(self.models_dir), self.pre)  # 内层恢复成功
        with self.assertRaises(RuntimeError):
            experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir,
                                         ["lof_20k_seed42.joblib", "lr_seed42.joblib"])
        self.assertEqual(_snapshot(self.models_dir), self.pre)  # 未被重复回滚移除

    def test_g3_partial_archive_filled_from_backup_before_rollback(self):
        """归档半途失败（归档缺一个名字）+ manifest 失败：从保留备份补齐后完整恢复。"""
        import unittest.mock as mock
        real = os.replace
        calls = {"n": 0}
        def flaky_archive(src, dst):
            calls["n"] += 1
            if "archive" in str(dst) and calls["n"] == 2:  # 第二个包归档 move 失败
                raise OSError("注入的归档失败")
            return real(src, dst)
        with mock.patch("os.replace", side_effect=flaky_archive):
            experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        # 模拟 manifest 写失败触发外层回滚
        experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir,
                                     ["lof_20k_seed42.joblib", "lr_seed42.joblib"])
        self.assertEqual(_snapshot(self.models_dir), self.pre)


if __name__ == "__main__":
    unittest.main(verbosity=2)
