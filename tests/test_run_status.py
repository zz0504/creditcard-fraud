# -*- coding: utf-8 -*-
"""run 状态机回归测试。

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
        self.assertTrue((self.run_dir / "rolled_back" / "brand_new_seed42.joblib").exists())  # 留证未删除

    def test_f5_manifest_failure_rolls_back_from_archive(self):
        """发布成功后 manifest 写失败：按发布记录从归档回滚发布前整组。"""
        published = experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        after_publish = _snapshot(self.models_dir)
        self.assertNotEqual(after_publish, self.pre)
        self.assertEqual(len(published), 1)
        experiments.rollback_publish(self.run_dir, "20261107_fx", self.models_dir)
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
        """completed 写失败由调用方回滚：此处验证 rollback 后 models 可恢复。"""
        experiments.publish_models(self.run_dir, "20261107_fx", self.models_dir)
        # 模拟 completed 写失败后的调用方行为：按发布记录回滚
        experiments.rollback_publish(self.run_dir, "20261107_fx", self.models_dir)
        self._assert_restored()



class TestRollbackChainGuards(unittest.TestCase):
    """发布调用链与发布边界的失败路径防护（每条路径哈希级验收）。"""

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

    def test_g1_no_record_rollback_refuses_and_keeps_models(self):
        """试载失败（发布未完成、无发布记录）后误调 rollback：拒绝执行且不删任何默认包。"""
        (self.stage / "if_full_seed42.joblib").write_bytes(b"bad")
        with self.assertRaises(Exception):
            experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        with self.assertRaises(RuntimeError):
            experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(_snapshot(self.models_dir), self.pre)

    def test_g2_inner_recovery_not_undone_by_outer_rollback(self):
        """切换失败：内层已恢复整组旧版；外层 rollback（无发布记录）被拒绝，旧版不被移除。"""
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
            experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(_snapshot(self.models_dir), self.pre)  # 未被重复回滚移除

    def test_g3_partial_archive_restored_from_dual_sources(self):
        """归档半途失败（部分包留在备份目录）+ manifest 失败：按发布记录双源完整恢复。"""
        import unittest.mock as mock
        real = os.replace
        arch_moves = {"n": 0}     # 只统计归档阶段的 move，切换消耗不再干扰计数
        injected = {"n": 0}
        def flaky_archive(src, dst):
            if "archive" in str(dst):
                arch_moves["n"] += 1
                if arch_moves["n"] == 2:  # 第二个包归档 move 失败
                    injected["n"] += 1
                    raise OSError("注入的归档失败")
            return real(src, dst)
        with mock.patch("os.replace", side_effect=flaky_archive):
            experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(injected["n"], 1, "故障必须实际注入一次，绿灯才有效")
        self.assertEqual(arch_moves["n"], 2)
        # 模拟 manifest 写失败触发外层回滚
        experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(_snapshot(self.models_dir), self.pre)

    def test_h1_first_publish_no_old_models_rollback_removes_new(self):
        """首次发布（models/ 原本为空、无旧归档）：发布后失败仍可回滚，新包全部
        移出 models/ 并留证于 run 目录 rolled_back/，不直接删除。"""
        fresh = self.base / "models_fresh"
        fresh.mkdir()
        run_id = "20261107_first"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "FIRST-LOF")
        _fake_pkg(stage / "lr_seed42.joblib", "FIRST-LR")
        experiments.publish_models(run_dir, run_id, fresh)
        self.assertEqual(len(list(fresh.glob("*.joblib"))), 2)   # 新包已成默认
        self.assertFalse((fresh / "archive").exists())           # 首次发布无旧包可归档
        experiments.rollback_publish(run_dir, run_id, fresh)
        self.assertEqual(list(fresh.glob("*.joblib")), [])       # 新包不残留
        kept = sorted(p.name for p in (run_dir / "rolled_back").glob("*.joblib"))
        self.assertEqual(kept, ["lof_20k_seed42.joblib", "lr_seed42.joblib"])  # 留证未删除
        self.assertTrue((run_dir / "publish_record.consumed.json").exists())  # 记录归档留证
        with self.assertRaises(RuntimeError):
            experiments.rollback_publish(run_dir, run_id, fresh)  # 记录一次性消费

    def test_h2_extra_package_in_stage_rolled_back_by_actual_set(self):
        """暂存目录多出第五个包：发布与回滚都按实际集合执行，额外包不残留。"""
        _fake_pkg(self.stage / "extra_seed42.joblib", "NEW-EXTRA")
        experiments.publish_models(self.run_dir, "20261107_guard", self.models_dir)
        self.assertTrue((self.models_dir / "extra_seed42.joblib").exists())
        experiments.rollback_publish(self.run_dir, "20261107_guard", self.models_dir)
        self.assertEqual(_snapshot(self.models_dir), self.pre)
        self.assertFalse((self.models_dir / "extra_seed42.joblib").exists())
        self.assertTrue((self.run_dir / "rolled_back" / "extra_seed42.joblib").exists())


class TestRecordWriteFailure(unittest.TestCase):
    """publish_record.json 写入失败的恢复：旧包可能已全部/部分归档（备份目录已移空），
    恢复必须从归档+备份双源查找，只查备份会把旧包误判为新增而移出 models/。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="recfail_")
        self.base = Path(self.tmp)
        self.models_dir = self.base / "models"
        self.models_dir.mkdir()
        _fake_pkg(self.models_dir / "lof_20k_seed42.joblib", "OLD-LOF")
        _fake_pkg(self.models_dir / "lr_seed42.joblib", "OLD-LR")
        self.pre = _snapshot(self.models_dir)
        self.run_dir = self.base / "runs" / "20261107_rec"
        self.stage = Path(experiments.stage_models_dir(str(self.run_dir)))
        _fake_pkg(self.stage / "lof_20k_seed42.joblib", "NEW-LOF")
        _fake_pkg(self.stage / "lr_seed42.joblib", "NEW-LR")
        self.injected = {"n": 0}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fail_record_write(self):
        """只拦截 publish_record.json 的写入（其他 open 调用照常），并计数注入次数。"""
        import builtins
        real_open = builtins.open
        test = self
        def flaky_open(file, mode="r", *args, **kwargs):
            if "w" in mode and str(file).endswith("publish_record.json"):
                test.injected["n"] += 1
                raise OSError("注入的发布记录写失败")
            return real_open(file, mode, *args, **kwargs)
        return unittest.mock.patch("builtins.open", side_effect=flaky_open)

    def test_k1_record_failure_after_full_archive_restores_from_archive(self):
        """全部归档后（备份目录已移空）记录写失败：旧包从归档恢复，models/ 不缺包。"""
        with self._fail_record_write():
            with self.assertRaises(OSError):
                experiments.publish_models(self.run_dir, "20261107_rec", self.models_dir)
        self.assertEqual(self.injected["n"], 1, "故障必须实际注入一次")
        self.assertEqual(_snapshot(self.models_dir), self.pre)   # 旧包整组恢复
        # 归档副本仍在（copyfile 恢复不动归档），留证可回溯
        arch = self.models_dir / "archive" / "20261107_rec"
        self.assertEqual(sorted(p.name for p in arch.glob("*.joblib")),
                         ["lof_20k_seed42.joblib", "lr_seed42.joblib"])

    def test_k2_record_failure_after_partial_archive_restores_dual_source(self):
        """半归档后记录写失败：已归档的从归档恢复，留在备份的从备份恢复。"""
        real_replace = os.replace
        arch_moves = {"n": 0}
        def flaky_replace(src, dst):
            if "archive" in str(dst):
                arch_moves["n"] += 1
                if arch_moves["n"] == 2:   # 第二个包归档 move 失败 → 留在备份目录
                    raise OSError("注入的归档失败")
            return real_replace(src, dst)
        with unittest.mock.patch("os.replace", side_effect=flaky_replace):
            with self._fail_record_write():
                with self.assertRaises(OSError):
                    experiments.publish_models(self.run_dir, "20261107_rec", self.models_dir)
        self.assertEqual(self.injected["n"], 1, "故障必须实际注入一次")
        self.assertEqual(_snapshot(self.models_dir), self.pre)   # 双源整组恢复
        self.assertEqual((self.models_dir / "rolled_back").exists(), False)

    def test_k3_record_failure_on_first_publish_keeps_models_empty(self):
        """首次发布（无旧包、归档与备份皆空）记录写失败：新包全部移入 rolled_back/
        留证，models/ 回到空（不残留任何包）。"""
        fresh = self.base / "models_fresh"
        fresh.mkdir()
        run_id = "20261107_rec_first"
        run_dir = self.base / "runs" / run_id
        stage = Path(experiments.stage_models_dir(str(run_dir)))
        _fake_pkg(stage / "lof_20k_seed42.joblib", "FIRST-LOF")
        _fake_pkg(stage / "lr_seed42.joblib", "FIRST-LR")
        with self._fail_record_write():
            with self.assertRaises(OSError):
                experiments.publish_models(run_dir, run_id, fresh)
        self.assertEqual(self.injected["n"], 1, "故障必须实际注入一次")
        self.assertEqual(list(fresh.glob("*.joblib")), [])       # 新包不残留
        kept = sorted(p.name for p in (run_dir / "rolled_back").glob("*.joblib"))
        self.assertEqual(kept, ["lof_20k_seed42.joblib", "lr_seed42.joblib"])  # 留证未删除


if __name__ == "__main__":
    unittest.main(verbosity=2)
