# -*- coding: utf-8 -*-
"""运行生命周期：状态记录、模型暂存、发布与回滚。

发布语义（异常恢复，非原子发布）：
- 发布 = 暂存验证 → 备份当前整组（复制）→ 逐文件切换 → 归档备份 → 调用方写
  manifest → 标记 completed。切换是逐文件 os.replace：切换进行期间，并发读取
  models/ 可能短暂看到新旧混合版本；本模块提供的是失败后的恢复能力，不提供
  原子整组切换。
- 任一环节失败，models/ 恢复到发布前的整组状态：旧版存在的文件恢复旧版内容；
  发布前不存在的文件名被删除（回到"不存在"状态）。
- 恢复本身再失败时，把未恢复清单写入 run 目录 restore_log.json 并抛错，
  绝不报告"已恢复"。
- completed 仅在调用方（experiments.main）落盘 manifest 成功后写入；
  completed 写入失败同样触发回滚，保持状态与默认模型一致。
"""

import json
import os
import shutil
import time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------- 运行状态 ----------------

def read_status(run_dir) -> dict:
    path = os.path.join(run_dir, "status.json")
    if not os.path.exists(path):
        return {"status": "unknown"}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_status(run_dir, status: str, error: str | None = None):
    os.makedirs(run_dir, exist_ok=True)
    payload = {"status": status, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if error:
        payload["error"] = str(error)[:2000]
    with open(os.path.join(run_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def stage_models_dir(run_dir) -> str:
    """本 run 的模型暂存目录；同时把 run 状态置为 running。"""
    path = os.path.join(run_dir, "models")
    os.makedirs(path, exist_ok=True)
    _write_status(run_dir, "running")
    return path


def mark_failed(run_dir, exc: Exception):
    _write_status(run_dir, "failed", error=exc)
    log(f"实验失败（status=failed，默认模型未受影响）：{exc}")


# ---------------- 恢复记录 ----------------

def _write_restore_log(run_dir, records: list[dict], trigger: str):
    """回滚事件留证：每个文件的目标动作、来源与结果，供事后核验。"""
    path = os.path.join(run_dir, "restore_log.json")
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "trigger": trigger, "items": records}
    history = []
    if os.path.exists(path):
        try:
            history = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            history = []
    history.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def restore_pre_publish_state(run_dir, run_id: str, models_dir: str, names: list[str],
                              source: str, trigger: str):
    """把 models/ 恢复到发布前状态。

    source 为旧版来源目录（备份目录或归档目录）。规则：
    - source 中存在的文件名 → 复制回 models/（覆盖已切换的新包）；
    - source 中不存在的文件名 → 该名字发布前不存在，删除 models/ 中的同名文件。
    恢复失败的文件记入 restore_log.json 的 failed 列表并最终抛错。
    """
    records, failures = [], []
    for fname in names:
        src = os.path.join(source, fname)
        dst = os.path.join(models_dir, fname)
        try:
            if os.path.exists(src):
                shutil.copyfile(src, dst)
                records.append(dict(file=fname, action="restored", source=source))
            elif os.path.exists(dst):
                os.remove(dst)
                records.append(dict(file=fname, action="removed_new_file"))
            else:
                records.append(dict(file=fname, action="noop"))
        except OSError as exc:
            failures.append(dict(file=fname, error=str(exc)))
            records.append(dict(file=fname, action="failed", error=str(exc)))
    entry_failed = bool(failures)
    if entry_failed:
        records.append(dict(action="INCOMPLETE", failed_files=[f["file"] for f in failures]))
    _write_restore_log(run_dir, records, trigger)
    if entry_failed:
        raise RuntimeError(f"恢复未完成，以下文件未能恢复：{[f['file'] for f in failures]}，"
                           f"详见 {os.path.join(run_dir, 'restore_log.json')}")


# ---------------- 发布 ----------------

def _validate_package(path: str):
    """发布前逐包验证：可加载且含推理必需字段，坏包在此中止而不进 models/。"""
    import joblib
    pkg = joblib.load(path)
    missing = {"kind", "model", "scaler", "threshold"} - set(pkg)
    if missing:
        raise RuntimeError(f"暂存包 {os.path.basename(path)} 缺少必需字段 {missing}，中止发布")


def publish_models(run_dir, run_id: str, models_dir: str) -> list[str]:
    """整组发布暂存包为默认模型；返回包名列表。

    步骤：暂存复制并验证 → 备份当前整组（复制，不移动）→ 逐个切换 →
    备份移入 archive/<run_id>/。切换阶段任一失败即整组恢复发布前状态
    （含"发布前不存在的名字回到不存在"）；归档失败只告警并保留备份目录，
    发布结果不受影响。
    """
    stage = os.path.join(run_dir, "models")
    names = sorted(os.listdir(stage))
    tmp_dir = os.path.join(models_dir, f".staging_{run_id}")
    bak_dir = os.path.join(models_dir, f".backup_{run_id}")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(bak_dir, exist_ok=True)
    try:
        for fname in names:  # 暂存 + 验证
            dst = os.path.join(tmp_dir, fname)
            shutil.copyfile(os.path.join(stage, fname), dst)
            _validate_package(dst)
        for fname in names:  # 备份发布前整组
            if os.path.exists(os.path.join(models_dir, fname)):
                shutil.copyfile(os.path.join(models_dir, fname), os.path.join(bak_dir, fname))
        try:
            for fname in names:  # 逐个切换
                os.replace(os.path.join(tmp_dir, fname), os.path.join(models_dir, fname))
        except Exception:
            log(f"发布中途失败：恢复发布前整组版本（{len(names)} 个包）…")
            restore_pre_publish_state(run_dir, run_id, models_dir, names, bak_dir,
                                      trigger="switch_failed")
            raise
        log(f"检查通过：新模型包整组切换为默认（{len(names)} 个，run 内副本保留于 {stage}）")
        archive_dir = os.path.join(models_dir, "archive", run_id)
        try:
            has_old = any(os.path.exists(os.path.join(bak_dir, f)) for f in names)
            if has_old:
                os.makedirs(archive_dir, exist_ok=True)
                for fname in names:
                    if os.path.exists(os.path.join(bak_dir, fname)):
                        os.replace(os.path.join(bak_dir, fname), os.path.join(archive_dir, fname))
                log(f"发布前模型包已归档 → {archive_dir}")
        except OSError as exc:  # 旧版副本不丢失即可，发布本身已完成
            log(f"警告：归档失败（{exc}），发布前版本保留于 {bak_dir}，请手动归档")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.isdir(bak_dir) and not os.listdir(bak_dir):
            shutil.rmtree(bak_dir, ignore_errors=True)
    return names


def rollback_publish(run_dir, run_id: str, models_dir: str, names: list[str]):
    """发布成功后、manifest/completed 落盘前失败时，从归档恢复发布前整组。

    仅当归档目录存在（即本次发布已成功切换并归档）才执行；归档不存在
    说明发布从未完成——此时 models/ 的状态由 publish_models 自身负责，
    本函数拒绝执行任何删除，避免把"没有备份"误判为"发布前没有该模型"。
    """
    archive_dir = os.path.join(models_dir, "archive", run_id)
    if not os.path.isdir(archive_dir):
        raise RuntimeError(f"归档 {archive_dir} 不存在：发布未完成，不可回滚（models/ 由 "
                           "publish_models 的内部恢复负责，请勿在外层对发布失败重复回滚）")
    # 归档半途失败的场景：publish_models 会保留 .backup_<run_id> 目录；
    # 回滚前先把归档缺失的名字从备份补齐，避免把"归档缺文件"误判为
    # "发布前不存在该模型"而删除。
    bak_dir = os.path.join(models_dir, f".backup_{run_id}")
    for fname in names:
        if (not os.path.exists(os.path.join(archive_dir, fname))
                and os.path.exists(os.path.join(bak_dir, fname))):
            shutil.copyfile(os.path.join(bak_dir, fname), os.path.join(archive_dir, fname))
            log(f"归档缺失 {fname}，已从保留的备份目录补齐")
    log(f"发布后失败：从 {archive_dir} 回滚发布前整组版本…")
    restore_pre_publish_state(run_dir, run_id, models_dir, names, archive_dir,
                              trigger="post_publish_failed")


def mark_completed(run_dir):
    """公开接口：completed 状态写入（供 experiments 调用，不跨模块用私有函数）。"""
    _write_status(run_dir, "completed")
