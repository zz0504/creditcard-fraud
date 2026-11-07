# -*- coding: utf-8 -*-
"""运行生命周期：状态记录、模型暂存、发布与回滚。

发布语义（异常恢复，非原子发布）：
- 发布 = 暂存验证 → 备份当前整组（复制）→ 逐文件切换 → 归档备份 → 写发布
  记录 → 调用方写 manifest → 标记 completed。切换是逐文件 os.replace：切换
  进行期间，并发读取 models/ 可能短暂看到新旧混合版本；本模块提供的是失败
  后的恢复能力，不提供原子整组切换。
- 发布记录（run 目录 publish_record.json）记下实际发布的文件集合、发布前
  已存在的名字与备份位置，是"发布已发生"的唯一凭据——归档目录不存在不能
  等同于"没有发生发布"（首次发布就没有旧归档）。publish_models 只有在切换
  完成且发布记录落盘后才成功返回。
- 任一环节失败，models/ 恢复到发布前的整组状态：旧版存在的文件恢复旧版内容；
  发布前不存在的文件名把新包移入 run 目录 rolled_back/ 留证（不直接删除文件）。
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


def _write_status(run_dir, status: str, error: str | None = None,
                  extra: dict | None = None):
    os.makedirs(run_dir, exist_ok=True)
    payload = {"status": status, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if error:
        payload["error"] = str(error)[:2000]
    if extra:
        payload.update(extra)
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


def mark_publish_skipped(run_dir):
    """SKIP_PUBLISH 分支：实验与落盘已完成、未发布默认模型。

    status 保持 running（未走完"发布→manifest→completed"确认链）但写入显式
    标记，说明 running 在此不代表程序仍在执行。
    """
    _write_status(run_dir, "running", extra={
        "experiments_done": True, "publish": "skipped",
        "note": "SKIP_PUBLISH=1：实验与全部落盘已完成，默认模型未切换；"
                "running 表示未经过发布确认，不代表仍在执行"})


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
                              sources: list[str], trigger: str):
    """把 models/ 恢复到发布前状态。sources 为旧版来源目录列表（按序查找）。

    规则：
    - 任一 source 中存在的文件名 → 从该处复制回 models/（覆盖已切换的新包）；
    - 所有 source 中都不存在 → 该名字发布前不存在：把 models/ 中同名新包移入
      run 目录 rolled_back/ 留证（不直接删除文件）。
    恢复失败的文件记入 restore_log.json 的 INCOMPLETE 清单并最终抛错。
    """
    keep_dir = os.path.join(run_dir, "rolled_back")
    records, failures = [], []
    for fname in names:
        src = next((os.path.join(s, fname) for s in sources
                    if os.path.exists(os.path.join(s, fname))), None)
        dst = os.path.join(models_dir, fname)
        try:
            if src:
                shutil.copyfile(src, dst)
                records.append(dict(file=fname, action="restored", source=os.path.dirname(src)))
            elif os.path.exists(dst):
                os.makedirs(keep_dir, exist_ok=True)
                kept = os.path.join(keep_dir, fname)
                if os.path.exists(kept):
                    os.remove(kept)
                shutil.move(dst, kept)
                records.append(dict(file=fname, action="archived_new_file", kept_in=keep_dir))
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
    """整组发布暂存包为默认模型；返回包名列表（即暂存目录中的实际集合）。

    步骤：暂存复制并验证 → 备份当前整组（复制，不移动）→ 逐个切换 → 归档
    备份 → 写发布记录。切换阶段任一失败即整组恢复发布前状态；归档失败只
    告警并保留备份目录（发布记录会同时登记归档与备份两个位置，回滚时按序
    查找）；发布记录写入失败同样整组恢复——publish_models 成功返回当且仅当
    切换完成且凭据落盘。
    """
    stage = os.path.join(run_dir, "models")
    names = sorted(os.listdir(stage))
    tmp_dir = os.path.join(models_dir, f".staging_{run_id}")
    bak_dir = os.path.join(models_dir, f".backup_{run_id}")
    archive_dir = os.path.join(models_dir, "archive", run_id)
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
            restore_pre_publish_state(run_dir, run_id, models_dir, names, [bak_dir],
                                      trigger="switch_failed")
            raise
        log(f"检查通过：新模型包整组切换为默认（{len(names)} 个，run 内副本保留于 {stage}）")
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
        record = {"run_id": run_id,
                  "published": names,
                  "pre_existing": [f for f in names
                                   if os.path.exists(os.path.join(archive_dir, f))
                                   or os.path.exists(os.path.join(bak_dir, f))],
                  "archive_dir": archive_dir,
                  "backup_dir": bak_dir,
                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            with open(os.path.join(run_dir, "publish_record.json"), "w",
                      encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        except OSError as exc:  # 无凭据的发布不可回滚，按发布失败恢复
            log(f"发布记录写入失败（{exc}）：恢复发布前整组版本…")
            # 此时旧包可能已全部/部分归档（备份目录已移空），必须从归档+备份
            # 双源查找——只查备份会把已归档的旧包误判为"发布前不存在"而移出。
            restore_pre_publish_state(run_dir, run_id, models_dir, names,
                                      [archive_dir, bak_dir],
                                      trigger="record_write_failed")
            raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.isdir(bak_dir) and not os.listdir(bak_dir):
            shutil.rmtree(bak_dir, ignore_errors=True)
    return names


def rollback_publish(run_dir, run_id: str, models_dir: str):
    """发布成功后、manifest/completed 落盘前失败时，按发布记录恢复发布前状态。

    发布记录（run 目录 publish_record.json）由 publish_models 成功时写入，
    登记实际发布的文件集合与备份位置（归档目录、备份目录按序查找，覆盖首次
    发布无归档、归档半途失败等场景）。没有记录说明发布从未完成——models/
    的状态由 publish_models 的内部恢复负责，本函数拒绝执行任何操作，避免把
    "没有凭据"误判为"发布前没有该模型"。回滚成功后发布记录改名为
    publish_record.consumed.json 留证（只挪不删）；重复调用会被拒绝（凭据
    一次性消费）。
    """
    record_path = os.path.join(run_dir, "publish_record.json")
    if not os.path.exists(record_path):
        raise RuntimeError(f"发布记录 {record_path} 不存在：发布未完成或已回滚，不可回滚"
                           "（models/ 由 publish_models 的内部恢复负责，"
                           "请勿在外层对发布失败重复回滚）")
    with open(record_path, encoding="utf-8") as f:
        record = json.load(f)
    names = record["published"]
    sources = [s for s in (record.get("archive_dir"), record.get("backup_dir")) if s]
    log(f"发布后失败：按发布记录回滚 {len(names)} 个包（来源 {' → '.join(sources)}）…")
    restore_pre_publish_state(run_dir, run_id, models_dir, names, sources,
                              trigger="post_publish_failed")
    consumed = os.path.join(run_dir, "publish_record.consumed.json")
    os.replace(record_path, consumed)   # 凭据一次性消费；留证不直接删除


def mark_completed(run_dir):
    """公开接口：completed 状态写入（供 experiments 调用，不跨模块用私有函数）。"""
    _write_status(run_dir, "completed")
