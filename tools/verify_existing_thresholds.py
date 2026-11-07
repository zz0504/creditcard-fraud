# -*- coding: utf-8 -*-
"""旧模型包阈值对账（重算规则：同一验证集与 F2 同分组规则下复核已发布阈值）。

用修复后的 evaluate.f2_threshold 在验证集重选阈值，与包内旧阈值对比：
- 未变化：记录「不受影响」，无需重算该模型产物；
- 变化：输出差异与验证集新旧 F2/FP，供更新阈值、指标、CSV 与图
  （由 experiments.py 重跑完成，本脚本只读不写模型）。

须在运行 experiments.py（其会归档并覆盖 models/）之前执行。
用法：.venv/bin/python tools/verify_existing_thresholds.py [输出json路径]
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import data
import evaluate
import features
import predict


def main(out_path=None):
    d = data.load_and_prepare(config.DATA_PATH)
    val_df = d["splits"]["val"]
    yva = val_df["Class"].to_numpy()
    print(f"验证集 {len(val_df)} 条 / 欺诈 {int(yva.sum())} 条")

    res = dict(generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               data_sha256=d["sha256"], val_rows=len(val_df), val_pos=int(yva.sum()),
               threshold_rule="v1.1 同分组（唯一分数值枚举；F2 最大 → FP 最少 → 阈值最高）")

    for fname in sorted(os.listdir(config.MODELS_DIR)):
        path = os.path.join(config.MODELS_DIR, fname)
        if not fname.endswith(".joblib") or not os.path.isfile(path):
            continue
        pkg = predict.load_model(path)
        Xva = features.transform(val_df, pkg["scaler"], pkg["log_amount"])
        if pkg["kind"] == "lr":
            s = pkg["model"].predict_proba(Xva)[:, 1]
        else:
            s = -pkg["model"].score_samples(Xva)
        old_tau = float(pkg["threshold"])
        new_tau = evaluate.f2_threshold(yva, s)
        changed = abs(old_tau - new_tau) > 1e-12
        m_old = evaluate.metrics_at(yva, s, old_tau)
        m_new = evaluate.metrics_at(yva, s, new_tau)
        res[fname] = dict(
            old_threshold=old_tau, new_threshold=new_tau, changed=changed,
            old_val=dict(F2=round(m_old["F2"], 6), FP=m_old["FP"], alerts=m_old["alerts"],
                         recall=round(m_old["recall"], 6)),
            new_val=dict(F2=round(m_new["F2"], 6), FP=m_new["FP"], alerts=m_new["alerts"],
                         recall=round(m_new["recall"], 6)),
            val_ap=round(evaluate.ap(yva, s), 6),
            action="不受影响，仅记录" if not changed else "阈值变化：需更新模型包阈值与对应指标/CSV/图（重跑 experiments.py）",
        )
        print(f"{fname}: old={old_tau:.6f} → new={new_tau:.6f}  changed={changed}"
              f"  验证F2 {m_old['F2']:.4f}→{m_new['F2']:.4f}  FP {m_old['FP']}→{m_new['FP']}")

    if out_path is None:
        out_path = os.path.join(config.OUTPUTS_DIR, "threshold_reconcile.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"对账表已写入 {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
