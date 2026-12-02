"""Pure helpers for the guided detection UI; no training or database writes."""
import csv
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import features
import predict


MODEL_NAMES = {'lof': 'LOF · 局部离群因子', 'if': '孤立森林', 'iforest': '孤立森林',
               'lr': '逻辑回归 · 监督参照', 'pca_recon': 'PCA 重构误差 · 仅V特征',
               'pca_whitened': '残差标准化 PCA · 仅V特征'}


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def read_transactions(raw):
    if not raw or not raw.strip():
        raise ValueError('文件为空。请上传包含交易记录的 CSV。')
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('请将文件另存为 UTF-8 编码的 CSV 后上传。') from exc
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError('文件为空。请上传包含交易记录的 CSV。')
    headers = rows[0]
    if len(headers) != len(set(headers)):
        raise ValueError('文件包含重复列名，请确保每个特征只出现一次。')
    # 逐行核对字段数：pandas 会把多余字段并进最后一列（29 列表头配 30 个值时 Amount
    # 被静默读成拼接结果，"1" 变 "2"、"29" 变 "999"），列数不一致必须在入口拒绝。
    bad_rows = [i + 2 for i, row in enumerate(rows[1:]) if row and len(row) != len(headers)]
    if bad_rows:
        first = rows[bad_rows[0] - 1]
        raise ValueError(f'第 {bad_rows[:10]} 行的字段数与表头不一致（表头 {len(headers)} 列，'
                         f'该行 {len(first)} 列）。请检查是否有缺列、多列或未加引号的逗号后重新导出。')
    if not any(row for row in rows[1:]):
        raise ValueError('文件只有表头，没有交易记录。')
    try:
        df = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError('无法读取 CSV，请检查分隔符及每行的列数。') from exc
    if len(df.columns) != len(headers):
        raise ValueError(f'读入列数（{len(df.columns)}）与表头列数（{len(headers)}）不一致，请检查文件格式。')
    predict.check_columns(df)
    for col in features.FEATURE_COLS + (['Class'] if 'Class' in df else []):
        df[col] = pd.to_numeric(df[col])
    # Source row ID with the same meaning as the demo sample: the CSV line it came from.
    df['_source_row'] = np.arange(2, len(df) + 2)
    return df


def demo_transactions(path, time_boundary, limit=3000):
    """First records after the training/validation window, without label sampling.

    Default size 3,000: the first 1,000 test-window records contain no fraud at all,
    so the PCA demo model (trained on normal-only data, threshold from validation F2)
    can never raise an alert on them. 3,000 keeps the window label-blind and covers
    the first frauds after the boundary (~500 rows per fraud at the observed rate).
    """
    parts, count = [], 0
    with pd.read_csv(path, chunksize=30000) as reader:
        for chunk in reader:
            part = chunk.loc[chunk['Time'] > time_boundary]
            if len(part):
                part = part.iloc[:limit - count].copy()
                # CSV line number = file line index + 2 (header + 1-based); pandas may
                # start the index at the chunk offset instead of 0, so never reuse it.
                offsets = np.arange(chunk.index[0], chunk.index[0] + len(chunk))
                part['_source_row'] = offsets[part.index.to_numpy() - chunk.index[0]] + 2
                parts.append(part)
                count += len(part)
            if count >= limit:
                break
    if not parts:
        raise ValueError('本地数据中没有可用的演示记录，请改为上传 CSV。')
    df = pd.concat(parts, ignore_index=True)
    predict.check_columns(df)
    return df


def model_label(pkg):
    return MODEL_NAMES.get(pkg['kind'], pkg['kind'].upper())


def monitor_shift(df, pkg, min_batch=1000):
    """输入分布监测：与模型包内保存的训练正常样本分位数参照比较。

    RobustScaler 只保证中位数/IQR 缩放，不保证均值 0/标准差 1——因此参照必须用
    训练样本的实际分位数（包内 train_ref：逐特征 median/iqr），而非假设 0/1。
    判据：逐特征 |median_in − median_train| / IQR_train 的中位数 > 1.0。
    批次小于 min_batch 不判定（样本太少时中位数波动属自然噪声）。
    仅作"与训练分布可能不一致"的复核提示——不认定欺诈、不触发重训。
    """
    try:
        if len(df) < min_batch:
            return None
        ref = pkg.get('train_ref')
        if not ref:
            return None  # 旧包无训练参照时不假设 0/1，跳过监测
        import numpy as _np
        cols = list(pkg['feature_names'])
        X = predict.features.transform_contract(df, pkg['scaler'], cols, pkg.get('log_amount', True))
        med_tr = _np.asarray(ref['median'], dtype=float)
        iqr_tr = _np.asarray(ref['iqr'], dtype=float)
        iqr_tr[iqr_tr <= 0] = 1.0
        shift = _np.abs(_np.median(X, axis=0) - med_tr) / iqr_tr
        s_med = float(_np.median(shift))
        s_max = float(_np.max(shift))
        if s_med > 1.0:
            return (f'提示：当前数据的特征分布与训练正常样本可能不一致（逐特征中位数偏移的中位数 '
                    f'{s_med:.2f} 个训练 IQR，最大 {s_max:.2f}）。结果需人工谨慎复核。')
    except Exception:
        return None
    return None


def validate_package(pkg):
    required = {'kind', 'model', 'scaler', 'threshold', 'feature_names', 'log_amount'}
    if not required.issubset(pkg):
        raise ValueError('模型包信息不完整，无法用于检测。')
    if pkg['kind'] not in {'lof', 'if', 'iforest', 'lr', 'pca_recon', 'pca_whitened'}:
        raise ValueError('该模型尚未接入当前推理流程。')
    allowed = [list(features.V_COLS)] if pkg['kind'] in ('pca_recon', 'pca_whitened') else [list(features.FEATURE_COLS), list(features.V_COLS)]
    if list(pkg['feature_names']) not in allowed:
        raise ValueError('模型特征协议不匹配：仅支持 29 特征（V1–V28+Amount）或仅 V1–V28 契约；'
                         '仅 V 特征 PCA 包必须声明 28 列契约。')
    if not np.isfinite(pkg['threshold']):
        raise ValueError('模型默认阈值不是有限数值。')


def score_in_batches(df, pkg, batch_size=8192):
    predict.check_columns(df, feature_cols=list(pkg['feature_names']))
    validate_package(pkg)
    return pd.concat([predict.score_dataframe(df.iloc[s:s + batch_size], pkg)
                      for s in range(0, len(df), batch_size)], ignore_index=True)


def threshold_result(base, tau):
    if not np.isfinite(float(tau)):
        raise ValueError('阈值必须是有限数值。')
    return predict.apply_threshold(base, float(tau))


REVIEW_COLUMNS = ['_review_status', '_review_note', '_reviewed_at']


def _review_columns(result):
    out = result.copy()
    for col in REVIEW_COLUMNS:
        if col not in out:
            out[col] = '' if col != '_reviewed_at' else None
    return out


def set_review(result, source_rows, status, note=''):
    """按 CSV 行号写入人工复核标记（会话内状态，不写数据库）。

    status: 已确认 / 误报 / 待查 / ''（清除）。返回新对象，原结果不动。
    """
    out = _review_columns(result)
    rows = list(source_rows)
    mask = out['_source_row'].isin(rows)
    out.loc[mask, '_review_status'] = status
    out.loc[mask, '_review_note'] = note
    out.loc[mask, '_reviewed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    return out


def review_counts(result):
    counts = {'已确认': 0, '误报': 0, '待查': 0, '未复核': 0}
    status = result['_review_status'] if '_review_status' in result else ''
    for value, n in pd.Series(status).fillna('').value_counts().items():
        counts[value if value in counts else '未复核'] += int(n)
    return counts


def export_bytes(result, run_id, input_digest, model_digest):
    out = result.copy()
    out['input_row'] = out['_source_row'] if '_source_row' in out else np.arange(2, len(out) + 2)
    out['run_id'] = run_id
    out['input_sha256'] = input_digest
    out['model_sha256'] = model_digest
    cols = ['input_row', 'anomaly_score', 'is_suspicious', 'threshold', 'model_version',
            'run_id', 'input_sha256', 'model_sha256']
    cols += [c for c in ('Time', 'Amount', 'Class') if c in out]
    exported = out[cols].copy()
    if '_review_status' in out:
        exported['review_status'] = out['_review_status']
        exported['review_note'] = out['_review_note']
        exported['reviewed_at'] = out['_reviewed_at']
    return exported.to_csv(index=False).encode('utf-8-sig')


def completed_runs(root):
    """Identify existing evidence of completion, without upgrading it to all-model QA."""
    done, incomplete = [], []
    for path in sorted(Path(root).glob('*'), reverse=True):
        if not path.is_dir():
            continue
        try:
            meta = json.loads((path / 'manifest.json').read_text())
            # status.json 仅 v2.0+ run 存在；历史 run 无该文件时不视为不完整，
            # 仅显式 failed/running 被排除，其余（含无 status.json 的历史 run）视为完成
            status = json.loads((path / 'status.json').read_text()).get('status') \
                if (path / 'status.json').is_file() else None
            complete = (meta.get('consistency') == 'PASS'
                        and status not in ('failed', 'running')
                        and bool(list((path / 'results').glob('*.csv')))
                        and (path / 'summary.md').is_file())
        except (OSError, ValueError):
            complete = False
        (done if complete else incomplete).append(path)
    return done, incomplete
