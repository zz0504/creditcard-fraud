"""Pure helpers for the guided detection UI; no training or database writes."""
import csv
import hashlib
import io
import json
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
    headers = next(csv.reader(io.StringIO(text)), [])
    if len(headers) != len(set(headers)):
        raise ValueError('文件包含重复列名，请确保每个特征只出现一次。')
    try:
        df = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError('无法读取 CSV，请检查分隔符及每行的列数。') from exc
    predict.check_columns(df)
    for col in features.FEATURE_COLS + (['Class'] if 'Class' in df else []):
        df[col] = pd.to_numeric(df[col])
    # This is a source row ID, never a business transaction ID.
    df['_source_row'] = np.arange(2, len(df) + 2)
    return df


def demo_transactions(path, time_boundary, limit=1000):
    """First records after the training/validation window, without label sampling."""
    parts, count = [], 0
    with pd.read_csv(path, chunksize=30000) as reader:
        for chunk in reader:
            part = chunk.loc[chunk['Time'] > time_boundary]
            if len(part):
                part = part.iloc[:limit - count].copy()
                part['_source_row'] = part.index + 2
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


def export_bytes(result, run_id, input_digest, model_digest):
    out = result.copy()
    out['input_row'] = out['_source_row'] if '_source_row' in out else np.arange(2, len(out) + 2)
    out['run_id'] = run_id
    out['input_sha256'] = input_digest
    out['model_sha256'] = model_digest
    cols = ['input_row', 'anomaly_score', 'is_suspicious', 'threshold', 'model_version',
            'run_id', 'input_sha256', 'model_sha256']
    cols += [c for c in ('Time', 'Amount', 'Class') if c in out]
    return out[cols].to_csv(index=False).encode('utf-8-sig')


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
