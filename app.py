# -*- coding: utf-8 -*-
"""交易守望 · 本地交易检测工作台。无训练、无第三方上传、无数据库写入。

页面：工作台 / 交易检测 / 复核队列 / 研究资料 / 使用帮助。
复核标记只存在于当前会话，导出 CSV 时一并写出，便于离线对账。
"""
import time
import uuid
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config
import evaluate
import features
import predict
import ui_logic as ui

st.set_page_config(page_title='交易守望 · 信用卡异常检测', page_icon='◈', layout='wide')
st.markdown('''<style>
:root{--paper:#F5F1E6;--paper-deep:#EDE7D8;--card:#FBF8F0;--ink:#1B2A4A;--ink-soft:#4A5670;--green:#1E5C46;--green-deep:#174A39;--cinnabar:#B3372B;--hairline:rgba(27,42,74,.28);--hairline-soft:rgba(27,42,74,.16);--serif:"Noto Serif SC","Songti SC","STSong",serif}
.stApp{background:var(--paper);color:var(--ink);font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
[data-testid="stHeader"]{background:rgba(245,241,230,.95);border-bottom:1px solid var(--hairline-soft)}
[data-testid="stMainBlockContainer"]{max-width:1320px;padding-top:4.6rem;padding-bottom:2.5rem}
[data-testid="stSidebar"]{background:var(--paper-deep);border-right:1px solid var(--hairline-soft)}
h1,h2,h3{font-family:var(--serif);color:var(--ink);letter-spacing:.01em!important}h1{font-size:1.65rem!important;font-weight:700!important}h2{font-size:1.18rem!important}h3{font-size:1rem!important}
[data-testid="stCaptionContainer"]{color:var(--ink-soft)}
[data-testid="stMetric"]{background:transparent;border:0;border-bottom:1px solid var(--hairline);border-radius:0;padding:4px 2px 10px}
[data-testid="stMetricValue"]{color:var(--ink);font-family:var(--serif);font-size:1.7rem;font-variant-numeric:tabular-nums}
[data-testid="stMetricLabel"]{color:var(--ink-soft);font-size:12.5px;letter-spacing:.06em}
[data-testid="stVerticalBlockBorderWrapper"]>div{border-color:var(--hairline-soft)!important;border-radius:3px!important;background:var(--card)}
[data-testid="stBaseButton-primary"]{background:var(--green);border-color:var(--green);border-radius:3px;min-height:42px;font-weight:600;transition:background 90ms steps(2,end)}
[data-testid="stBaseButton-primary"]:hover{background:var(--green-deep);border-color:var(--green-deep)}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"]{border-radius:3px;border-color:var(--hairline);color:var(--ink);min-height:38px;transition:background 90ms steps(2,end)}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--green);color:var(--green)}
[data-testid="stSidebar"] .stButton>button{justify-content:flex-start;width:100%;border-radius:3px}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:var(--card);border:1px solid var(--hairline);color:var(--green);font-weight:650;box-shadow:none}
[data-testid="stSidebar"] .stButton>button[kind="secondary"]{background:transparent;border:1px solid transparent;color:var(--ink-soft)}
[data-testid="stSidebar"] .stButton>button[kind="secondary"]:hover{color:var(--ink);border-color:var(--hairline-soft);background:var(--paper)}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--hairline-soft);border-radius:3px;overflow:hidden}
[data-testid="stMain"] a{color:var(--green)}
[data-testid="stForm"]{border:0;padding:0}
.stamp{display:inline-block;border:2px double var(--cinnabar);color:var(--cinnabar);border-radius:5px;padding:2px 10px;font-size:12.5px;font-weight:700;letter-spacing:.15em;transform:rotate(-2.5deg);font-family:var(--serif)}
.brand{font-family:var(--serif);font-size:20px;font-weight:700;color:var(--ink);margin:10px 0 0;letter-spacing:.04em}
.brand-sub{font-size:10.5px;letter-spacing:2.2px;color:var(--ink-soft);margin:4px 0 18px}
.ruler{height:6px;margin:0 0 18px;border-top:1px solid var(--hairline);border-bottom:1px solid var(--hairline-soft);position:relative}
.ruler:before{content:"";position:absolute;left:0;top:2px;width:100%;height:1px;background:repeating-linear-gradient(90deg,var(--hairline) 0 1px,transparent 1px 9px)}
.page-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin:0 0 16px}
.page-head h1{margin:0!important}
.page-head .aside{font-size:12.5px;color:var(--ink-soft);white-space:nowrap}
.sec{font-family:var(--serif);font-size:12.5px;font-weight:700;color:var(--ink);margin:2px 0 8px;letter-spacing:.08em}
.sec:before{content:"";display:inline-block;width:14px;height:1px;background:var(--green);vertical-align:middle;margin-right:8px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:12.5px;margin:0}
.kv dt{color:var(--ink-soft);letter-spacing:.04em;white-space:nowrap}
.kv dd{margin:0;color:var(--ink);font-variant-numeric:tabular-nums;overflow:hidden;text-overflow:ellipsis}
[data-testid="stPills"] button,[data-testid="stSegmentedControl"] button{border-radius:3px}
@media(max-width:900px){[data-testid="stMainBlockContainer"]{padding-top:4.2rem}}
</style>''', unsafe_allow_html=True)

DEMO_SIZE = 3000  # 与 ui_logic.demo_transactions 默认值一致
DEMO_LABEL = f'演示样本 · 测试时间段前 {DEMO_SIZE:,} 笔'
REVIEW_STATUSES = ['已确认', '误报', '待查']

DEFAULTS = dict(page='工作台', dataset=None, source_name=None, input_digest=None,
                result=None, base_scores=None, result_meta=None, selected_model=None,
                source_mode='使用演示数据', history=[], upload_digest=None, upload_error=None,
                upload_error_digest=None)
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def goto(page):
    st.session_state.page = page


def goto_upload():
    st.session_state.source_mode = '上传 CSV'
    goto('交易检测')


def clear_result():
    for key in ('result', 'base_scores', 'result_meta'):
        st.session_state[key] = None


def change_model():
    st.session_state.selected_model = st.session_state.model_choice
    clear_result()


@st.cache_resource(show_spinner=False)
def load_local_model(path, file_digest):
    pkg = predict.load_model(path)
    ui.validate_package(pkg)
    return pkg


@st.cache_data(show_spinner=False)
def file_hash(path, size, mtime_ns):
    return ui.digest_bytes(Path(path).read_bytes())


def model_catalog():
    catalog, errors = {}, []
    for path in sorted(Path(config.MODELS_DIR).glob('*.joblib')):
        try:
            stat = path.stat()
            digest = file_hash(str(path), stat.st_size, stat.st_mtime_ns)
            pkg = load_local_model(str(path), digest)
            catalog[path.name] = dict(pkg=pkg, digest=digest, name=ui.model_label(pkg), path=path)
        except Exception as exc:
            errors.append(f'{path.name}：{exc}')
    return catalog, errors


catalog, model_errors = model_catalog()
anomaly_choices = [k for k, v in catalog.items() if v['pkg']['kind'] != 'lr']
recommended = max(anomaly_choices, key=lambda k: catalog[k]['pkg'].get('val_metrics', {}).get('ap', -1), default=None)
if st.session_state.selected_model not in catalog:
    st.session_state.selected_model = recommended or next(iter(catalog), None)
    clear_result()

# 同名文件被替换后，旧结果不得沿用。
if st.session_state.result_meta:
    current = catalog.get(st.session_state.selected_model)
    if not current or current['digest'] != st.session_state.result_meta['model_digest']:
        clear_result()


@st.cache_data(show_spinner=False)
def demo_data(path, size, mtime_ns):
    return ui.demo_transactions(path, config.VAL_TIME_MAX, DEMO_SIZE)


def get_demo():
    path = Path(config.DATA_PATH)
    if not path.exists():
        raise ValueError('本机尚未配置示例数据，请上传交易 CSV。')
    stat = path.stat()
    df = demo_data(str(path), stat.st_size, stat.st_mtime_ns)
    return df, ui.digest_bytes(df.to_csv(index=False).encode())


def set_dataset(df, digest, name):
    if st.session_state.input_digest != digest:
        clear_result()
    st.session_state.dataset = df
    st.session_state.input_digest = digest
    st.session_state.source_name = name


def run_detection():
    df = st.session_state.dataset
    if df is None or not catalog:
        return
    entry = catalog[st.session_state.selected_model]
    with st.spinner('正在评分…'):
        started = time.perf_counter()
        base = ui.score_in_batches(df, entry['pkg'])
        duration = time.perf_counter() - started
    meta = dict(run_id=uuid.uuid4().hex[:12], model_name=entry['name'],
                model_file=st.session_state.selected_model, model_digest=entry['digest'],
                input_digest=st.session_state.input_digest, source_name=st.session_state.source_name,
                default_threshold=float(entry['pkg']['threshold']), duration=duration,
                created_at=time.strftime('%Y-%m-%d %H:%M:%S'), kind=entry['pkg']['kind'])
    st.session_state.base_scores = base
    st.session_state.result = ui.set_review(ui.threshold_result(base, meta['default_threshold']), [], '')
    st.session_state.result_meta = meta
    st.session_state.history = (st.session_state.history + [dict(meta, n_rows=len(base))])[-10:]
    goto('复核队列')
    st.rerun()


def load_demo():
    try:
        df, digest = get_demo()
        set_dataset(df, digest, DEMO_LABEL)
        st.session_state.source_mode = '使用演示数据'
        if catalog:
            run_detection()
        else:
            st.error('models/ 下没有可用模型包。')
    except Exception as exc:
        st.error(f'示例不可用：{exc}')


def page_head(title, aside=''):
    st.markdown(f'<div class="ruler"></div><div class="page-head"><h1>{title}</h1>'
                f'<span class="aside">{aside}</span></div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def kv_table(pairs):
    items = ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in pairs)
    st.markdown(f'<dl class="kv">{items}</dl>', unsafe_allow_html=True)


def apply_threshold(tau):
    """调整阈值只重算标记列，人工复核结果按 CSV 行号保留。"""
    previous = st.session_state.result
    current = st.session_state.base_scores
    if previous is not None and '_source_row' in current:
        current = current.merge(previous[['_source_row'] + ui.REVIEW_COLUMNS], on='_source_row', how='left')
    st.session_state.result = ui.set_review(ui.threshold_result(current, tau), [], '')
    st.rerun()


def review_selected():
    rows = st.session_state.get('queue_table', {}).get('selection', {}).get('rows', [])
    if not rows:
        return
    picked = st.session_state.queue_view.iloc[[int(i) for i in rows]]['_source_row'].tolist()
    st.session_state.result = ui.set_review(st.session_state.result, picked, st.session_state.review_status,
                                            st.session_state.review_note or '')
    st.session_state.pop('review_note', None)


# ---------------- 侧栏 ----------------
with st.sidebar:
    st.markdown('<div class="brand">交易守望</div><div class="brand-sub">TRANSACTION WATCH</div>', unsafe_allow_html=True)
    for name in ['工作台', '交易检测', '复核队列', '研究资料', '使用帮助']:
        st.button(name, key=f'nav_{name}', type='primary' if st.session_state.page == name else 'secondary',
                  on_click=goto, args=(name,), width='stretch')
    st.divider()
    meta_now = st.session_state.result_meta
    kv_table([
        ('模型', f'{len(catalog)} 个'),
        ('当前数据', (st.session_state.source_name or '未载入').replace('演示样本 · 测试时间段前 ', '演示样本 · ')),
        ('最近检测', meta_now['created_at'][11:16] if meta_now else '—'),
    ])
    st.caption('本地处理 · 数据不离开本机')

page = st.session_state.page
if page == '工作台':
    page_head('工作台', f'{len(catalog)} 个模型 · 本地运行')
    a, b, _ = st.columns([1.15, 1.15, 3.7])
    a.button('载入示例并检测', type='primary', on_click=load_demo, width='stretch')
    b.button('上传交易 CSV', on_click=goto_upload, width='stretch')

    left, right = st.columns([1.55, 1], gap='large')
    with left, st.container(border=True):
        section('最近一批')
        if meta_now and st.session_state.result is not None:
            res = st.session_state.result
            alerts = int(res['is_suspicious'].sum())
            counts = ui.review_counts(res)
            m = st.columns(4)
            m[0].metric('交易', f'{len(res):,}')
            m[1].metric('建议复核', f'{alerts:,}')
            m[2].metric('告警占比', f'{alerts/len(res):.2%}')
            m[3].metric('已复核', f'{counts["已确认"]+counts["误报"]:,}')
            st.button('进入复核队列 →', on_click=goto, args=('复核队列',))
        else:
            st.caption('还没有检测记录。载入示例或上传 CSV 后开始。')
    with right, st.container(border=True):
        section('模型')
        rows = [{'模型': e['name'], '验证集 AP': round(e['pkg'].get('val_metrics', {}).get('ap', float('nan')), 4)}
                for e in catalog.values()]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    if st.session_state.history:
        with st.container(border=True):
            section('本会话检测记录')
            hist = pd.DataFrame(st.session_state.history[::-1])[['created_at', 'source_name', 'model_name', 'n_rows']]
            hist.columns = ['时间', '数据', '模型', '交易数']
            st.dataframe(hist, hide_index=True, width='stretch')
    with st.expander('数据与模型说明'):
        st.write(f'示例取本地数据测试时间段的前 {DEMO_SIZE:,} 笔，按时间顺序、不按标签挑选。')
        st.write('上传文件需包含 V1–V28 与 Amount；Time、Class 可选。文件只在本机处理。')

elif page == '交易检测':
    page_head('交易检测', '配置 → 执行')
    left, right = st.columns([1.55, 1], gap='large')
    with left, st.container(border=True):
        section('数据')
        mode = st.radio('数据来源', ['使用演示数据', '上传 CSV'], key='source_mode', horizontal=True,
                        label_visibility='collapsed')
        ready = False
        if mode == '使用演示数据':
            try:
                df, digest = get_demo()
                set_dataset(df, digest, DEMO_LABEL)
                ready = True
            except Exception as exc:
                st.warning(str(exc))
        else:
            uploaded = st.file_uploader('交易 CSV', type=['csv'], help='UTF-8 编码；必填 V1–V28、Amount。',
                                        key='transaction_file')
            if uploaded is not None:
                raw = uploaded.getvalue()
                digest = ui.digest_bytes(raw)
                # 传入的载荷才是真相：先核对它和当前待检测数据是否一致（输入摘要 + 来源名），
                # 不能只凭"上次解析过的摘要"判断——切到演示数据再切回来时，待检测数据已经
                # 被演示样本覆盖，只比 upload_digest 会把 1 行 CSV 悄悄检测成 3,000 笔演示样本。
                stale = digest != st.session_state.input_digest or st.session_state.source_name != uploaded.name
                if stale:
                    st.session_state.upload_digest = digest
                    try:
                        candidate = ui.read_transactions(raw)
                        st.session_state.upload_error = None
                        set_dataset(candidate, digest, uploaded.name)
                    except Exception as exc:
                        st.session_state.upload_error = str(exc)
                        st.session_state.upload_error_digest = digest
                        st.session_state.dataset = None
                        st.session_state.input_digest = None
                        st.session_state.source_name = None
                failed = st.session_state.upload_error and st.session_state.upload_error_digest == digest
                if failed:
                    st.error(f'文件未通过检查：{st.session_state.upload_error}')
                else:
                    ready = True
            else:
                st.caption('文件只在本机处理，不上传第三方。')
                # 没有新文件时，待检测数据不得来自演示样本：否则用户上传后检测到的会是演示数据。
                if st.session_state.input_digest is not None and st.session_state.source_name == DEMO_LABEL:
                    st.session_state.dataset = None
                    st.session_state.input_digest = None
                    st.session_state.source_name = None
                    st.session_state.upload_digest = None
        if ready:
            df = st.session_state.dataset
            head = st.columns([1.1, 1.1, 1.1, 1.2])
            head[0].metric('交易数', f'{len(df):,}')
            head[1].metric('金额合计', f'{df["Amount"].sum():,.0f}')
            head[2].metric('起始行号', f'{int(df["_source_row"].min()):,}',
                            help=f'本批在原 CSV 中的行号范围：{int(df["_source_row"].min()):,} 至 {int(df["_source_row"].max()):,}')
            head[3].caption('含真实标签' if 'Class' in df else '无标签')
            preview_cols = [c for c in ['_source_row', 'Amount', 'Class'] if c in df]
            st.dataframe(df[preview_cols].head(5).rename(columns={'_source_row': '行号', 'Amount': '金额', 'Class': '标签'}),
                         hide_index=True, width='stretch')
            entry_now = catalog.get(st.session_state.selected_model)
            if entry_now:
                note = ui.monitor_shift(df, entry_now['pkg'])
                if note:
                    st.warning(note)
    with right, st.container(border=True):
        section('模型与阈值')
        if catalog:
            selected = st.selectbox('检测模型', list(catalog), key='model_choice', on_change=change_model,
                                    label_visibility='collapsed',
                                    index=list(catalog).index(st.session_state.selected_model),
                                    format_func=lambda k: catalog[k]['name'] + (' · 推荐' if k == recommended else ''))
            pkg = catalog[selected]['pkg']
            kv_table([('阈值', f'{pkg["threshold"]:.6f}'),
                      ('训练', '监督学习（含标签）' if pkg['kind'] == 'lr' else '仅正常样本'),
                      ('特征', f'{len(pkg["feature_names"])} 维')])
            st.button('开始检测', type='primary', disabled=not ready, on_click=run_detection, key='run_detect',
                      width='stretch')
        else:
            st.warning('没有可用的模型包。')
        if model_errors:
            with st.expander('未加载的模型'):
                for msg in model_errors:
                    st.write(msg)
    with st.expander('输入说明'):
        st.write('每行一笔交易，必填 V1–V28 与 Amount。Class=1 表示真实欺诈，仅用于计算指标，不参与打分。'
                 '普通账单（商户、卡号、金额）不能直接输入。')

elif page == '复核队列':
    meta, res = st.session_state.result_meta, st.session_state.result
    if res is None:
        page_head('复核队列')
        st.caption('没有检测结果。')
        st.button('开始检测 →', type='primary', on_click=goto, args=('交易检测',))
    else:
        alerts = int(res['is_suspicious'].sum())
        counts = ui.review_counts(res)
        tau_now = float(res['threshold'].iloc[0])
        page_head('复核队列', f'{meta["source_name"]} · {meta["model_name"]} · {meta["created_at"][11:16]}')
        top = st.columns([1, 1, 1, 1, 1, 1.6])
        top[0].metric('交易', f'{len(res):,}')
        top[1].metric('建议复核', f'{alerts:,}')
        top[2].metric('告警占比', f'{alerts/len(res):.2%}')
        top[3].metric('已确认', f'{counts["已确认"]:,}')
        top[4].metric('误报', f'{counts["误报"]:,}')
        with top[5]:
            with st.popover('阈值 · 当前 %.6f' % tau_now, width='stretch'):
                st.caption(f'模型默认 {meta["default_threshold"]:.6f}；调整只影响本批，不重新评分。')
                with st.form('threshold_form'):
                    tau = st.number_input('本次阈值', value=tau_now, format='%.8f', key=f'tau_{meta["run_id"]}')
                    c1, c2 = st.columns(2)
                    if c1.form_submit_button('应用', width='stretch'):
                        st.session_state.pop(f'tau_{meta["run_id"]}', None)
                        apply_threshold(tau)
                    if c2.form_submit_button('恢复默认', width='stretch'):
                        st.session_state.pop(f'tau_{meta["run_id"]}', None)
                        apply_threshold(meta['default_threshold'])

        filt, order = st.columns([2.2, 1])
        view_filter = filt.radio('显示', ['仅建议复核', '全部交易', '仅未标记', '仅已确认', '仅误报'], horizontal=True,
                                 label_visibility='collapsed')
        order_choice = order.selectbox('排序', ['分数从高到低', '行号'], label_visibility='collapsed',
                                       key='order_choice')
        status = res['_review_status'] if '_review_status' in res else pd.Series('', index=res.index)
        base_mask = {'仅建议复核': res['is_suspicious'], '全部交易': res['_source_row'].notna(),
                     '仅未标记': ~res['is_suspicious'], '仅已确认': status == '已确认', '仅误报': status == '误报'}[view_filter]
        subset = res[base_mask]
        subset = subset.sort_values('anomaly_score', ascending=False, kind='stable') \
            if order_choice == '分数从高到低' else subset.sort_values('_source_row')
        cols = ['_source_row', 'Amount', 'anomaly_score', 'is_suspicious', '_review_status']
        cols += ['Class'] if 'Class' in subset else []
        view = subset[cols].copy()
        view['_source_row'] = view['_source_row'].astype(int)
        st.session_state.queue_view = view
        shown = view.head(500).rename(columns={'_source_row': '行号', 'Amount': '金额', 'anomaly_score': '异常分数',
                                               'is_suspicious': '建议复核', '_review_status': '复核', 'Class': '标签'})
        table = st.dataframe(shown, hide_index=True, width='stretch', on_select='rerun', selection_mode='multi-row',
                             key='queue_table', row_height=26,
                             column_config={
                                 '建议复核': st.column_config.CheckboxColumn('建议复核', disabled=True),
                                 '异常分数': st.column_config.NumberColumn('异常分数', format='%.4f', disabled=True),
                                 '金额': st.column_config.NumberColumn('金额', format='%.2f', disabled=True),
                                 '复核': st.column_config.TextColumn('复核', disabled=True),
                                 '标签': st.column_config.NumberColumn('标签', format='%d', disabled=True)})
        picked = table.selection.rows if hasattr(table, 'selection') else []
        st.caption(f'共 {len(subset):,} 笔，表格显示前 {len(shown):,} 笔；导出包含本批全部交易。已选 {len(picked)} 笔。')

        with st.container(border=True):
            act = st.columns([1.2, 1.7, 1.9, 1.1], vertical_alignment='center')
            act[0].markdown('<div class="sec" style="margin:0">复核</div>', unsafe_allow_html=True)
            act[1].segmented_control('标记', REVIEW_STATUSES, key='review_status', label_visibility='collapsed',
                                     selection_mode='single', default='已确认')
            act[2].text_input('备注', key='review_note', placeholder='备注（可选）', label_visibility='collapsed',
                              help='勾选表格左侧复选框后，选择标记并应用。')
            act[3].button('应用到所选', on_click=review_selected, type='primary', width='stretch',
                          disabled=not picked)
            dl = st.columns([1.4, 2])
            dl[0].download_button('导出本批 CSV', data=ui.export_bytes(res, meta['run_id'], meta['input_digest'],
                                                                     meta['model_digest']),
                                  file_name=f'transactions_{meta["run_id"]}.csv', mime='text/csv', type='primary',
                                  width='stretch')
            dl[1].button('继续检测另一批 →', on_click=goto, args=('交易检测',))

        tabs = st.tabs(['单笔依据', '分数分布', '本批效果'])
        with tabs[0]:
            if len(subset):
                row_id = st.selectbox('选择行号', subset['_source_row'].head(500).tolist(),
                                      format_func=lambda r: f'行号 {r:,}')
                row = subset.loc[subset['_source_row'] == row_id].iloc[0]
                entry = catalog.get(st.session_state.selected_model)
                kv_table([('异常分数', f'{row.anomaly_score:.4f}'), ('阈值', f'{row.threshold:.4f}'),
                          ('结论', '建议复核' if row.is_suspicious else '未标记'),
                          ('复核', row.get('_review_status') or '未复核')])
                if entry and entry['pkg']['kind'] in ('pca_recon', 'pca_whitened'):
                    try:
                        exp = predict.explain_row(row, entry['pkg'], top_k=3)
                        if exp:
                            dims = '　'.join(f'{name} {val:+.1f}' for name, val in exp)
                            st.caption(f'重构偏差最大的维度（标准化残差）：{dims}')
                            st.caption('V1–V28 为匿名特征，只说明偏离正常重构模式，不对应具体业务原因；异常分数不是欺诈概率。')
                    except Exception:
                        pass
                st.dataframe(pd.DataFrame({'特征': features.FEATURE_COLS, '数值': [row[c] for c in features.FEATURE_COLS]}),
                             hide_index=True, height=200)
            else:
                st.info('当前筛选下没有交易。')
        with tabs[1]:
            counts_h, edges = np.histogram(res['anomaly_score'], bins=35)
            hist = pd.DataFrame({'分数': edges[:-1], '右边界': edges[1:], '交易数': counts_h})
            bars = alt.Chart(hist).mark_bar(color='#1E5C46', opacity=.85).encode(
                x=alt.X('分数:Q', bin='binned', axis=alt.Axis(title='异常分数')), x2='右边界:Q',
                y=alt.Y('交易数:Q', axis=alt.Axis(title='交易数')), tooltip=['分数', '交易数'])
            rule = alt.Chart(pd.DataFrame({'阈值': [tau_now]})).mark_rule(color='#B3372B', strokeDash=[6, 4], strokeWidth=2) \
                .encode(x=alt.X('阈值:Q', title=None), tooltip=['阈值'])
            st.altair_chart((bars + rule).properties(height=280), width='stretch')
            st.caption('朱砂虚线为当前阈值；不同模型的分数刻度不可直接比较。')
        with tabs[2]:
            if 'Class' not in res:
                st.info('本批没有真实标签，不计算精确率或召回率。')
            else:
                y = pd.to_numeric(res['Class']).to_numpy()
                m = evaluate.metrics_at(y, res.anomaly_score.to_numpy(), tau_now)
                c = st.columns(3)
                c[0].metric('精确率', f'{m["precision"]:.1%}' if m['alerts'] else '不适用')
                c[1].metric('召回率', f'{m["recall"]:.1%}' if y.sum() else '不适用')
                c[2].metric('AP', f'{evaluate.ap(y, res.anomaly_score.to_numpy()):.4f}' if 0 < y.sum() < len(y) else '不适用')
                conf = pd.DataFrame([[m['TP'], m['FN']], [m['FP'], m['TN']]], index=['真实欺诈', '真实正常'],
                                    columns=['建议复核', '未标记'])
                st.dataframe(conf, width='stretch')
                st.caption('只评价当前这批数据；演示样本结果不能代替测试集成绩。')
        with st.expander('本次运行信息'):
            st.json(dict(meta, effective_threshold=tau_now))

elif page == '研究资料':
    page_head('研究资料')
    fixed = {'pca_whitened': 0.7277, 'if': 0.0572, 'lof': 0.2702, 'lr': 0.7430}
    rows = [{'模型': e['name'], '类型': '监督参照' if e['pkg']['kind'] == 'lr' else '半监督',
             '验证集 AP': round(e['pkg'].get('val_metrics', {}).get('ap', float('nan')), 4),
             '测试集 AP（冻结 run）': fixed.get(e['pkg']['kind'], '—'),
             '默认阈值': round(float(e['pkg']['threshold']), 6)}
            for name, e in catalog.items()]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption('测试集 AP 来自论文冻结 run paper-v2.2；验证集 AP 用于选择演示默认模型。两者口径不同，不能直接相互替代。')
    with st.expander('实验运行目录'):
        runs, incomplete = ui.completed_runs(config.RUNS_DIR)
        if runs:
            run = st.selectbox('运行', runs, format_func=lambda p: p.name)
            files = sorted((run / 'results').glob('*.csv'))
            if files:
                f = st.selectbox('结果表', files, format_func=lambda p: p.stem)
                try:
                    st.dataframe(pd.read_csv(f), hide_index=True, width='stretch')
                    st.download_button('下载结果表', f.read_bytes(), file_name=f.name, mime='text/csv')
                except Exception as exc:
                    st.warning(f'无法读取：{exc}')
        else:
            st.caption('没有可读取的运行目录。')
        if incomplete:
            st.caption(f'另有 {len(incomplete)} 个目录未满足完成条件，未列出。')

elif page == '使用帮助':
    page_head('使用帮助')
    steps = st.columns(3)
    for col, (title, text) in zip(steps, [('1　载入数据', '工作台点「载入示例并检测」，或在交易检测页上传 CSV。'),
                                          ('2　运行检测', '选择模型后点「开始检测」，使用模型默认阈值。'),
                                          ('3　复核与导出', '勾选交易标记已确认/误报，导出 CSV 时一并写出。')]):
        with col, st.container(border=True):
            st.markdown(f'**{title}**')
            st.write(text)
    with st.expander('CSV 格式', expanded=True):
        st.write('必填 V1–V28、Amount；Time、Class 可选。Class=1 真实欺诈，Class=0 真实正常。')
        try:
            df, _ = get_demo()
            sample = df.head(5).drop(columns=['_source_row', 'Class'], errors='ignore')
            st.download_button('下载示例 CSV（不含标签）', sample.to_csv(index=False).encode('utf-8-sig'),
                               file_name='transactions_example.csv', mime='text/csv')
        except Exception:
            st.caption('本地示例数据尚未配置。')
    with st.expander('阈值与分数'):
        st.write('分数达到阈值即标记为建议复核。默认阈值由验证集 F2 选定，与当前批次无关；'
                 '不同模型分数刻度不同，本系统不把异常分数解释为欺诈概率。')
    with st.expander('数据与结果保存'):
        st.write('模型与数据只在本机处理。检测结果与复核标记保存在当前浏览器会话，关闭后清空；'
                 '需要留档时使用导出按钮。')
