# -*- coding: utf-8 -*-
"""Guided local research workbench. No training, uploads to third parties or DB writes."""
import hashlib
import html
import io
import json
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
[data-testid="stMainBlockContainer"]{max-width:1280px;padding-top:4.9rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:var(--paper-deep);border-right:1px solid var(--hairline-soft)}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.65rem}
h1,h2,h3{font-family:var(--serif);color:var(--ink);letter-spacing:.01em!important}h1{font-size:2rem!important;font-weight:700!important}h2{font-size:1.3rem!important}h3{font-size:1.05rem!important}
[data-testid="stCaptionContainer"]{color:var(--ink-soft)}
[data-testid="stMetric"]{background:transparent;border:0;border-bottom:1px solid var(--hairline);border-radius:0;padding:6px 2px 14px}
[data-testid="stMetricValue"]{color:var(--ink);font-family:var(--serif);font-size:1.85rem;font-variant-numeric:tabular-nums}
[data-testid="stMetricLabel"]{color:var(--ink-soft);font-size:12.5px;letter-spacing:.06em}
[data-testid="stVerticalBlockBorderWrapper"]>div{border-color:var(--hairline-soft)!important;border-radius:3px!important}
[data-testid="stBaseButton-primary"]{background:var(--green);border-color:var(--green);border-radius:3px;min-height:42px;font-weight:600;transition:background 90ms steps(2,end)}
[data-testid="stBaseButton-primary"]:hover{background:var(--green-deep);border-color:var(--green-deep)}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"]{border-radius:3px;border-color:var(--hairline);color:var(--ink);min-height:40px;transition:background 90ms steps(2,end)}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--green);color:var(--green)}
[data-testid="stSidebar"] button{justify-content:flex-start;width:100%;border-radius:3px}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]{background:var(--paper);border:1px solid var(--hairline);color:var(--green);font-weight:650;box-shadow:none}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover{background:var(--card)}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]{background:transparent;border:1px solid transparent;color:var(--ink-soft)}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover{color:var(--ink);border-color:var(--hairline-soft)}
[data-testid="stFileUploaderDropzone"]{border:1px dashed var(--hairline);border-radius:3px;background:var(--card)}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--hairline-soft);border-radius:3px;overflow:hidden}
[data-testid="stMain"] a{color:var(--green)}
.guilloche{height:30px;margin:4px 0 18px;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='30'%3E%3Cpath d='M0 15 Q 17.5 3 35 15 T 70 15 T 105 15 T 140 15' fill='none' stroke='%231E5C46' stroke-width='1' opacity='.5'/%3E%3Cpath d='M0 15 Q 17.5 27 35 15 T 70 15 T 105 15 T 140 15' fill='none' stroke='%231B2A4A' stroke-width='1' opacity='.38'/%3E%3Cpath d='M0 22.5 Q 17.5 13 35 22.5 T 70 22.5 T 105 22.5 T 140 22.5' fill='none' stroke='%231B2A4A' stroke-width='.6' opacity='.22'/%3E%3C/svg%3E");background-repeat:repeat-x}
.brand{font-family:var(--serif);font-size:20px;font-weight:700;color:var(--ink);margin:12px 0 0;letter-spacing:.04em}
.brand-sub{font-size:10.5px;letter-spacing:2.2px;color:var(--ink-soft);margin:4px 0 22px}
.hero{padding:0;background:transparent;margin:0 0 22px}
.hero h1{color:var(--ink)!important;font-size:2.35rem!important;font-family:var(--serif)!important;max-width:760px;line-height:1.4!important;margin:14px 0 14px}
.hero p{max-width:680px;color:var(--ink-soft);font-size:15px;line-height:1.85;margin:0}
.voucher{padding:17px 20px;background:var(--card);border:1px solid var(--hairline-soft);border-top:1px solid var(--hairline);border-bottom:1px solid var(--hairline);border-radius:0;margin-bottom:0}
.voucher-num{font-family:var(--serif);color:var(--green);font-weight:700;font-size:13px;font-style:italic}
.voucher-title{font-family:var(--serif);font-weight:700;margin:9px 0 7px;font-size:16px;color:var(--ink)}
.voucher-copy{font-size:13px;color:var(--ink-soft);line-height:1.7}
.voucher-row{display:flex;gap:0;flex-wrap:wrap}
.voucher-row .voucher{flex:1 1 220px;border-left-width:0;margin-left:1px}
.voucher-row .voucher:first-child{border-left-width:1px;margin-left:0}
[data-testid="stExpander"],[data-testid="stExpanderDetails"]{border-radius:3px!important}
[data-testid="stForm"],[data-testid="stForm"]>div{border-radius:3px!important}
[data-testid="stNumberInput"],[data-testid="stNumberInput"]>div,[data-testid="stSelectbox"]>div>div,[data-testid="stRadio"] label,[data-testid="stTextInput"]>div>div{border-radius:3px!important}
[data-testid="stDataFrame-hover"]{border-radius:3px!important}
.stamp{display:inline-block;border:2px double var(--cinnabar);color:var(--cinnabar);border-radius:5px;padding:2px 10px;font-size:12.5px;font-weight:700;letter-spacing:.15em;transform:rotate(-2.5deg);font-family:var(--serif)}
.section-kicker{font-family:var(--serif);font-size:12.5px;font-weight:700;color:var(--ink);margin-bottom:6px;letter-spacing:.08em}
.section-kicker:before{content:"";display:inline-block;width:14px;height:1px;background:var(--green);vertical-align:middle;margin-right:8px}
.note{background:var(--paper-deep);border:1px solid var(--hairline-soft);border-radius:0;padding:13px 17px;color:var(--ink-soft);font-size:12.5px;line-height:1.7;margin:12px 0}
@media(max-width:700px){.hero h1{font-size:1.7rem!important}[data-testid="stMainBlockContainer"]{padding-top:4.6rem}.voucher-row{flex-direction:column}.voucher-row .voucher{border-left-width:1px}}
</style>''', unsafe_allow_html=True)

DEFAULTS = dict(page='开始使用', dataset=None, source_name=None, input_digest=None,
                result=None, base_scores=None, result_meta=None, selected_model=None,
                source_mode='使用演示数据', history=[])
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

# A replaced file with the same name must never inherit a previous result.
if st.session_state.result_meta:
    current = catalog.get(st.session_state.selected_model)
    if not current or current['digest'] != st.session_state.result_meta['model_digest']:
        clear_result()


@st.cache_data(show_spinner=False)
def demo_data(path, size, mtime_ns):
    return ui.demo_transactions(path, config.VAL_TIME_MAX, 1000)


def get_demo():
    path = Path(config.DATA_PATH)
    if not path.exists():
        raise ValueError('本机尚未配置示例数据。请在下方上传你自己的交易 CSV。')
    stat = path.stat()
    df = demo_data(str(path), stat.st_size, stat.st_mtime_ns)
    digest = ui.digest_bytes(df.to_csv(index=False).encode())
    return df, digest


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
    with st.spinner('正在检测交易，请稍候…'):
        started = time.perf_counter()
        base = ui.score_in_batches(df, entry['pkg'])
        duration = time.perf_counter() - started
    meta = dict(run_id=uuid.uuid4().hex[:12], model_name=entry['name'],
                model_file=st.session_state.selected_model, model_digest=entry['digest'],
                input_digest=st.session_state.input_digest, source_name=st.session_state.source_name,
                default_threshold=float(entry['pkg']['threshold']), duration=duration,
                created_at=time.strftime('%Y-%m-%d %H:%M:%S'), kind=entry['pkg']['kind'])
    st.session_state.base_scores = base
    st.session_state.result = ui.threshold_result(base, meta['default_threshold'])
    st.session_state.result_meta = meta
    st.session_state.history = (st.session_state.history + [dict(meta, n_rows=len(base))])[-20:]
    goto('检测结果')
    st.rerun()


def header(kicker, heading, subtitle):
    st.title(heading)
    st.caption(subtitle)


with st.sidebar:
    st.markdown('<div class="brand">交易守望</div><div class="brand-sub">TRANSACTION WATCH</div>', unsafe_allow_html=True)
    for name in ['开始使用', '交易检测', '检测结果', '研究资料', '使用帮助']:
        st.button(name, key=f'nav_{name}', type='primary' if st.session_state.page == name else 'secondary',
                  on_click=goto, args=(name,), width='stretch')
    st.divider()
    st.caption('当前工作区')
    st.markdown(f'**{len(catalog)} 个模型可用**')
    st.caption('本地处理 · 数据不上传第三方')
    if st.session_state.result_meta:
        st.caption(f'最近检测：{st.session_state.result_meta["created_at"][11:]}')
    st.markdown('<div class="note">用于毕业设计与研究。<br>可疑交易需要人工复核。</div>', unsafe_allow_html=True)

page = st.session_state.page
if page == '开始使用':
    st.markdown('<div class="guilloche"></div>', unsafe_allow_html=True)
    st.markdown('''<div class="hero"><h1>上传交易 CSV，<br>检测可疑交易。</h1><p>选择交易文件，让模型为每笔交易评分。筛出可疑记录、查看检测依据，再将结果下载保存。</p></div>''', unsafe_allow_html=True)
    a, b, _ = st.columns([1.4, 1.4, 3])
    if a.button('体验示例检测 →', type='primary', width='stretch'):
        try:
            df, digest = get_demo()
            set_dataset(df, digest, '演示样本 · 测试时间段前 1,000 笔')
            st.session_state.source_mode = '使用演示数据'
            if catalog:
                run_detection()
            else:
                st.error('暂无可用模型，请查看研究资料中的说明。')
        except Exception as exc:
            st.error(f'示例暂不可用：{exc}')
    b.button('上传我的交易', on_click=goto_upload, width='stretch')
    st.caption('示例来自本地数据的测试时间段，按时间取前 1,000 笔，不按标签挑选；仅用于熟悉操作。')
    st.write('')
    st.markdown('<div class="voucher-row">'
                '<div class="voucher"><div class="voucher-num">第一联</div><div class="voucher-title">准备交易数据</div><div class="voucher-copy">上传 CSV，或直接使用示例。页面会先检查格式。</div></div>'
                '<div class="voucher"><div class="voucher-num">第二联</div><div class="voucher-title">运行异常检测</div><div class="voucher-copy">选择模型后开始检测，使用验证集确定的默认阈值。</div></div>'
                '<div class="voucher"><div class="voucher-num">第三联</div><div class="voucher-title">复核与导出</div><div class="voucher-copy">优先看可疑记录。下载完整结果，保留模型与阈值信息。</div></div>'
                '</div>', unsafe_allow_html=True)
    left, right = st.columns([1.7, 1])
    with left, st.container(border=True):
        st.subheader('第一次使用，从示例开始')
        st.write('不需要手动输入 29 个匿名特征。点击“体验示例检测”，先看一份真实的检测结果，再替换成自己的文件。')
        st.caption('“可疑”是模型给出的复核提示；未标记也不代表交易已被证明安全。')
    with right, st.container(border=True):
        st.subheader('需要准备什么？')
        st.write('CSV 文件，包含 V1–V28 与 Amount。')
        st.caption('Time 和 Class 可选。没有 Class 也可以检测；有真实标签才展示效果指标。')
        st.button('查看文件格式与操作说明', on_click=goto, args=('使用帮助',))

elif page == '交易检测':
    header('DETECTION WORKSPACE', '开始一批交易检测', '按顺序完成下面两步。无需先去其他页面登记数据或手动加载模型。')
    left, right = st.columns([1.7, 1], gap='large')
    with left, st.container(border=True):
        st.markdown('<div class="section-kicker">01 · 准备数据</div>', unsafe_allow_html=True)
        mode = st.radio('数据来源', ['使用演示数据', '上传 CSV'], key='source_mode', horizontal=True)
        ready = False
        if mode == '使用演示数据':
            try:
                df, digest = get_demo()
                set_dataset(df, digest, '演示样本 · 测试时间段前 1,000 笔')
                st.caption('固定的时间段样本，不去重、不挑选标签，保留原始 CSV 行号。该样本的指标不代表完整测试集成绩。')
                ready = True
            except Exception as exc:
                st.warning(str(exc))
        else:
            uploaded = st.file_uploader('选择交易 CSV', type=['csv'], help='UTF-8 编码；必填 V1–V28、Amount。', key='transaction_file')
            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    digest = ui.digest_bytes(raw)
                    if st.session_state.input_digest != digest:
                        candidate = ui.read_transactions(raw)
                        set_dataset(candidate, digest, uploaded.name)
                    ready = True
                except Exception as exc:
                    st.error(f'文件未通过检查：{exc}')
                    st.caption('当前文件不能检测；上一批结果仍可在“检测结果”查看。')
            else:
                st.caption('上传前可在“使用帮助”下载示例 CSV。文件只在本机处理。')
        if ready:
            df = st.session_state.dataset
            st.success(f'数据已准备好 · {len(df):,} 笔交易')
            entry_now = catalog.get(st.session_state.selected_model)
            if entry_now:
                shift_note = ui.monitor_shift(df, entry_now['pkg'])
                if shift_note:
                    st.warning(shift_note)
            st.caption(f'当前文件：{st.session_state.source_name} ｜ {"含真实标签，可计算检测指标" if "Class" in df else "无标签，可正常检测"}')
            preview_cols = [c for c in ['_source_row', 'Time', 'Amount', 'Class'] if c in df]
            st.dataframe(df[preview_cols].head(5).rename(columns={'_source_row': 'CSV 行号', 'Time':'相对时间', 'Amount':'金额', 'Class':'真实标签'}), hide_index=True, width='stretch')
            with st.expander('查看匿名特征预览'):
                st.dataframe(df[features.FEATURE_COLS].head(5), hide_index=True, width='stretch')
    with right, st.container(border=True):
        st.markdown('<div class="section-kicker">02 · 选择检测模型</div>', unsafe_allow_html=True)
        if catalog:
            selected = st.selectbox('检测模型', list(catalog), key='model_choice', on_change=change_model,
                index=list(catalog).index(st.session_state.selected_model),
                format_func=lambda k: catalog[k]['name'] + (' · 推荐体验' if k == recommended else ''))
            entry, pkg = catalog[selected], catalog[selected]['pkg']
            descriptions = {'lof':'比较交易与邻近样本的差异，寻找局部异常。',
                            'lr':'利用已标注的正常与欺诈交易训练，作为监督参照。',
                            'pca_recon':'用正常交易学到的主成分重构每笔交易，重构误差越大越可疑。仅使用 V1–V28 特征。',
                            'pca_whitened':'主成分重构误差，各特征残差除以其训练标准差（逐特征残差标准化）。仅使用 V1–V28 特征。'}
            st.write(descriptions.get(pkg['kind'], '通过随机切分寻找更容易被隔离的异常交易。'))
            st.caption('推荐依据：已保存异常模型的验证集 AP，不依据这批数据的标签。')
            st.metric('默认判定阈值', f'{pkg["threshold"]:.6f}')
            st.caption('先使用默认值。完成检测后，可在高级设置中探索误报与漏报的取舍。')
            st.button('开始检测 →', type='primary', disabled=not ready, width='stretch', on_click=None, key='run_detect')
            if st.session_state.run_detect:
                try:
                    run_detection()
                except Exception as exc:
                    st.error(f'检测未完成：{exc}')
        else:
            st.warning('没有兼容的模型包。请先按项目说明生成模型。')
    if model_errors:
        with st.expander('未加载的模型说明'):
            for msg in model_errors:
                st.write(msg)

elif page == '检测结果':
    meta, res = st.session_state.result_meta, st.session_state.result
    if res is None:
        header('RESULTS', '还没有检测结果', '先选一份数据并运行检测，结果会在这里展示。')
        st.button('去开始检测 →', type='primary', on_click=goto, args=('交易检测',))
    else:
        header('DETECTION REPORT', '这批交易，有哪些值得关注？', f'{meta["source_name"]} · {meta["model_name"]} · {meta["created_at"]}')
        with st.expander('高级设置 · 调整本次判定阈值'):
            st.caption('阈值越低，通常标记越多。这里只改变本次结果，不训练模型，也不改写正式实验阈值。')
            with st.form('threshold_form'):
                tau = st.number_input('本次阈值', value=float(res['threshold'].iloc[0]), format='%.8f', key=f'tau_{meta["run_id"]}')
                b1, b2 = st.columns(2)
                apply = b1.form_submit_button('应用阈值', width='stretch')
                reset = b2.form_submit_button('恢复模型默认值', width='stretch')
            if apply or reset:
                try:
                    actual = meta['default_threshold'] if reset else tau
                    st.session_state.result = ui.threshold_result(st.session_state.base_scores, actual)
                    # Clear form widget on next rerun, so reset displays the true value.
                    del st.session_state[f'tau_{meta["run_id"]}']
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            st.caption(f'模型默认阈值：{meta["default_threshold"]:.8f}；不会按当前批次的分数范围裁剪。')
        alerts = int(res['is_suspicious'].sum())
        cards = st.columns(4)
        cards[0].metric('已检测交易', f'{len(res):,}')
        cards[1].metric('建议复核', f'{alerts:,}')
        cards[2].metric('告警占比', f'{alerts/len(res):.2%}')
        cards[3].metric('模型评分耗时', f'{meta["duration"]:.2f} 秒')
        st.caption(f'当前阈值 {res["threshold"].iloc[0]:.8f} · 分数越高越异常 · 可疑标记不等于已确认欺诈')
        review, distribution, performance = st.tabs(['交易复核', '分数分布', '检测效果'])
        with review:
            c1, c2 = st.columns([2, 1])
            filt = c1.radio('显示记录', ['仅看可疑', '全部交易', '未标记交易'], horizontal=True)
            order = c2.selectbox('排序方式', ['异常分数从高到低', '原始行号'])
            subset = res[res['is_suspicious']] if filt == '仅看可疑' else (res[~res['is_suspicious']] if filt == '未标记交易' else res)
            subset = subset.sort_values('anomaly_score', ascending=False, kind='stable') if order.startswith('异常') else subset.sort_values('_source_row')
            if len(subset):
                view = subset[['_source_row','Amount','anomaly_score','is_suspicious']].copy()
                view['is_suspicious'] = view['is_suspicious'].map({True:'建议复核',False:'未标记'})
                if 'Class' in subset:
                    view['Class'] = subset['Class'].map({0:'正常标签',1:'欺诈标签'})
                view = view.rename(columns={'_source_row':'CSV 行号','Amount':'交易金额','anomaly_score':'异常分数','is_suspicious':'检测建议','Class':'真实标签'})
                st.dataframe(view.head(500), hide_index=True, width='stretch',
                             column_config={'异常分数':st.column_config.NumberColumn(format='%.6f'), '交易金额':st.column_config.NumberColumn(format='%.2f')})
                st.caption(f'共 {len(subset):,} 笔，表格最多展示前 500 笔。下载文件包含本批全部交易。')
                with st.expander('查看某笔交易的特征与判定依据'):
                    row_id = st.selectbox('选择 CSV 行号', subset['_source_row'].head(500).tolist())
                    row = subset.loc[subset['_source_row'] == row_id].iloc[0]
                    st.write(f'该笔异常分数为 {row.anomaly_score:.6f}，本次阈值为 {row.threshold:.6f}。')
                    cur_entry = catalog.get(st.session_state.selected_model)
                    if cur_entry and cur_entry['pkg']['kind'] in ('pca_recon', 'pca_whitened'):
                        try:
                            exp = predict.explain_row(row, cur_entry['pkg'], top_k=3)
                            if exp:
                                dims = '、'.join(f'{name}（标准化残差 {val:+.1f}）' for name, val in exp)
                                verdict = '异常分数超过模型阈值，建议复核' if row.is_suspicious else '低于阈值，未标记'
                                st.markdown(f'**检测理由**：重构偏差最大的维度为 {dims}；{verdict}。')
                                st.caption('V1–V28 是匿名特征：以上只说明"该维度偏离正常交易的重构模式"，不代表异地消费、设备异常等真实业务原因；异常分数不是欺诈概率。')
                        except Exception:
                            pass
                    st.caption('匿名特征没有可还原的业务含义；以下值仅供研究对照，不能解释为具体欺诈原因。')
                    st.dataframe(pd.DataFrame({'特征':features.FEATURE_COLS,'数值':[row[c] for c in features.FEATURE_COLS]}), hide_index=True, height=220)
            else:
                st.info('当前筛选下没有交易。可切换“全部交易”查看本批记录。')
        with distribution:
            counts, edges = np.histogram(res['anomaly_score'], bins=35)
            hist = pd.DataFrame({'分数':edges[:-1], '右边界':edges[1:], '交易数':counts})
            bars = alt.Chart(hist).mark_bar(color='#1E5C46', opacity=.85).encode(x=alt.X('分数:Q',bin='binned'),x2='右边界:Q',y='交易数:Q',tooltip=['分数','交易数'])
            rule = alt.Chart(pd.DataFrame({'阈值':[float(res.threshold.iloc[0])]})).mark_rule(color='#B3372B',strokeDash=[6,4],strokeWidth=2).encode(x='阈值:Q',tooltip=['阈值'])
            st.altair_chart((bars+rule).properties(height=300), width='stretch')
            st.caption('朱砂虚线为本次阈值。异常分数不是已校准的欺诈概率，不同模型之间也不应直接比较数值大小。')
        with performance:
            if 'Class' not in res:
                st.info('本批未提供 Class 真实标签，因此只展示异常筛查结果，不计算精确率或召回率。')
            else:
                y = pd.to_numeric(res['Class']).to_numpy()
                m = evaluate.metrics_at(y, res.anomaly_score.to_numpy(), float(res.threshold.iloc[0]))
                cols = st.columns(3)
                cols[0].metric('精确率', f'{m["precision"]:.1%}' if m['alerts'] else '不适用')
                cols[1].metric('召回率', f'{m["recall"]:.1%}' if y.sum() else '不适用')
                cols[2].metric('AP · 排序质量', f'{evaluate.ap(y,res.anomaly_score):.4f}' if 0 < y.sum() < len(y) else '不适用')
                st.caption('精确率：被标记的交易中有多少真的为欺诈。召回率：真实欺诈中找到了多少。AP：在各阈值下衡量排序质量。')
                confusion = pd.DataFrame([[m['TP'],m['FN']],[m['FP'],m['TN']]],index=['真实欺诈','真实正常'],columns=['建议复核','未标记'])
                st.dataframe(confusion, width='stretch')
                st.caption('这里只评价当前这批带标签数据；演示样本结果不能代替完整测试集成绩。')
        st.divider()
        a,b = st.columns([1,2])
        a.download_button('下载本批完整结果 CSV', data=ui.export_bytes(res,meta['run_id'],meta['input_digest'],meta['model_digest']),file_name=f'transactions_{meta["run_id"]}.csv',mime='text/csv',type='primary',width='stretch')
        b.button('继续检测另一批交易 →', on_click=goto,args=('交易检测',))
        with st.expander('本次运行信息'):
            st.json(dict(meta, effective_threshold=float(res.threshold.iloc[0])))

elif page == '研究资料':
    header('MODEL & EXPERIMENTS', '模型与实验资料', '了解当前可检测的模型，以及实验产物的来源。这个页面不会启动训练。')
    if catalog:
        rows = []
        for filename, entry in catalog.items():
            pkg=entry['pkg']
            rows.append({'模型':entry['name'], '训练设定':'监督学习' if pkg['kind']=='lr' else '正常样本训练',
                         '特征数':len(pkg['feature_names']),'验证集 AP':pkg.get('val_metrics',{}).get('ap'),
                         '默认阈值':pkg['threshold'],'模型文件':filename})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.info('PCA(仅V特征) 已接入检测：模型包 pca_v_seed42.joblib，28 维特征契约（上传文件仍按 29 列校验，Amount 列对 PCA 仅作展示）。')
    with st.expander('查看已保存的实验记录', expanded=True):
        runs, incomplete = ui.completed_runs(config.RUNS_DIR)
        st.caption('仅列出有结果表、摘要及一致性通过记录的运行；已有一致性检查不等于全部模型均完成验收。')
        if runs:
            run = st.selectbox('实验运行目录', runs, format_func=lambda p:p.name)
            files=sorted((run/'results').glob('*.csv'))
            if files:
                f=st.selectbox('结果表',files,format_func=lambda p:p.stem)
                st.caption('文件中的指标来自该次实验，和当前演示检测结果分别展示。')
                try:
                    st.dataframe(pd.read_csv(f),hide_index=True,width='stretch')
                    st.download_button('下载这张实验结果表',f.read_bytes(),file_name=f.name,mime='text/csv')
                except Exception as exc:
                    st.warning(f'无法读取该结果表：{exc}')
            else:
                st.warning('这个目录没有结果 CSV，不能视为完整实验。')
        else:
            st.caption('尚无可读取的实验运行目录。')
        if incomplete:
            st.caption(f'另有 {len(incomplete)} 个目录未满足上述完成条件，未纳入结果选择。原文件保留。')
    st.caption('正式训练与评价使用项目脚本。完整数据处理、模型拟合和演示检测是不同操作，请参照 README。')

elif page == '使用帮助':
    header('QUICK GUIDE', '三步完成第一次检测', '不需要了解所有算法参数，也可以使用这个工作台。')
    for title, text in [('1　先试示例','回到“开始使用”，点击“体验示例检测”。系统会加载已训练模型并运行本地示例。'),
                        ('2　换成你的数据','进入“交易检测”，选择“上传 CSV”。检查通过后选择模型，点击“开始检测”。'),
                        ('3　看结果并下载','在“交易复核”先看可疑记录。查看图表与带标签效果，再下载完整 CSV。')]:
        with st.container(border=True):
            st.subheader(title);st.write(text)
    with st.expander('CSV 到底应该长什么样？',expanded=True):
        st.write('每行是一笔交易。必填列：V1 到 V28，以及 Amount。Time、Class 可选。Class=1 表示真实欺诈，Class=0 表示真实正常，它不是模型输入。')
        st.caption('这些模型需要原始数据约定的匿名特征，只有姓名、卡号和金额的普通账单不能直接使用。不要用零值随意补齐缺失特征。')
        try:
            df,_=get_demo()
            sample=df.head(5).drop(columns=['_source_row','Class'],errors='ignore')
            st.download_button('下载可检测的示例 CSV（不含标签）',sample.to_csv(index=False).encode('utf-8-sig'),file_name='transactions_example.csv',mime='text/csv')
        except Exception:
            st.caption('本地示例数据尚未配置。')
    with st.expander('什么是阈值？为什么不能把分数当概率？'):
        st.write('分数达到阈值就会被标记。默认阈值由验证集选定，和当前上传批次的最大最小分数无关。降低阈值通常会增加告警，也可能增加误报。不同算法的分数刻度不同；本系统不将异常分数解释成欺诈概率。')
    with st.expander('数据会上传到哪里？结果如何保存？'):
        st.write('模型与数据在本机处理。检测结果留在当前浏览器会话；关闭或刷新会话后可能清空，请使用下载按钮保存。这里不会修改训练数据、模型包或正式实验结果，也不会自动写入历史业务数据库。')
    with st.expander('没有可用模型或示例时怎么办？'):
        st.write('确认项目 models/ 文件夹中存在本项目训练的可信模型包，并按 README 配置本地数据路径。不要加载来源不明的序列化模型。')
