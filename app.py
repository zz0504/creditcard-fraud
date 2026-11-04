# -*- coding: utf-8 -*-
"""检测系统界面（app.py）：Streamlit + SQLite。

启动：cd creditcard_fraud && streamlit run app.py
页面：数据导入 / 模型管理 / 交易检测 / 结果分析
纪律：界面刷新不触发训练；只加载本地训练的模型包；训练流程不读取测试标签。

v1.1 修复（优化方案 §二.2 / §三.1 / §三.3）：
- 数据导入：validate(原始) → cast(int)；以内容摘要为键，仅当文件变化才重新处理；
  无效上传不覆盖已加载的有效状态；按钮更名「核验并登记数据集」；上传文件记录真实
  内容 SHA-256；去重状态跨页面重跑保持稳定；
- 交易检测：评分缓存键 = 输入内容摘要 + 模型包；调阈值/导出模型调用 0 次；
  threshold 与 is_suspicious 经 predict.apply_threshold 原子更新，页面、图表、
  导出与运行记录引用同一对象；区分「模型默认阈值」与「本次演示阈值」；
- 单笔检测：显式拒绝空字段；负金额由 check_columns 拦截；
- 结果分析：读取原子更新后的阈值；无正样本时不展示 AP。
"""

import hashlib
import os
import sqlite3
import time
import uuid

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import data
import evaluate
import features
import predict

st.set_page_config(page_title="信用卡欺诈异常检测系统", page_icon="🛡", layout="wide")

# ---------------- 主题：深空监控指挥舱（FUI/HUD） ----------------
TECH_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Rajdhani:wght@500;600;700&display=swap');

:root {
  --hud-bg: #070b16;
  --hud-panel: rgba(16, 26, 51, .82);
  --hud-line: rgba(56, 189, 248, .22);
  --cyan: #00e5ff;
  --cyan-soft: #67e8f9;
  --violet: #8b5cf6;
  --amber: #fbbf24;
  --ink: #dbe7ff;
  --ink-dim: #8fa8cf;
  --mono: "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  --disp: "Orbitron", "PingFang SC", sans-serif;
}

/* 底层氛围：深空渐变 + 扫描网格 */
.stApp {
  background:
    radial-gradient(1100px 520px at 85% -8%, rgba(0, 229, 255, .09), transparent 60%),
    radial-gradient(900px 520px at -8% 108%, rgba(139, 92, 246, .11), transparent 55%),
    var(--hud-bg);
  color: var(--ink);
}
.stApp::before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(56, 189, 248, .04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56, 189, 248, .04) 1px, transparent 1px);
  background-size: 44px 44px;
}
.main .block-container { z-index: 1; padding-top: 2.2rem; }
[data-testid="stHeader"] { background: transparent; }

/* 顶部流动扫描光带 */
.hud-topbar {
  position: fixed; top: 0; left: 0; right: 0; height: 3px; z-index: 999;
  background: linear-gradient(90deg, transparent, var(--cyan), var(--violet), transparent);
  background-size: 200% 100%;
  animation: hud-scan 6s linear infinite;
  box-shadow: 0 0 14px rgba(0, 229, 255, .55);
}
@keyframes hud-scan { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }

/* 标题 */
h1 {
  font-family: var(--disp);
  background: linear-gradient(92deg, #67e8f9 10%, #818cf8 55%, #c084fc 95%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  letter-spacing: 1.5px; margin-bottom: .4rem;
}
h2, h3 { color: #9fb6e8; letter-spacing: .5px; }
hr { border-color: var(--hud-line); }

/* 侧栏：暗舱 + 右缘霓虹 */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0a1226 0%, #080d1c 100%);
  border-right: 1px solid rgba(0, 229, 255, .22);
  box-shadow: 1px 0 28px rgba(0, 229, 255, .06);
}
[data-testid="stSidebar"] * { color: #c9d7f2; }

/* 侧栏模块化导航 */
.hud-nav-header {
  font-family: var(--mono); font-size: .7rem; letter-spacing: 3px;
  color: #5f7bab; text-transform: uppercase;
  border-bottom: 1px solid var(--hud-line);
  padding-bottom: 8px; margin: 4px 0 14px;
}
[data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100%; }
[data-testid="stSidebar"] [data-testid="stElementContainer"] button[data-testid^="stBaseButton-"] {
  width: 100%; display: flex; align-items: center; justify-content: flex-start;
  text-align: left; font-family: var(--mono); font-size: .92em; letter-spacing: 1.5px;
  color: #9fb6e8;
  background: linear-gradient(180deg, rgba(16, 26, 50, .75), rgba(10, 16, 33, .75));
  border: 1px solid rgba(56, 189, 248, .16);
  border-left: 3px solid rgba(56, 189, 248, .35);
  border-radius: 6px; padding: 11px 14px; margin-bottom: 8px;
  transition: all .22s ease;
}
[data-testid="stSidebar"] button[data-testid^="stBaseButton-"]:hover {
  border-color: rgba(0, 229, 255, .45); border-left-color: var(--cyan);
  color: #cfe9ff; box-shadow: 0 0 14px rgba(0, 229, 255, .15); transform: none;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  border-color: rgba(0, 229, 255, .55); border-left: 3px solid var(--cyan);
  background: linear-gradient(90deg, rgba(0, 229, 255, .14), rgba(16, 26, 50, .8) 55%);
  color: #d6f6ff;
  box-shadow: 0 0 18px rgba(0, 229, 255, .18), inset 0 0 24px rgba(0, 229, 255, .05);
}
.hud-nav-status {
  font-family: var(--mono); font-size: .74rem; letter-spacing: 2px;
  color: var(--cyan-soft); margin-top: 8px; padding: 8px 12px;
  border: 1px dashed rgba(0, 229, 255, .35); border-radius: 6px;
  text-shadow: 0 0 10px rgba(0, 229, 255, .35);
}

/* 指标卡：HUD 角标面板 */
[data-testid="stMetric"] {
  position: relative; overflow: hidden;
  background: linear-gradient(180deg, rgba(18, 30, 58, .88), rgba(10, 16, 33, .88));
  border: 1px solid var(--hud-line); border-radius: 4px;
  padding: 16px 18px 14px;
  transition: box-shadow .25s ease, border-color .25s ease;
}
[data-testid="stMetric"]:hover {
  border-color: rgba(0, 229, 255, .55);
  box-shadow: 0 0 22px rgba(0, 229, 255, .18), inset 0 0 30px rgba(0, 229, 255, .04);
}
[data-testid="stMetric"]::before {
  content: ""; position: absolute; top: 0; left: 0; width: 14px; height: 14px;
  border-top: 2px solid var(--cyan); border-left: 2px solid var(--cyan); opacity: .8;
}
[data-testid="stMetric"]::after {
  content: ""; position: absolute; bottom: 0; right: 0; width: 14px; height: 14px;
  border-bottom: 2px solid var(--violet); border-right: 2px solid var(--violet); opacity: .8;
}
[data-testid="stMetricLabel"] {
  color: var(--ink-dim); text-transform: uppercase; letter-spacing: 2px; font-size: .72rem;
}
[data-testid="stMetricValue"] {
  font-family: var(--mono); color: var(--cyan-soft);
  text-shadow: 0 0 16px rgba(0, 229, 255, .4); letter-spacing: .5px;
}

/* 按钮：能量注入 */
.stButton > button {
  background: linear-gradient(135deg, rgba(0, 229, 255, .13), rgba(139, 92, 246, .15));
  color: #9fe8ff; border: 1px solid rgba(0, 229, 255, .45); border-radius: 8px;
  font-weight: 600; letter-spacing: 1px; transition: all .22s ease;
}
.stButton > button:hover {
  border-color: var(--cyan); color: #d6f6ff;
  box-shadow: 0 0 18px rgba(0, 229, 255, .35); transform: translateY(-1px);
}
.stButton > button:disabled { opacity: .4; box-shadow: none; }

/* 上传区：虚空闸门 */
[data-testid="stFileUploaderDropzone"] {
  background: rgba(11, 18, 36, .6);
  border: 1.5px dashed rgba(56, 189, 248, .4); border-radius: 10px;
  transition: all .25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--cyan); box-shadow: 0 0 16px rgba(0, 229, 255, .22);
}

/* Tabs（含新版 Streamlit 无 data-baseweb 属性的回退） */
[data-baseweb="tab-list"], [role="tablist"] { border-bottom: 1px solid var(--hud-line); gap: 4px; }
[data-baseweb="tab"], [role="tab"] {
  color: #9fb6e8 !important; border-radius: 8px 8px 0 0; padding: 6px 18px;
}
[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] {
  color: var(--cyan) !important;
}
[data-baseweb="tab-highlight"], [data-testid="stTabHighlight"] {
  background: var(--cyan) !important; height: 2px;
  box-shadow: 0 0 10px rgba(0, 229, 255, .8);
}

/* 滑块（阈值控制，role 选择器兼容新版） */
[data-baseweb="slider"] [role="slider"], [data-testid="stSlider"] [role="slider"] {
  background: var(--cyan); border-color: #0a0f1e;
  box-shadow: 0 0 12px rgba(0, 229, 255, .7);
}

/* 侧栏导航 hover（新版 radio 结构） */
label[data-testid="stRadioOption"]:hover { color: var(--cyan-soft); }

/* 数据表 / 提示 / 代码 */
[data-testid="stDataFrame"] {
  border: 1px solid var(--hud-line); border-radius: 10px; overflow: hidden;
}
[data-testid="stTable"] {
  background: rgba(13, 21, 42, .72); border: 1px solid var(--hud-line); border-radius: 10px;
}
[data-testid="stAlert"] {
  background: rgba(13, 21, 42, .82); border: 1px solid rgba(0, 229, 255, .3);
  border-radius: 8px; backdrop-filter: blur(4px);
}
[data-testid="stCodeBlock"] pre {
  background: #0a1122 !important; border: 1px solid var(--hud-line); border-radius: 8px;
}
[data-testid="stCaption"], .stCaption { color: #7d93bd; }
.stMarkdown table { color: var(--ink); }

/* 滚动条 */
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: #0a0f1e; }
::-webkit-scrollbar-thumb { background: #1c2a4a; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #28407a; }
</style>
"""
st.markdown(TECH_CSS + '<div class="hud-topbar"></div>', unsafe_allow_html=True)

# 图表配套暗色主题
plt.rcParams.update({
    "figure.facecolor": "#0d1526", "axes.facecolor": "#0d1526",
    "axes.edgecolor": "#27406e", "axes.labelcolor": "#cfe3ff",
    "text.color": "#cfe3ff", "xtick.color": "#8fa8cf", "ytick.color": "#8fa8cf",
    "grid.color": "#1a2a4d", "font.sans-serif": ["PingFang SC", "Heiti TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
})


# ---------------- SQLite ----------------

def db_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS datasets
                    (sha256 TEXT, n_rows INTEGER, n_fraud INTEGER, imported_at TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS runs
                    (run_id INTEGER PRIMARY KEY AUTOINCREMENT, model_version TEXT,
                     threshold REAL, n_rows INTEGER, n_alerts INTEGER,
                     output_path TEXT, created_at TEXT)""")
    return conn


def record_run(model_version, threshold, n_rows, n_alerts, output_path):
    with db_conn() as conn:
        conn.execute("INSERT INTO runs(model_version, threshold, n_rows, n_alerts, output_path, created_at) VALUES (?,?,?,?,?,?)",
                     (model_version, threshold, n_rows, n_alerts, output_path, time.strftime("%Y-%m-%d %H:%M:%S")))


def record_dataset(sha, n_rows, n_fraud):
    with db_conn() as conn:
        conn.execute("INSERT INTO datasets(sha256, n_rows, n_fraud, imported_at) VALUES (?,?,?,?)",
                     (sha, n_rows, n_fraud, time.strftime("%Y-%m-%d %H:%M:%S")))


# ---------------- 会话状态 ----------------

_defaults = dict(df=None, pkg=None, result=None, page="数据导入",
                 data_key=None, deduped=False,      # 数据导入：内容键 + 去重状态
                 pkg_id=None, score_cache=None)     # 交易检测：模型标识 + 评分缓存
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------- 侧栏：模块化导航 ----------------

NAV_MODULES = [("01", "📦", "数据导入"), ("02", "🧠", "模型管理"),
               ("03", "🎯", "交易检测"), ("04", "📊", "结果分析")]

st.sidebar.markdown('<div class="hud-nav-header">◈ SYSTEM MODULES</div>',
                    unsafe_allow_html=True)
for _idx, _icon, _name in NAV_MODULES:
    if st.sidebar.button(f"{_idx}  {_icon}  {_name}", key=f"nav_{_name}",
                         type="primary" if st.session_state.page == _name else "secondary"):
        st.session_state.page = _name
        st.rerun()  # 重渲染导航，使激活态立即指向新模块
st.sidebar.markdown(f'<div class="hud-nav-status">▸ ACTIVE · {st.session_state.page}</div>',
                    unsafe_allow_html=True)
st.sidebar.caption("教学与研究原型：输出供人工复核的可疑交易提示，不接入真实支付清算。")
page = st.session_state.page


# ---------------- 数据导入 ----------------

if page == "数据导入":
    st.title("数据导入")
    up = st.file_uploader("上传 CSV（须含 Time、V1–V28、Amount、Class）", type="csv")
    use_default = st.checkbox("或使用本地默认数据集 creditcard.csv", value=True)
    try:
        if up is not None:
            if up.size == 0:
                st.error("文件为空，请重新上传。")
            else:
                key = "upload:sha256:" + hashlib.sha256(up.getbuffer()).hexdigest()
                if st.session_state.data_key != key:  # 内容变化才重新处理
                    df_raw = pd.read_csv(up)
                    report = data.validate(df_raw)  # 原始值校验（先于任何 cast）
                    if report["ok"]:
                        df_raw["Class"] = pd.to_numeric(df_raw["Class"]).astype(int)
                        st.session_state.df = df_raw
                        st.session_state.data_key = key
                        st.session_state.deduped = False
                        st.session_state.result = None
                    else:
                        st.error("数据核验未通过（不覆盖当前已加载数据）：")
                        st.code("\n".join(report["problems"]))
        elif use_default:
            if os.path.exists(config.DATA_PATH):
                st_ = os.stat(config.DATA_PATH)
                key = f"default:{config.DATA_PATH}|{st_.st_size}|{int(st_.st_mtime)}"
                if st.session_state.data_key != key:
                    df_raw = pd.read_csv(config.DATA_PATH)
                    report = data.validate(df_raw)
                    if report["ok"]:
                        df_raw["Class"] = pd.to_numeric(df_raw["Class"]).astype(int)
                        st.session_state.df = df_raw
                        st.session_state.data_key = key
                        st.session_state.deduped = False
                        st.session_state.result = None
                    else:
                        st.error("数据核验未通过：")
                        st.code("\n".join(report["problems"]))
            else:
                st.warning(f"未找到默认数据集 {config.DATA_PATH}")

        if st.session_state.df is not None:
            df = st.session_state.df
            c1, c2, c3 = st.columns(3)
            c1.metric("记录数", f"{len(df):,}")
            c2.metric("欺诈 (Class=1)", f"{int(df['Class'].sum()):,}")
            c3.metric("欺诈占比", f"{df['Class'].mean()*100:.4f}%")
            st.write("**金额分布**", df["Amount"].describe().round(2))
            if st.button("核验并登记数据集（全字段去重保留首条）",
                         disabled=st.session_state.deduped):
                if up is not None:
                    sha = hashlib.sha256(up.getbuffer()).hexdigest()
                else:
                    sha = data.sha256_of(config.DATA_PATH)
                df2, rep = data.dedup_keep_first(df)
                record_dataset(sha, rep["n_after"], rep["fraud_after"])
                st.session_state.df = df2
                st.session_state.deduped = True
                st.success(f"去重完成：{rep['n_before']} → {rep['n_after']}（移除 {rep['removed']} 条，"
                           f"欺诈 {rep['fraud_before']} → {rep['fraud_after']}），"
                           f"已登记到 SQLite（SHA-256 {sha[:16]}...）。")
            if st.session_state.deduped:
                st.caption("数据集已核验并登记；正式训练通过 python experiments.py 执行，本页面不触发训练。")
    except Exception as e:  # 解析失败等
        st.error(f"读取失败：{e}")


# ---------------- 模型管理 ----------------

elif page == "模型管理":
    st.title("模型管理")
    pkgs = sorted(f for f in os.listdir(config.MODELS_DIR) if f.endswith(".joblib")) if os.path.exists(config.MODELS_DIR) else []
    if not pkgs:
        st.warning("models/ 下暂无模型包，请先运行: python experiments.py")
    else:
        rows = []
        for f in pkgs:
            p = predict.load_model(os.path.join(config.MODELS_DIR, f))
            rows.append(dict(文件=f, 算法=p["kind"], 训练范围=p["train_scope"], 种子=p["seed"],
                             配置=str(p["config"]), 阈值=round(p["threshold"], 4),
                             log1p金额=p["log_amount"], 验证集AP=round(p["val_metrics"]["ap"], 4),
                             sklearn=p["sklearn_version"], 创建时间=p["created_at"]))
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        sel = st.selectbox("选择当前模型", pkgs)
        if st.button("加载选中模型包"):
            st.session_state.pkg = predict.load_model(os.path.join(config.MODELS_DIR, sel))
            st.session_state.pkg_id = sel
            st.session_state.score_cache = None  # 换模型使评分缓存失效
            st.session_state.result = None
            st.success(f"已加载 {sel}（特征 {len(st.session_state.pkg['feature_names'])} 个，"
                       f"阈值 {st.session_state.pkg['threshold']:.4f}）")


# ---------------- 交易检测 ----------------

elif page == "交易检测":
    st.title("交易检测")
    if st.session_state.pkg is None:
        st.info("请先在「模型管理」加载模型包。")
    else:
        pkg = st.session_state.pkg
        tab_batch, tab_single = st.tabs(["批量检测", "单笔检测"])

        with tab_batch:
            f = st.file_uploader("上传待检测 CSV（须含 V1–V28 与 Amount；Time/Class 可选）", type="csv")
            if f is not None:
                if f.size == 0:
                    st.error("文件为空，请重新上传。")
                else:
                    try:
                        dfp = pd.read_csv(f)
                        predict.check_columns(dfp)  # v1.1：缺列/非有限/负金额/非法 Class

                        # —— 评分缓存：键 = 输入内容摘要 + 模型包标识 ——
                        digest = hashlib.sha256(f.getbuffer()).hexdigest()
                        cache = st.session_state.score_cache
                        if (cache is not None and cache["digest"] == digest
                                and cache["pkg_id"] == st.session_state.pkg_id):
                            res_base = cache["res"]  # 复用评分：模型调用 0 次
                        else:
                            res_base = predict.score_dataframe(dfp, pkg)
                            st.session_state.score_cache = dict(digest=digest,
                                                                pkg_id=st.session_state.pkg_id,
                                                                res=res_base)

                        smin = float(res_base["anomaly_score"].min())
                        smax = float(res_base["anomaly_score"].max())
                        default_tau = float(min(max(pkg["threshold"], smin), smax))
                        if smax > smin:
                            tau = st.slider("判定阈值（默认模型包验证集阈值）",
                                            smin, smax, default_tau)
                        else:
                            tau = smax
                            st.info(f"全部样本分数相同（{smax:.6f}），阈值固定。")

                        # —— 原子更新：threshold 与 is_suspicious 一起写入同一结果对象 ——
                        res = predict.apply_threshold(res_base, tau)
                        st.session_state.result = res
                        st.caption(f"模型默认阈值 {pkg['threshold']:.4f}｜本次演示阈值 {tau:.4f}"
                                   "（演示调整不改写正式实验模型包）")

                        n_alert = int(res["is_suspicious"].sum())
                        c1, c2, c3 = st.columns(3)
                        c1.metric("检测笔数", f"{len(res):,}")
                        c2.metric("可疑告警", f"{n_alert:,}")
                        c3.metric("告警占比", f"{n_alert/len(res)*100:.2f}%")
                        show = res.sort_values("anomaly_score", ascending=False)
                        cols = [c for c in ("anomaly_score", "is_suspicious", "Amount", "Time", "Class")
                                if c in show.columns]
                        st.dataframe(show[cols].head(200), use_container_width=True)

                        if st.button("导出结果 CSV 并记录运行"):
                            # v1.1：导出复用当前评分与阈值，不再重复调用模型
                            fname = f"detect_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.csv"
                            out = os.path.join(config.OUTPUTS_DIR, "detected", fname)
                            predict.export_csv(res, out)
                            record_run(f"{pkg['kind']}-{pkg['config']}-seed{pkg['seed']}", tau,
                                       len(res), n_alert, out)
                            st.success(f"已导出并登记：{out}")
                    except ValueError as e:
                        st.error(f"检测失败：{e}")
                    except Exception as e:
                        st.error(f"读取失败：{e}")

        with tab_single:
            st.caption("粘贴完整匿名特征行（29 个数值：V1–V28 与 Amount，逗号分隔；也可为 31 列含 Time 与 Class）")
            txt = st.text_area("特征行", height=100,
                               placeholder="-1.3598,-0.0728,...,149.62")
            if st.button("单笔评分") and txt.strip():
                try:
                    parts = txt.replace("\n", "").split(",")
                    if any(not p.strip() for p in parts):
                        raise ValueError("存在空字段（连续逗号或首尾缺值），请补全 29/31 个数值")
                    vals = [float(p) for p in parts]
                    if len(vals) == len(features.FEATURE_COLS):
                        row = dict(zip(features.FEATURE_COLS, vals))
                    elif len(vals) == len(data.REQUIRED_COLS):
                        row = dict(zip(data.REQUIRED_COLS, vals))
                    else:
                        raise ValueError(f"需要 {len(features.FEATURE_COLS)} 或 {len(data.REQUIRED_COLS)} 个数值，收到 {len(vals)} 个")
                    out = predict.score_single(row, pkg)  # 含 check_columns：负金额/非法 Class 拦截
                    st.metric("异常分数", f"{out['anomaly_score']:.6f}")
                    st.write(("🔴 **可疑**（分数 ≥ 阈值）" if out["is_suspicious"] else "🟢 正常（分数 < 阈值）")
                             + f"，阈值 {out['threshold']:.4f}，模型 {out['model_version']}")
                    st.caption("异常分数为相对异常程度，未经概率校准，不代表欺诈概率。")
                except ValueError as e:
                    st.error(f"输入错误：{e}")


# ---------------- 结果分析 ----------------

elif page == "结果分析":
    st.title("结果分析")
    res = st.session_state.result
    if res is None:
        st.info("请先在「交易检测」完成一次批量检测。")
    else:
        tau = float(res["threshold"].iloc[0])  # 原子更新后的当前阈值
        c1, c2 = st.columns(2)
        c1.metric("检测笔数", f"{len(res):,}")
        c2.metric("可疑告警", f"{int(res['is_suspicious'].sum()):,}")
        if st.session_state.pkg is not None:
            st.caption(f"模型默认阈值 {st.session_state.pkg['threshold']:.4f}｜本页演示阈值 {tau:.4f}")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(res["anomaly_score"], bins=60, color="#38bdf8",
                edgecolor="#0d1526", linewidth=.4, label="全部交易")
        if "Class" in res.columns:
            ax.hist(res.loc[res["Class"] == 1, "anomaly_score"], bins=60,
                    color="#f472b6", edgecolor="#0d1526", linewidth=.4, label="欺诈")
        ax.axvline(tau, color="#fbbf24", ls="--", lw=1.6, label=f"阈值={tau:.4f}")
        ax.set_xlabel("异常分数"); ax.set_ylabel("笔数"); ax.set_title("分数分布")
        ax.grid(True, alpha=.35, lw=.5)
        ax.legend(frameon=False)
        st.pyplot(fig)
        plt.close(fig)

        if "Class" in res.columns and not res["Class"].isna().any():
            y_true = res["Class"].to_numpy().astype(int)
            m = evaluate.metrics_at(y_true, res["anomaly_score"].to_numpy(), tau)
            row = dict(精确率=round(m["precision"], 4), 召回率=round(m["recall"], 4),
                       F1=round(m["F1"], 4), F2=round(m["F2"], 4),
                       误报率=round(m["FPR"], 6), 告警数=m["alerts"])
            if y_true.sum() > 0:
                row["AP"] = round(evaluate.ap(y_true, res["anomaly_score"]), 4)
            st.write("**效果指标（仅当输入含真实标签时显示）**")
            st.table(pd.DataFrame([row]))
        else:
            st.caption("输入不含 Class 标签，按任务书要求不展示效果指标。")
