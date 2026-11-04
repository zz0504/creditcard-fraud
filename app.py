# -*- coding: utf-8 -*-
"""检测系统界面（app.py）：Streamlit + SQLite。

启动：cd creditcard_fraud && streamlit run app.py
页面：数据导入 / 模型管理 / 交易检测 / 结果分析
纪律：界面刷新不触发训练；只加载本地训练的模型包；训练流程不读取测试标签。
"""

import os
import sqlite3
import time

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

if "df" not in st.session_state:
    st.session_state.df = None
if "pkg" not in st.session_state:
    st.session_state.pkg = None
if "result" not in st.session_state:
    st.session_state.result = None

page = st.sidebar.radio("导航", ["数据导入", "模型管理", "交易检测", "结果分析"])
st.sidebar.caption("教学与研究原型：输出供人工复核的可疑交易提示，不接入真实支付清算。")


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
                st.session_state.df = pd.read_csv(up)
                st.session_state.df["Class"] = st.session_state.df["Class"].astype(int) if "Class" in st.session_state.df.columns else None
        elif use_default and os.path.exists(config.DATA_PATH):
            st.session_state.df = pd.read_csv(config.DATA_PATH)
            st.session_state.df["Class"] = st.session_state.df["Class"].astype(int)

        if st.session_state.df is not None:
            df = st.session_state.df
            report = data.validate(df)
            if report["ok"]:
                st.success(f"核验通过：{report['n_rows']} 条 × {df.shape[1]} 列")
                c1, c2, c3 = st.columns(3)
                c1.metric("记录数", f"{len(df):,}")
                c2.metric("欺诈 (Class=1)", f"{int(df['Class'].sum()):,}")
                c3.metric("欺诈占比", f"{df['Class'].mean()*100:.4f}%")
                st.write("**金额分布**", df["Amount"].describe().round(2))
                if st.button("导入训练数据（全字段去重保留首条）并登记"):
                    df2, rep = data.dedup_keep_first(df)
                    sha = data.sha256_of(config.DATA_PATH) if up is None else "uploaded"
                    record_dataset(sha, rep["n_after"], rep["fraud_after"])
                    st.session_state.df = df2
                    st.success(f"去重完成：{rep['n_before']} → {rep['n_after']}（移除 {rep['removed']} 条，"
                               f"欺诈 {rep['fraud_before']} → {rep['fraud_after']}），已登记到 SQLite。")
            else:
                st.error("数据核验未通过：")
                st.code("\n".join(report["problems"]))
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
                        res = predict.score_dataframe(dfp, pkg)
                        st.session_state.result = res
                        tau = st.slider("判定阈值（默认模型包验证集阈值）",
                                        float(res["anomaly_score"].min()),
                                        float(res["anomaly_score"].max()),
                                        float(pkg["threshold"]))
                        res["is_suspicious"] = res["anomaly_score"] >= tau
                        n_alert = int(res["is_suspicious"].sum())
                        c1, c2, c3 = st.columns(3)
                        c1.metric("检测笔数", f"{len(res):,}")
                        c2.metric("可疑告警", f"{n_alert:,}")
                        c3.metric("告警占比", f"{n_alert/len(res)*100:.2f}%")
                        show = res.sort_values("anomaly_score", ascending=False)
                        cols = ([c for c in ("anomaly_score", "is_suspicious", "Amount", "Time", "Class") if c in show.columns])
                        st.dataframe(show[cols].head(200), use_container_width=True)
                        if st.button("导出结果 CSV 并记录运行"):
                            out = os.path.join(config.OUTPUTS_DIR, "detected", f"detect_{int(time.time())}.csv")
                            res2 = predict.score_dataframe(dfp, pkg, threshold=tau)
                            predict.export_csv(res2, out)
                            record_run(f"{pkg['kind']}-{pkg['config']}-seed{pkg['seed']}", tau,
                                       len(res2), int(res2["is_suspicious"].sum()), out)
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
                    vals = [float(x) for x in txt.replace("\n", "").split(",") if x.strip() != ""]
                    if len(vals) == len(features.FEATURE_COLS):
                        row = dict(zip(features.FEATURE_COLS, vals))
                    elif len(vals) == len(data.REQUIRED_COLS):
                        row = dict(zip(data.REQUIRED_COLS, vals))
                    else:
                        raise ValueError(f"需要 {len(features.FEATURE_COLS)} 或 {len(data.REQUIRED_COLS)} 个数值，收到 {len(vals)} 个")
                    out = predict.score_single(row, pkg)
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
        c1, c2 = st.columns(2)
        c1.metric("检测笔数", f"{len(res):,}")
        c2.metric("可疑告警", f"{int(res['is_suspicious'].sum()):,}")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(res["anomaly_score"], bins=60)
        ax.axvline(float(res["threshold"].iloc[0]), color="red", ls="--", label="阈值")
        ax.set_xlabel("异常分数"); ax.set_ylabel("笔数"); ax.set_title("分数分布")
        ax.legend()
        st.pyplot(fig)
        if "Class" in res.columns and res["Class"].notna().all():
            m = evaluate.metrics_at(res["Class"].to_numpy(), res["anomaly_score"].to_numpy(),
                                    float(res["threshold"].iloc[0]))
            st.write("**效果指标（仅当输入含真实标签时显示）**")
            st.table(pd.DataFrame([dict(精确率=round(m["precision"], 4), 召回率=round(m["recall"], 4),
                                        F1=round(m["F1"], 4), F2=round(m["F2"], 4),
                                        误报率=round(m["FPR"], 6), 告警数=m["alerts"],
                                        AP=round(evaluate.ap(res["Class"], res["anomaly_score"]), 4))]))
        else:
            st.caption("输入不含 Class 标签，按任务书要求不展示效果指标。")
