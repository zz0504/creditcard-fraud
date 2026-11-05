# 信用卡欺诈异常检测教学原型

基于 Kaggle `creditcard.csv` 数据集（V1–V28 主成分 + Amount，284,807 条欧洲持卡人交易，欺诈率约 0.17%）的半监督异常检测原型：**孤立森林 / LOF 异常检测 + PCA 重构误差基线 + 逻辑回归监督参照**，配套 Streamlit 检测台做批量交易筛查演示。

> 定位：教学与研究原型。输出供人工复核的可疑交易提示，不接入真实支付清算。

## 方法

| 模型 | 类型 | 训练数据 |
|---|---|---|
| IsolationForest（full / 20k 子样本） | 半监督异常检测 | 训练集**正常样本** |
| LocalOutlierFactor（novelty 模式） | 半监督异常检测 | 训练集正常样本的固定 20k 参考子样本 |
| PCA 重构误差（n=24） | 无监督基线 | 训练集正常样本 |
| LogisticRegression（class_weight=balanced） | 监督参照 | 完整带标签训练集 |

特征流程：`V1–V28 + log1p(Amount)` 共 29 维，RobustScaler **仅在训练正常样本上 fit**，验证/测试/新数据只 transform。

## 数据与评估协议

- 按时间固定切分（无泄漏）：train `Time≤120393`（170,236 条 / 欺诈 342）、val（56,744 / 57）、test（56,746 / 74）；去重后 283,726 条。
- 模型配置与阈值均在**验证集**选择（AP 选型、F2 最大定阈值，并列取误报少者），测试集只评价一次。
- 判定规则 `score >= threshold`；阈值候选按完整同分组计 TP/FP（避免同分记录的不可达状态，见 `evaluate.py`）。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt

# 1. 数据：从 Kaggle 下载 creditcard.csv
#    默认读取路径 /Users/m17/Downloads/creditcard.csv（可在 config.py 修改 DATA_PATH）

# 2. 训练 + 全部实验（写入 outputs/runs/<run_id>/，含 manifest.json）
python experiments.py

# 3. 启动检测台界面
streamlit run app.py

# 4. 回归测试（18 项）
python tests/test_correctness.py
```

## 主要结果（run `20261104_173122_6218fdb2`，seed=42）

| 模型 | 验证集 AP | 测试集 AP | 精确率 | 召回率 | F2 | 告警数 |
|---|---|---|---|---|---|---|
| IF-full | 0.0330 | 0.0572 | 0.098 | 0.473 | 0.268 | 357 |
| IF-20k | 0.0304 | 0.0521 | 0.065 | 0.649 | 0.233 | 734 |
| LOF-20k | 0.1964 | 0.2702 | 0.402 | 0.554 | 0.515 | 102 |
| **PCA(n=24, 仅V)** | 0.6446 | **0.6950** | **0.862** | 0.676 | 0.706 | 58 |
| LR（监督参照） | 0.7529 | 0.7430 | 0.797 | 0.689 | 0.708 | 64 |

关键发现：**仅用 V1–V28 的 PCA 重构误差**（不依赖任何标签）测试集 AP 0.695、精确率 0.862，逼近监督参照 LR；消融显示 Amount 列反而稀释了重构误差信号（29 特征版 AP 0.613）。

## 复现与追溯

每次 `experiments.py` 生成独立 run 目录 `outputs/runs/<run_id>/`：

```
results/     各实验 CSV（算法比较、消融、阈值分析、告警预算、随机性、PCA 基线）
figures/     PR 曲线等图表
manifest.json  数据/源码 SHA-256、依赖版本、切分与种子、选定配置、耗时
```

随机种子预注册 `SEEDS=[42,52,62]`，不挑选最好的一次；旧模型包自动归档至 `models/archive/<run_id>/`。

## 目录结构

```
app.py                 Streamlit 检测台（数据导入/模型管理/交易检测/结果分析）
config.py              路径、切分边界、种子与参数网格
data.py                读取、校验、去重、时间切分
features.py            特征构建与 RobustScaler 流程
train.py               IF/LOF/LR 训练、验证集选型、模型包管理
evaluate.py            AP/F2/阈值规则/告警预算曲线
experiments.py         全部实验入口（唯一 run 目录 + manifest）
predict.py             逐条/批量推理与阈值应用
manifest.py            复现清单生成
tests/test_correctness.py  18 项回归（含 F2 同分组反例、暴力枚举一致性）
tools/verify_existing_thresholds.py  旧模型阈值只读对账
```

模型包、数据与输出不入库（见 `.gitignore`），经 manifest SHA-256 关联。
