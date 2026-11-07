# 信用卡欺诈识别系统（教学与研究原型）

上传交易 CSV，检测可疑交易。系统为每笔交易输出异常分数，与阈值比较后给出"建议复核"标记；输出供人工复核使用，不接入真实支付清算，也不自动拦截交易。

- 异常分数不是欺诈概率；
- V1–V28 为匿名特征，解释只能表述为"特征重构偏差"，不能推及"异地消费""设备异常"等业务原因；
- 训练数据来自公开的欧洲持卡人数据集（creditcard.csv），不代表任何真实机构的交易分布。

论文引用的固定实验版本：run `20261106_201533_b7e883d6`，git tag `paper-v2.2`。
最终演示与交付基线（2026-11-07 验收通过）：代码 tag `demo-v2.5.2`（`e09e7f7`）；演示用默认模型四包，来源 run `20261107_101633_9c86912f`；重构等价证据 run `20261107_104242_5b66d24c`（27 共同 CSV 除计时列零差异）。哈希清单见 `codex审计/最终版本验收清单_20261107.json`。

## 安装与启动

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
# 数据集放置（约 150MB）：
#   默认路径 /Users/m17/Downloads/creditcard.csv，或修改 config.py 的 DATA_PATH
.venv/bin/python -m streamlit run app.py      # 检测台界面
.venv/bin/python experiments.py               # 全量实验（约 3 分钟）
```

macOS 可双击「启动检测台.command」。

## 输入格式

CSV，UTF-8，含表头。两种用途：

| 用途 | 必需列 | 说明 |
|---|---|---|
| 界面检测 | `V1`–`V28` + `Amount` | 上传入口对所有模型统一校验这 29 列（`Amount` 非负）。仅 V 特征的 PCA 推理本身不需要金额，但界面暂不接受无 `Amount` 的文件。`Class`（0/1）可选，有则结果分析页显示效果指标 |
| 实验训练 | `V1`–`V28` + `Time` + `Amount` + `Class` | 时间切分与去重依赖完整列 |

非法输入（缺列、非数值、Amount 负值、Class 非 0/1）在入口拒绝并提示具体行。

## 当前模型与评估协议

默认模型包（models/ 目录，四件套，随 run 版本化归档）：

| 模型包 | 类型 | 输入特征 | 训练范围 | 测试 AP（固定 run） |
|---|---|---|---|---|
| `pca_v_seed42.joblib` | PCA 重构误差 + 逐特征残差标准化（推荐，n=26） | 仅 V1–V28 | 训练集正常样本 | 0.7277 |
| `if_full_seed42.joblib` | 孤立森林 | V1–V28+Amount | 训练集正常样本 | 0.0572 |
| `lof_20k_seed42.joblib` | LOF（novelty） | V1–V28+Amount | 2 万正常参考子样本 | 0.2702 |
| `lr_seed42.joblib` | 逻辑回归（监督参照） | V1–V28+Amount | 完整训练集含标签 | 0.7430 |

评估协议：

- 数据去重后按时间固定切分：train（Time≤120393，170,236 条/342 欺诈）、val（≤145233，56,744/57）、test（其余，56,746/74）；三集合时间不重叠；
- 缩放器（RobustScaler）只在训练正常样本上拟合，验证/测试/推理只变换；
- 参数与维数由验证集 AP 选择，阈值由验证集 F2 最大选取（同分组规则：F2 最大 → 误报最少 → 阈值最高）；测试集仅用于最终结论，论文报告数字来自单一冻结 run（项目过程中的多次查看已在下文局限中声明）；
- 半监督方法（IF/LOF/PCA/AE）与监督参照（LR/HGB）信息条件不同，不混称同一竞赛。

## 代码结构

```
data.py                  读取、校验、去重、时间切分
features.py              特征构造、缩放、训练/预测共用变换
train.py / models_extra.py  模型构造、拟合、评分（IF/LOF/LR；PCA 残差/AE/HGB/稳健 PCA）
evaluate.py              指标、F2 阈值规则、Wilson 区间、告警预算曲线
predict.py / ui_logic.py 推理（单笔/批量）、输入检查、导出、run 列表
experiments.py           实验入口与执行顺序（唯一入口，python experiments.py）
experiment_baselines.py  实验 1–6b、11（算法比较/消融/阈值/随机性/PCA）
experiment_comparisons.py 实验 7/8/10/13/14/18（融合/少标签/HGB/预算）
experiment_robustness.py 实验 9/12/15/16/17/19（Wilson/AE/污染/互补/数据量）
experiment_reports.py    结果 CSV、图表、summary.md
run_lifecycle.py         运行状态、模型发布与失败恢复
app.py                   Streamlit 检测台（五页面）
```

调用关系：`experiments.py`（编排）→ 实验/报告模块 → `train`/`evaluate`/`data`；`app.py` → `predict`/`ui_logic` → 已发布模型包。核心计算模块不依赖 Streamlit；页面不调用训练流程。

## 测试

```bash
for t in tests/test_*.py; do PYTHONPATH=. .venv/bin/python $t; done
```

八套：正确性 18（F2 同分组/数据边界）、PCA/AE 包契约 10、标准化 PCA 4、稳健 PCA 3、run 状态机 5 + 发布故障注入 7 + 发布边界防护 8（哈希级验收：试载/备份/切换/新增名/manifest 回滚/恢复再失败/首次发布/额外包/归档半途/发布记录写失败三场景）、前端契约 8、评估协议 6、融合冻结 3。测试不依赖特定本地实验目录。

## 结果追溯与研究局限

- 每次实验生成唯一 `outputs/runs/<run_id>/`：results（CSV）、figures、summary.md、manifest.json（数据/源码 SHA-256、依赖、协议、阈值、模型哈希）、status.json（running/completed/failed；`SKIP_PUBLISH=1` 完成时保持 running 并写跳过标记）、publish_record.json（发布凭据：实际发布集合与备份位置）；
- 默认模型只来自 status=completed 且一致性检查通过的 run；发布失败按发布前整组恢复（`restore_log.json` 与 run 目录 `rolled_back/` 留证，不直接删除文件）；
- 主要局限：测试集仅 74 笔欺诈（一条 ≈1.35 个召回百分点）；测试集已多次查看，后续优化属探索性研究；PCA 类方法在训练污染 0.1% 时失效（IF 稳健但精度低；迭代修剪可恢复至 0.65 但干净场景有损）；冻结融合与批次排名融合均不优于 PCA 单模型。

历史模型（n=24 时代的 pca_recon 包）保存在 `models/archive/<run_id>/`，与当前默认明确区分。详细实验材料见 `codex审计/20261104-实施/`（论文修订材料、实施报告、使用说明）。
