# v2.4 重构交付说明（2026-11-07）

依据：《信用卡欺诈识别系统代码重构与表达优化方案》。基线 commit `e1e6940`（v2.3 已完成模块拆分与发布事务主体，本轮补齐故障测试、结构验证、文档与交付物）。

## 1. 模块职责与调用关系

```
experiments.py ──→ experiment_baselines / _comparisons / _robustness ──→ experiment_reports
      │                                                                        （只接收计算结果）
      └──→ run_lifecycle（状态 / 发布 / 回滚）
data → features → train / models_extra → evaluate → predict → ui_logic → app
```

- 实验函数返回 dataclass（`AlgoComparison`/`PcaBaselines`/`PcaDeep`/`AeResult`），无 globals、无全状态字典；
- `experiments.py` 只保留执行顺序与顶层异常处理（约 365 行，原 1,154 行）；
- 核心计算模块（data/features/train/evaluate/predict/run_lifecycle/experiment_*）不依赖 Streamlit。

## 2. 行为验证（重构前 → 重构后）

| 验证项 | 方法 | 结果 |
|---|---|---|
| 全部实验指标 | `SKIP_PUBLISH=1` 完整跑 run `20261107_102615_f0d970c0` 与冻结 run `20261106_201533_b7e883d6` 的 28 个 CSV 逐位比对 | **全部实验指标一致**；差异仅 fit_sec/predict_sec 计时列（机器噪声） |
| 未重训/未覆盖 | SKIP_PUBLISH 开关（注意：该开关仍执行完整训练，只是跳过发布；"未触碰"仅指默认模型与历史结果，非"未训练"） | 默认模型与历史结果未触碰 |
| 入口与加载 | import 15 模块 + 现有模型包加载 | OK，无副作用（无新增 run 目录） |
| 结构五项 | 循环导入 / import 副作用 / 跨模块同名函数 / 核心模块 streamlit 依赖 / globals()·locals() | 全部通过 |
| 回归 | 九套测试 | 全绿 |

## 3. 发布故障测试（7 项，哈希级验收）

每个用例以"发布前 models/ 快照（文件名 → SHA-256）"比对恢复后状态，不依赖状态文字：

| # | 故障点 | 结果 |
|---|---|---|
| F1 | 新包试载失败（坏 joblib） | 默认不变，无归档 ✓ |
| F2 | 备份阶段失败 | 默认不变 ✓ |
| F3 | 第一份切换失败 | 整组恢复（含未轮到包）✓ |
| F4 | 含新增模型名 + 中途失败 | 新名字不残留（回到不存在）✓ |
| F5 | manifest 写失败 | 从归档 rollback_publish 恢复 ✓ |
| F6 | 恢复过程再次失败 | restore_log.json 记 INCOMPLETE + 清单并抛错 ✓ |
| F7 | completed 写失败 | 调用方回滚语义（experiments.main 已接线）✓ |

能力表述已修正：逐文件 `os.replace` 属**异常恢复**而非原子整组发布，切换期间并发读取可能短暂看到混合版本（run_lifecycle 模块 docstring 明示）。

## 4. 表达清理

- 主项目源码"审查第 N 轮 / 优化方案 §x / 只读审查"等过程性注释清零（保留同分组规则、早停预留、污染口径等业务说明）；
- 界面 hero 改"上传交易 CSV，检测可疑交易"；解释模块措辞约束（匿名特征≠业务原因、分数≠概率）不变；
- README 重写为七节结构（用途与限制 / 安装 / 输入格式 / 模型与协议 / 代码结构 / 测试 / 追溯与局限），历史模型与默认模型分列，数字全部关联 run 编号。

## 5. 已知限制与未处理事项

- **未验证项**：发布 manifest-failure / completed-failure 的"main 全链路注入"仅代码核查（rollback 逻辑本身有 F5/F7 单测覆盖）；本轮未重新训练全量实验做数值复现（以 SKIP_PUBLISH 等价比对替代）；
- evaluate.py/data.py 保留 3 处带方案编号前缀的规则说明注释（内容为阈值规则与反例，属应保留类型）；
- 探索版 `creditcard_fraud_lab` 与 `codex审计/`、`fresh-projects/` 未在本轮范围；
- 并发发布（两个 run 同时 publish）未加互斥——当前单机单进程使用场景下不构成问题，登记为已知限制。

## 6. 变更摘要

| 轮次 | 改动 | 原因 | 验证 |
|---|---|---|---|
| R0 基线 | git 核对 + 测试基线 | 保证有可靠参照 | 工作区干净、测试绿 |
| R1 故障 | 7 项故障注入测试 + completed 失败回滚接线 + 表述修正 | 发布恢复需可核验 | 12/12（run_status 套件） |
| R2 结构 | 五项结构验证 | 低耦合要求 | 全过 |
| R3 交付 | README 七节重写 + 本文档 | 文档与实现一致 | 人工核对数字与 run 对应 |

本轮未改任何算法、数据划分、参数、评分与阈值规则；未提交/推送（按方案边界，待确认）。
