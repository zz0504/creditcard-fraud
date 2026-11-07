# v2.4/v2.5 重构交付说明（2026-11-07）

依据：《信用卡欺诈识别系统代码重构与表达优化方案》。基线 commit `e1e6940`（v2.3 模块拆分与发布事务主体）→ `a15cead`（v2.4 故障测试与文档）→ `26cf5b8`/`a2e6e12`（v2.5 计算基线恢复与调用链修复）。

## 1. 模块职责与调用关系

```
experiments.py ──→ experiment_baselines / _comparisons / _robustness ──→ experiment_reports
      │                                                                        （只接收计算结果）
      └──→ run_lifecycle（状态 / 发布 / 回滚）
data → features → train / models_extra → evaluate → predict → ui_logic → app
```

- 实验函数返回 dataclass（`AlgoComparison`/`PcaBaselines`/`PcaDeep`/`AeResult`），无 globals、无全状态字典；
- `experiments.py` 只保留执行顺序与顶层异常处理（约 370 行，原 1,154 行）；
- 核心计算模块（data/features/train/evaluate/predict/run_lifecycle/experiment_*）不依赖 Streamlit。

## 2. 行为验证（重构前 → 重构后）

| 验证项 | 方法 | 结果 |
|---|---|---|
| 全部实验指标 | `SKIP_PUBLISH=1` 完整跑 run `20261107_104242_5b66d24c` 与冻结 run `20261106_201533_b7e883d6` 的 **27 个共同 CSV**（1,595 个比较单元格）全量数值列比对 | **零差异**；差异仅 fit_sec/predict_sec 等计时列（机器噪声）。旧目录第 28 表 `pollution_stability.csv` 是早期补证文件，不在当前保存集合内，不声称"28 份全部复现" |
| 未重训/未覆盖 | SKIP_PUBLISH 开关（注意：该开关**仍执行完整训练**，只跳过发布；"未触碰"仅指默认模型与历史结果） | 默认模型与历史结果未触碰 |
| SKIP_PUBLISH 状态 | 完成时 status 保持 running 并写入 `experiments_done=true / publish=skipped` 标记（v2.5.1 起的新行为；此前历史 run 的 status.json 仅含 status/updated_at，无此标记） | running 在此表示未经过发布确认，**不代表程序仍在执行** |
| 入口与加载 | import 15 模块 + 现有模型包加载 | OK，无副作用（无新增 run 目录） |
| 结构五项 | 循环导入 / import 副作用 / 跨模块同名函数 / 核心模块 streamlit 依赖 / globals()·locals() | 全部通过 |
| 回归 | **八套**测试（正确性 18 / PCA·AE 契约 10 / 标准化 PCA 4 / 稳健 PCA 3 / run 状态+发布 20 / 前端 8 / 评估协议 6 / 融合冻结 3） | 全绿 |

## 3. 发布故障测试（15 项，哈希级验收）

每个用例以"发布前 models/ 快照（文件名 → SHA-256）"比对恢复后状态，不依赖状态文字：

| # | 故障点 | 结果 |
|---|---|---|
| F1 | 新包试载失败（坏 joblib） | 默认不变，无归档 ✓ |
| F2 | 备份阶段失败 | 默认不变 ✓ |
| F3 | 第一份切换失败 | 整组恢复（含未轮到包）✓ |
| F4 | 含新增模型名 + 中途失败 | 新名字移入 run 目录 `rolled_back/` 留证，models/ 不残留 ✓ |
| F5 | manifest 写失败 | 按发布记录回滚恢复 ✓ |
| F6 | 恢复过程再次失败 | restore_log.json 记 INCOMPLETE + 清单并抛错 ✓ |
| F7 | completed 写失败 | 调用方按发布记录回滚（experiments.main 已接线）✓ |
| G1 | 发布未完成时误调 rollback | 无发布记录即拒绝，不删任何默认包 ✓ |
| G2 | 切换失败后外层重复回滚 | 内层恢复不被外层撤销 ✓ |
| G3 | 归档半途失败 + manifest 失败 | 按发布记录从归档/备份双源完整恢复；测试按目标归档操作计数并断言故障实际注入 1 次 ✓ |
| H1 | **首次发布**（无旧包无归档）后 manifest 失败 | 按发布记录回滚，新包全部移入 `rolled_back/` 留证，不残留 ✓ |
| H2 | 暂存目录多出**第五个包**后发布失败 | 发布与回滚均按实际集合执行，额外包不残留 ✓ |
| K1 | **全部归档后**发布记录写失败 | 旧包从归档恢复（备份已移空），models/ 不缺包，归档副本保留 ✓ |
| K2 | **半归档后**发布记录写失败 | 已归档的从归档、留在备份的从备份双源恢复，无误判新增 ✓ |
| K3 | **首次发布**且记录写失败 | 新包全部移入 `rolled_back/` 留证，models/ 回到空 ✓ |

发布凭据机制：`publish_models` 切换完成后写 run 目录 `publish_record.json`（实际发布集合、发布前已存在名字、归档与备份位置），成功返回当且仅当凭据落盘；**记录写失败时从归档+备份双源恢复**（旧包可能已全部/部分归档，备份目录已移空，只查备份会把旧包误判为新增）；`rollback_publish` 只认凭据不猜状态——"归档不存在"不再被当作"没有发生发布"，回滚成功后记录改名为 `publish_record.consumed.json` 留证（只挪不删）。能力表述：逐文件 `os.replace` 属**异常恢复**而非原子整组发布，切换期间并发读取可能短暂看到混合版本（run_lifecycle 模块 docstring 明示）。

## 4. 表达清理

- 主项目源码过程性注释（方案编号、"审查第 N 轮"、版本流水前缀）已清理：config/features/train/evaluate/predict 的 `§`/`v1.1` 前缀去除，规则正文保留；
- 结果 CSV 中的模型名字符串（如 `白化残差PCA(n=26)`）**保持不动**——它是等价比对的输出基线；界面与提示措辞已统一为"残差标准化 PCA"（仅 V 特征、逐特征残差标准差加权）；
- README 输入口径与实现一致：上传界面统一要求 29 列（含 `Amount`），仅 V 特征的 PCA 推理本身不需要金额但界面暂不接受无金额文件；
- README 测试节与实际 8 个测试文件、69 个用例一致；"测试集只做一次评价"改为"测试集仅用于最终结论，论文数字来自单一冻结 run，过程多次查看已在局限声明"。

## 5. 已知限制与未处理事项

- 发布 manifest-failure / completed-failure 的"main 全链路注入"为代码核查 + 单测覆盖（rollback 本身有 F5/F7/G/H 用例）；
- 并发发布（两个 run 同时 publish）未加互斥——当前单机单进程使用场景下不构成问题，登记为已知限制；
- 上传界面暂不支持无 `Amount` 文件（如需支持须同步改校验、展示与测试，未在本轮范围）；
- 探索版 `creditcard_fraud_lab` 与 `codex审计/`、`fresh-projects/` 未在本轮范围。

## 6. 变更摘要

| 轮次 | 改动 | 原因 | 验证 |
|---|---|---|---|
| R0 基线 | git 核对 + 测试基线 | 保证有可靠参照 | 工作区干净、测试绿 |
| R1 故障 | 7 项故障注入测试 + completed 失败回滚接线 + 表述修正 | 发布恢复需可核验 | run_status 套件全过 |
| R2 结构 | 五项结构验证 | 低耦合要求 | 全过 |
| R3 交付 | README 重写 + 本文档 | 文档与实现一致 | 人工核对数字与 run 对应 |
| v2.5 | 恢复计算基线（rank 公式/frozen side/少标签种子/few_label 列）+ 调用链修复 + manifest 补 6 模块 SHA | 重构不得改变计算 | 27 CSV 除计时列零差异；G1–G3 哈希级 |
| v2.5.1 | 发布记录凭据（首发布/额外包可回滚、删除改留证）+ G3 注入计数修复 + H1/H2 边界测试 + 文档口径收口 + 源码方案编号注释清理 + manifest 自身 SHA | 发布边界遗漏、失效绿灯、文档与实现不符 | 12 项发布用例全绿 + 八套回归 |
| v2.5.2 | 发布记录写失败分支改归档+备份双源恢复（K1–K3 三场景哈希级测试）；rollback 的记录消费由删除改为改名 `publish_record.consumed.json` 留证 | 全部归档后记录写失败会把旧包误判为新增、默认目录缺模型 | run_status 20 用例全绿 + 八套回归 |

本轮未改任何算法、数据划分、参数、评分与阈值规则；各轮改动已随对应 commit 提交并推送（见 git log）。
