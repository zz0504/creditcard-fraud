# Surface brief: app.py 检测台

## Scope

Streamlit 单页检测台（数据导入/模型管理/交易检测/结果分析）。Visitor mode: **Operate**——任务完成优先，可扫读性高于表达。Audience: 业务/风控演示。Job: 导入→检测→调阈值→导出，会议投屏环境。Code-led build（Operate 契约）。

## Direction contract

THESIS: 反欺诈系统使用反伪造工艺做自己的设计语言——银行券雕版防伪（guilloche 雕版机曲线、精工 hairline、油墨与钞票纸、图章状态），拒绝 sci-fi HUD 监控舱的霓虹类别默认。

OWN-WORLD: 钞票纸米白 #F5F1E6 底 + 雕版墨蓝黑 #1B2A4A 文字 + 雕版绿 #1E5C46 accent + 朱砂红 #B3372B（图章/告警）；页眉 guilloche 细纹带（SVG 玫瑰引擎曲线，低对比）；hairline 1px 规则线网格；宋体系标题（银行券/票据传统）+ 系统黑体正文 + tabular-nums 等宽数字（金额/分数/计数——data 的合法 mono）；告警状态为旋转图章（双线圆框描边字）。

STORY: 业务观众看到的是一个"金融票据级严肃"的界面：可疑交易像被盖了红章的票据行，阈值-告警取舍像对账单上的核对栏，四模块像票据的分联顺序。可追溯口径（run/SHA/阈值）以雕版水印式的细节存在。

FIRST VIEWPORT: 顶部窄雕版纹带（guilloche roll，墨绿双色套印感）+ 墨色宋体大标题居左；其下告警优先的数字栏（单据栏式 hairline 分隔，非卡片）；侧栏为四模块阶梯导航（编号+模块名，无图标），当前模块以雕版绿加粗+左侧短规线标记。主操作（检测按钮）为雕版绿实心、方角。

FORM: 银行券雕版防伪，位置 5/7（七候选按共鸣排序）；seed: 6b95ba69b50236aebadcb156a378010c。Raises: RW 手册捐 stepped tab 导航形态与 steps(2) 90ms 无缓动动效纪律；喷气机票夹捐 VALID/VOID 图章状态词汇；拉班舞谱捐符号编码精确语义（每个视觉记号=确切数据含义）。

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
