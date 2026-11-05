# DESIGN.md — 交易守望检测台

视觉世界：银行券雕版防伪（guilloche 安全线、钞票纸、油墨、票据分联、图章）。确立于 2026-11-05，impeccable 方向契约见 `.impeccable/surfaces/app-py.md`。

## Tokens

```css
--paper: #F5F1E6;        /* 钞票纸米白 — 页面底 */
--paper-deep: #EDE7D8;   /* 深纸 — 侧栏 / 注释块 */
--card: #FBF8F0;         /* 票据卡面 */
--ink: #1B2A4A;          /* 雕版墨蓝黑 — 正文与标题 */
--ink-soft: #4A5670;     /* 次级文字（墨色调淡，非灰） */
--green: #1E5C46;        /* 雕版绿 — 主操作 / 强调 / 当前项 */
--green-deep: #174A39;   /* 雕版绿 hover */
--cinnabar: #B3372B;     /* 朱砂 — 图章 / 告警 / 阈值线 */
--hairline: rgba(27,42,74,.28);       /* 主规则线 */
--hairline-soft: rgba(27,42,74,.16);  /* 次规则线 / 分隔 */
--serif: "Noto Serif SC","Songti SC","STSong",serif;  /* 标题 / 数值 */
```

- 圆角一律 3px（票据方角）；投影禁用（深度由 hairline 表达）。
- 数字 `font-variant-numeric: tabular-nums`（金额 / 分数 / 计数）。
- 动效纪律：`transition 90ms steps(2,end)`，无缓动曲线（源自 RW 手册世界的捐献）。

## 组件词汇

| 组件 | 形态 |
|---|---|
| guilloche 带 | 30px 高 SVG 波浪安全线（绿/墨双相位正弦 + 细副波），repeat-x，页首一条 |
| voucher 三联 | 票据卡：纸面色、上下主 hairline、左右弱 hairline、1px 联间缝；序号「第一联/第二联/第三联」衬线斜体雕版绿 |
| 对账栏 metric | 无卡片框，底部 1px hairline，衬线大数值 + 间距小标签 |
| 图章 stamp | 双线朱砂描边、旋转 -2.5°、衬线加宽字距（告警/复核状态用） |
| 侧栏导航 | 纸面列表无图标；当前项 = 纸白底 + 雕版绿字 + 1px 边框 |
| 分节标记 section-kicker | 衬线小标 + 前置 14px 绿色短规线；承载步骤序号（01 · 准备数据） |

## 图表色彩

Altair 直方图柱 `#1E5C46`（雕版绿）；阈值线 `#B3372B` 朱砂虚线。

## 世界出处与禁用

- 出处：银行券雕版机的波浪安全线与套印、票据分联、图章。guilloche 是防伪的原生工艺（测量/机械工具传统），非装饰网格。
- 本世界禁用：发光/零偏移 halo、渐变文字、大圆角卡片、emoji/unicode 图标、眉标（eyebrow）、纯灰次级文字、青绿/霓虹配色（旧 HUD 世界残留即缺陷）。
