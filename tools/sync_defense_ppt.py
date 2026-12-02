# -*- coding: utf-8 -*-
"""把新界面截图与本轮数字同步进答辩 PPT：只改第 3–6、10、12 页，其余保持原样。"""
import sys
sys.path[:0] = ['/Users/m17/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/lib/python3.12/site-packages']
import copy
from pptx import Presentation
from pptx.util import Emu

SRC = '/Users/m17/Documents/ChatGPT/New project 8/答辩材料/评审修订版/答辩PPT（评审修订版）.pptx'
DST = '/Users/m17/Documents/ChatGPT/New project 8/答辩材料/评审修订版/答辩PPT（本轮修订）.pptx'
SHOTS = '/Users/m17/Documents/ChatGPT/New project 8/fresh-projects/20261202-论文答辩修订/ppt/shots'


def set_text(shape, text):
    tf = shape.text_frame
    first = tf.paragraphs[0]
    runs = first.runs
    if not runs:
        run = first.add_run(); run.text = text
    else:
        runs[0].text = text
        for r in runs[1:]:
            r.text = ''
    # 其余段落清空
    for p in tf.paragraphs[1:]:
        for r in p.runs:
            r.text = ''


def replace_picture(slide, pic, path):
    left, top, width, height = pic.left, pic.top, pic.width, pic.height
    new = slide.shapes.add_picture(path, left, top, width=width, height=height)
    slide.shapes._spTree.remove(pic._element)
    return new


def main():
    prs = Presentation(SRC)
    slides = list(prs.slides)
    log = []

    # ---- P3 工作台 ----
    s = slides[2]
    for sh in s.shapes:
        if sh.shape_type == 13:
            replace_picture(s, sh, f'{SHOTS}/p3_workbench.png')
        elif sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t.endswith('页面'):
                set_text(sh, '“工作台”页面（原“开始使用”）')
    texts = {sh.text_frame.text.strip(): sh for sh in s.shapes if sh.has_text_frame}
    set_text(next(v for k, v in texts.items() if k.startswith('在首页点击')), '工作台顶部一键“载入示例并检测”，用本地示例熟悉评分与复核流程。')
    set_text(next(v for k, v in texts.items() if k.startswith('选择“上传我的交易”')), '选择“上传交易 CSV”。“使用帮助”提供输入说明和示例文件。')
    set_text(next(v for k, v in texts.items() if k.startswith('面向学习信用卡风控')), '面向学习信用卡风控的学生、教师和算法研究人员。工作台同时展示最近一批结果本会话的检测记录。')
    log.append('P3 工作台截图与文案')

    # ---- P4 交易检测 ----
    s = slides[3]
    for sh in s.shapes:
        if sh.shape_type == 13:
            replace_picture(s, sh, f'{SHOTS}/p4_detect.png')
    for sh in s.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t == '检查输入':
                set_text(sh, '确认待检测数据')
            elif t.startswith('每行一笔交易'):
                set_text(sh, '页面直接显示交易数、金额合计、行号和是否含标签。切回上传模式时，系统先核对当前待检测数据与文件是否一致。')
    log.append('P4 交易检测截图与文案')

    # ---- P5 复核队列 ----
    s = slides[4]
    for sh in s.shapes:
        if sh.shape_type == 13:
            replace_picture(s, sh, f'{SHOTS}/p5_queue.png')
    for sh in s.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t == '检测结果：筛选、复核与导出':
                set_text(sh, '复核队列：筛选、标记与导出')
            elif t == '先看可疑记录':
                set_text(sh, '复核队列')
            elif t.startswith('筛选“仅看可疑”'):
                set_text(sh, '按分数排序查看建议复核的交易，点开任一笔查看单笔依据。')
            elif t == '调整与导出':
                set_text(sh, '复核标记与导出')
            elif t.startswith('修改本批阈值'):
                set_text(sh, '勾选交易后标记“已确认 / 误报 / 待查”并写备注；导出 CSV 时一并写出复核状态。阈值在指标行右侧弹出框调整。')
            elif t.startswith('复核示例'):
                set_text(sh, '演示样本 3,000 笔：4 笔告警，其中 3 笔真实欺诈')
    log.append('P5 复核队列截图与文案')

    # ---- P6 本批效果 ----
    s = slides[5]
    for sh in s.shapes:
        if sh.shape_type == 13:
            replace_picture(s, sh, f'{SHOTS}/p6_result.png')
    for sh in s.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t == '效果评价与实验资料':
                set_text(sh, '本批效果与模型资料')
            elif t == '评价当前批次':
                set_text(sh, '本批效果')
            elif t.startswith('CSV 含真实标签'):
                set_text(sh, 'CSV 含真实标签 Class 时，“本批效果”页签显示精确率、召回率、AP 与混淆矩阵。')
            elif t == '查阅论文实验':
                set_text(sh, '查阅模型资料')
            elif t.startswith('打开“研究资料”'):
                set_text(sh, '“研究资料”把验证集 AP 与论文冻结 run 的测试集 AP 并列展示。')
            elif t.startswith('每次实验保存'):
                set_text(sh, '两个口径分开列，避免把演示样本结果与论文数字混为一谈。')
            elif t.startswith('“研究资料”页面') or t.endswith('页面'):
                set_text(sh, '“复核队列 · 本批效果”页面')
    log.append('P6 本批效果截图与文案')

    # ---- P10 污染表 + 新版图 ----
    s = slides[9]
    tbl_shape = next(sh for sh in s.shapes if getattr(sh, 'has_table', False))
    tbl = tbl_shape.table
    rows = [['污染比例', 'PCA 测试 AP（3 种子均值）', 'PCA-R 测试 AP（3 种子均值）'],
            ['0', '0.7277', '0.6458'],
            ['0.02%（34 笔）', '0.7255', '0.6449'],
            ['0.05%（85 笔）', '0.528（0.306–0.689）', '0.647'],
            ['0.10%（170 笔）', '0.005', '0.650'],
            ['0.20%（340 笔）', '0.002', '0.650']]
    # 行数不足则补行（复制最后一行格式）
    while len(tbl.rows) < len(rows):
        tbl._tbl.append(copy.deepcopy(tbl.rows[len(tbl.rows) - 1]._tr))
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = val
    # 超出原表行数的行删除
    while len(tbl.rows) > len(rows):
        tbl._tbl.remove(tbl.rows[len(tbl.rows) - 1]._tr)
    # 5 行表格：整体上移并压缩行高，给下方说明留出空间（原表 4 行，每行约 580K EMU）
    if len(rows) == 6:
        tbl_shape.top = Emu(int(tbl_shape.top) - 220000)
        tbl_shape.height = Emu(6 * 330000)
        for r in tbl.rows:
            r.height = Emu(330000)
    for sh in s.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t.startswith('混入 170 笔时'):
                set_text(sh, '轻微污染几乎无损（0.02% 时 0.7255），崩塌集中在 0.05%–0.1%（85 笔三种子跨度 0.306–0.689，170 笔稳定崩塌到 0.005）；修剪后五档均保持 0.645–0.650。')
            elif t.startswith('每轮剔除'):
                set_text(sh, '每轮剔除重构残差最高的约 2% 训练样本再拟合 PCA，共三轮；残差尺度也取自保留样本。')
            elif t.startswith('训练样本混入欺诈后'):
                set_text(sh, '污染率扫描：崩塌集中在 0.05%–0.1%，修剪后全程稳定')
    # P10 演讲者备注：解释为什么只保留 PCA / PCA-R 两列
    notes = s.notes_slide.notes_text_frame
    notes.text = ('本页只列直接拟合 PCA 与迭代修剪 PCA 两列。同一批污染下，孤立森林几乎不受影响'
                  '（0.057→0.055）但绝对性能低；自编码器显著退化（0.188→0.061）。'
                  '0.02% 与 0.20% 两档只有 PCA / PCA-R 结果，其余方法未跑，所以不合并成一列。')
    log.append('P10 演讲者备注')

    # ---- P12 结论 ----
    s = slides[11]
    for sh in s.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t.startswith('训练集混入欺诈时，修剪 PCA'):
                set_text(sh, '污染 0.05% 时 PCA 均值降到 0.528、0.1% 崩塌到 0.005；修剪五档稳定在 0.645–0.650。崩塌后告警 58→272 条。')
            elif t.startswith('仅用正常样本训练时，PCA 在三种'):
                set_text(sh, 'PCA 在三种异常检测模型中 AP 最高；默认阈值命中 74 笔欺诈中的 51 笔。')
    # P12 正文压缩后收紧行距，避免压到下一行标题
    for sh in s.shapes:
        if sh.has_text_frame and len(sh.text_frame.text.strip()) > 30:
            for para in sh.text_frame.paragraphs:
                para.line_spacing = 1.0
    log.append('P12 结论')

    prs.save(DST)
    for l in log:
        print(l)
    print('written', DST)


if __name__ == '__main__':
    main()
