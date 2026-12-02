# -*- coding: utf-8 -*-
"""把项目论文本轮修订同步进送达版 Word：按小节块重建，保留 Word 原有排版。

只重建 md 与 Word 标题能一一对应、且本轮确实改动的小节：4.9（整节）、摘要/Abstract
的结果段、2.2.1 一段、5.x 结论段。其余段落原样保留（送达版的文字重写不在本脚本职责内）。
用法：python3 -S sync_word.py --dry | python3 -S sync_word.py
"""
import sys
sys.path[:0] = ['/Users/m17/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/lib/python3.12/site-packages']
import copy
import re
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

PROJ = '/Users/m17/Documents/Trae-CN/default/creditcard_fraud/codex审计/20261104-实施/论文全文.md'
WORD = '/Users/m17/Documents/ChatGPT/New project 8/答辩材料/评审修订版/论文全文（评审修订版）.docx'
OUT = '/Users/m17/Documents/ChatGPT/New project 8/答辩材料/评审修订版/论文全文（评审修订版_本轮数字修订）.docx'
IMG_DIR = '/Users/m17/Documents/Trae-CN/default/creditcard_fraud/codex审计/20261104-实施/'


def md_blocks(path=PROJ):
    out, cur_title, cur_level, buf = [], None, None, []
    for line in open(path, encoding='utf-8').read().split('\n'):
        m = re.match(r'^(#{1,3}) (.+)$', line)
        if m:
            if cur_title is not None:
                out.append((cur_level, cur_title, flush(buf)))
            cur_level, cur_title, buf = len(m.group(1)), m.group(2).strip(), []
        elif cur_title is not None:
            buf.append(line)
    if cur_title is not None:
        out.append((cur_level, cur_title, flush(buf)))
    return out


def flush(lines):
    body = re.sub(r'(?<=[\u4e00-\u9fff，。；、）])\n(?=[\u4e00-\u9fff（])', '', '\n'.join(lines))
    return [b.strip() for b in re.split(r'\n\s*\n', body) if b.strip()]


def body_of(blocks, prefix):
    return next(p for lvl, t, p in blocks if t.startswith(prefix) and p)


def clean(text):
    return text.replace('**', '')


def replace_text(p, text):
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r.text = ''


def style_table(tbl, ncols):
    """三线表：不用样式文件（可能缺样式定义），直接设边框与首行底色。"""
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge, val, sz in (('top', 'single', 12), ('bottom', 'single', 8),
                          ('left', 'nil', 0), ('right', 'nil', 0),
                          ('insideH', 'nil', 0), ('insideV', 'nil', 0)):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), val)
        if sz:
            el.set(qn('w:sz'), str(sz))
            el.set(qn('w:color'), '17232A')
        borders.append(el)
    tblPr.append(borders)
    for ri, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
        if ri == 0:
            trPr.append(OxmlElement('w:tblHeader'))
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_before = Pt(1)
                para.paragraph_format.space_after = Pt(1)
                for run in para.runs:
                    run.font.size = Pt(9 if ncols <= 6 else 8)
                    run.font.bold = ri == 0
            if ri == 0:
                shd = OxmlElement('w:shd')
                shd.set(qn('w:fill'), 'DFEAE6')
                cell._tc.get_or_add_tcPr().append(shd)


def _spacer(parent, tpl, text):
    para = Paragraph(copy.deepcopy(tpl._element), parent)
    replace_text(para, text)
    return para._element


def main(dry):
    blocks = md_blocks()
    d = Document(WORD)
    paras = list(d.paragraphs)
    log = []

    # ---------- 找到 4.9 在 Word 中的范围 ----------
    def find(prefix, start=0):
        return next(i for i in range(start, len(paras)) if paras[i].text.strip().startswith(prefix))

    def _level(para):
        name = para.style.name
        return int(name.split()[-1]) if name.startswith('Heading') else None

    s49 = find('4.9 ')
    end49 = next(j for j in range(s49 + 1, len(paras))
                 if (_level(paras[j]) is not None and _level(paras[j]) <= 2))
    h2, h2_idx = paras[s49], s49
    h3_tpl = next(p for p in paras[s49:end49] if p.style.name == 'Heading 3')
    body_tpl = next(p for p in paras[s49:end49] if p.style.name in ('Body Text', 'First Paragraph'))
    log.append(('4.9 range', f'段落 {s49}–{end49 - 1}，标题样式 {h2.style.name}，共 {end49 - s49} 段'))

    new_nodes = []  # (kind, text)
    for lvl, title, body in [(2, '4.9 训练污染鲁棒性与缓解权衡', body_of(blocks, '4.9 训练污染')),
                             (3, '4.9.1 污染敏感度与崩塌区间', body_of(blocks, '4.9.1')),
                             (3, '4.9.2 崩塌机理定位：主成分方向而不是残差尺度', body_of(blocks, '4.9.2')),
                             (3, '4.9.3 迭代修剪：收益、代价与参数敏感性', body_of(blocks, '4.9.3')),
                             (3, '4.9.4 部署决策：污染率 × 审核预算', body_of(blocks, '4.9.4'))]:
        new_nodes.append(('head', title))
        for para in body:
            if para.startswith('|'):
                new_nodes.append(('table', para))
            elif para.startswith('!['):
                m = re.match(r'!\[(.+?)\]\((.+?)\)', para)
                new_nodes.append(('figure', m.group(1), m.group(2)))
            elif para.startswith('- '):
                new_nodes.append(('bullet', para))
            else:
                new_nodes.append(('body', clean(para)))

    log.append(('4.9 rebuild', f'{sum(1 for n in new_nodes if n[0] == "head")} 个标题、'
                                f'{sum(1 for n in new_nodes if n[0] == "body")} 段正文、'
                                f'{sum(1 for n in new_nodes if n[0] == "table")} 张表、'
                                f'{sum(1 for n in new_nodes if n[0] == "figure")} 幅图、'
                                f'{sum(1 for n in new_nodes if n[0] == "bullet")} 段列表'))
    if dry:
        for n in new_nodes[:6]:
            log.append(('sample', str(n)[:90]))
        for l in log:
            print('  |  '.join(l))
        return

    # ---------- 删除旧 4.9 内容，保留 4.9 标题段落作为锚点 ----------
    anchor = h2
    body_children = list(d.element.body.iterchildren())
    start_el = h2._element
    end_el = paras[end49]._element if end49 < len(paras) else None
    removing = False
    for child in body_children:
        if child is start_el:
            removing = True
            continue
        if end_el is not None and child is end_el:
            break
        if removing and child.getparent() is d.element.body:
            d.element.body.remove(child)
    replace_text(h2, new_nodes[0][1])
    cursor_el = h2._element          # 最后插入的元素，下一个元素接在它后面
    parent = h2._parent
    img_no = 0

    def next_after(new_el):
        nonlocal cursor_el
        cursor_el.addnext(new_el)
        cursor_el = new_el
        return Paragraph(new_el, parent)

    for node in new_nodes[1:]:
        kind = node[0]
        if kind == 'head':
            para = next_after(copy.deepcopy(h3_tpl._element))
            para.style = h3_tpl.style
            replace_text(para, node[1])
        elif kind == 'table':
            rows = [r for r in node[1].strip().split('\n') if r.strip()]
            cells = [[c.strip() for c in r.strip().strip('|').split('|')]
                     for r in rows if not re.match(r'^\|[\s\-|]+\|$', r)]
            t = d.add_table(rows=len(cells), cols=len(cells[0]))
            style_table(t, len(cells[0]))
            for ri, row in enumerate(cells):
                for ci, val in enumerate(row):
                    cell = t.cell(ri, ci)
                    cell.text = clean(val)
            next_after(t._tbl)
        elif kind == 'figure':
            para = next_after(copy.deepcopy(body_tpl._element))
            for extra in [c for c in para._element.iterchildren() if c.tag.split('}')[1] != 'pPr']:
                para._element.remove(extra)      # 清掉复制来的 run，保证图片是唯一内容
            para.alignment = 1                   # 居中
            para.add_run().add_picture(IMG_DIR + node[2], width=Cm(15.5))
            img_no += 1
            cap = next_after(copy.deepcopy(body_tpl._element))
            replace_text(cap, node[1])
        else:
            text = node[1][2:].strip() if kind == 'bullet' else node[1]
            para = next_after(copy.deepcopy(body_tpl._element))
            para.style = body_tpl.style
            replace_text(para, ('- ' if kind == 'bullet' else '') + text)
    log.append(('4.9 done', f'插入图片 {img_no} 幅、表格 {sum(1 for n in new_nodes if n[0] == "table")} 张'))

    # ---------- 摘要 / Abstract / 2.2.1 / 5.1 单段替换 ----------
    def paragraphs_in_word_section(title_prefix):
        idx = next(k for k, p in enumerate(d.paragraphs) if p.text.strip().startswith(title_prefix))
        stop = next((k for k in range(idx + 1, len(d.paragraphs))
                     if d.paragraphs[k].style.name in ('Heading 1', 'Heading 2')), len(d.paragraphs))
        return idx, stop

    # 摘要 / Abstract：整段替换"主要结果/主结论"段
    for title, key in (('摘要', '本文在干净训练样本上拟合缩放器'), ('Abstract', 'The feature scaler was fitted')):
        new = next(p for p in body_of(blocks, title) if p.startswith('主要结果：' if title == '摘要' else 'Main results:'))
        new = new.split('：', 1)[1].strip() if title == '摘要' else new.split(':', 1)[1].strip()
        if title == '摘要':
            # (1) 主结论的数字没变，沿用送达版原有句子；(2)(3)(4) 取项目论文改写版
            old_text = d.paragraphs[3].text
            first = old_text.split('（2）')[0].rstrip('；') + '；'
            new = first + new[new.index('（2）'):]
        i = next(k for k, p in enumerate(d.paragraphs) if p.text.strip().startswith(key))
        replace_text(d.paragraphs[i], clean(new).replace('\n', ''))
        log.append(('replaced', f'[{i}] {title} 结果段'))

    # 5.1 / 2.2.1：整节替换为项目论文正文（这两节本轮没有文字重写差异）
    # 注意：2.2.1 是 Heading 3，不能把它当成 Heading 2 的叶子小节——那样会把
    # 同级的 2.2.2/2.2.3/2.2.4 一并删掉（曾因此丢了三节理论）。
    def exact_section_bounds(title):
        idx = next(k for k, p in enumerate(d.paragraphs) if p.text.strip() == title)
        level = int(d.paragraphs[idx].style.name.split()[-1])
        stop = len(d.paragraphs)
        for k in range(idx + 1, len(d.paragraphs)):
            name = d.paragraphs[k].style.name
            if name.startswith('Heading') and int(name.split()[-1]) <= level:
                stop = k
                break
        return idx, stop, level

    def append_md_block(anchor_para, raw_para, raw_text):
        """按 Markdown 块类型追加：公式/列表/引用/普通段落，避免把 LaTeX 源码当正文。"""
        lines = [ln for ln in raw_text.split('\n')]
        chunks, cur = [], []
        for ln in lines:
            if ln.strip().startswith('$$') or ln.strip().startswith('- ') or ln.strip().startswith('|'):
                if cur:
                    chunks.append(' '.join(cur).strip()); cur = []
                chunks.append(ln)
            else:
                cur.append(ln)
        if cur:
            chunks.append(' '.join(cur).strip())
        out = anchor_para
        for chunk in chunks:
            is_math = chunk.strip().startswith('$$')
            node = copy.deepcopy(raw_para._element)
            para = Paragraph(node, out._parent)
            replace_text(para, chunk.strip())
            out._element.addnext(node)
            if is_math:
                para.style = d.styles['Normal']
                para.alignment = 1
            else:
                para.style = raw_para.style
            out = para
        return out

    for title in ('5.1 本文工作总结', '2.2.1 孤立森林（Isolation Forest）'):
        md_title = '5.1' if title.startswith('5.1') else '2.2.1'
        src = body_of(blocks, md_title)
        start, stop, level = exact_section_bounds(title)
        protected = [d.paragraphs[j]._element for j in range(start + 1, stop)]  # 保留公式等非 md 段落
        tpl = d.paragraphs[start + 1]
        for j in range(stop - 1, start, -1):
            el = d.paragraphs[j]._element
            el.getparent().remove(el)
        anchor = d.paragraphs[start]
        for raw in src:
            if raw.strip().startswith('$$'):
                # 公式原样保留（若原节里有），避免再次出现 LaTeX 源码
                for el in protected:
                    if '$$' in ''.join(t.text or '' for t in el.iter() if t.tag.endswith('}t')):
                        anchor._element.addnext(el)
                        anchor = Paragraph(el, anchor._parent)
                        break
                continue
            anchor = append_md_block(anchor, tpl, clean(raw))
        log.append(('rebuilt', f'{title}（Heading {level}）：{len(src)} 块'))

    # 表号重排：正文新增 表 4-14（污染×预算），原“表 4-14 数据量-性能-成本”顺延为 4-15
    for para in d.paragraphs:
        if para.text.strip().startswith('表 4-14') and '数据量' in para.text:
            replace_text(para, para.text.replace('表 4-14', '表 4-15', 1))
            log.append(('renumber', '表 4-14 数据量-性能-成本 → 表 4-15'))
        elif '表 4-14' in para.text and '数据量' in para.text:
            replace_text(para, para.text.replace('表 4-14', '表 4-15'))

    # 测试计数：历史版本写过 72/73/77/79，当前 8 套共 81 项；只改数字，措辞沿用送达版
    cnt = 0
    OLD_COUNTS = ('72 项', '73 项', '77 项', '79 项')
    def _fix(text):
        for old in OLD_COUNTS:
            text = text.replace(old, '81 项')
        return text
    for para in d.paragraphs:
        full = para.text
        if any(x in full for x in OLD_COUNTS):
            replace_text(para, _fix(full))
            cnt += 1
    for table in d.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    if any(x in para.text for x in OLD_COUNTS):
                        replace_text(para, _fix(para.text))
                        cnt += 1
    # 前端契约一行：历史值 8/13/15 -> 17（补演示窗口、复核标记、上传模式切换、缺失值、列数校验用例）
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if cells and cells[0] == '前端契约' and len(cells) > 1 and cells[1] in ('8', '13', '15'):
                for run in row.cells[1].paragraphs[0].runs:
                    run.text = '17'
                cnt += 1
    log.append(('count', f'测试计数替换 {cnt} 处'))

    d.save(OUT)
    for l in log:
        print('  |  '.join(l))
    print('written', OUT)


if __name__ == '__main__':
    main('--dry' in sys.argv)
