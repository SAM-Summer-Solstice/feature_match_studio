"""对 pandoc 导出的 DOCX 做中文学术排版微调（A4、字体、表格边框、行距、首行缩进）。

用法：
    python tools/polish_docx.py report/report.docx
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def set_run_font(run, latin: str, east_asia: str, size: float | None = None,
                 bold: bool | None = None) -> None:
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def style_font(style, latin: str, east_asia: str, size: float, bold: bool = False) -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)


def set_table_borders(table) -> None:
    """pandoc 生成的 docx 没有表格样式，这里直接写入 tblBorders 实现网格线。"""
    tbl_pr = table._element.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = tbl_pr.makeelement(qn("w:tblBorders"), {})
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = borders.makeelement(qn(f"w:{edge}"), {})
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "808080")


def shade_cell(cell, hex_color: str = "EFF3F7") -> None:
    tc_pr = cell._element.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = tc_pr.makeelement(qn("w:shd"), {})
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)


def main(path: str) -> None:
    doc = Document(path)

    # 页面：A4 + 页边距
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.6)
        section.right_margin = Cm(2.6)

    styles = doc.styles
    style_font(styles["Normal"], "Times New Roman", "宋体", 10.5)
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        if name in [s.name for s in styles]:
            style_font(styles[name], "Times New Roman", "黑体", size, bold=True)

    # 正文：1.5 倍行距 + 首行缩进 2 字符（跳过表格内段落、标题、图片段落）
    for para in doc.paragraphs:
        style_name = para.style.name or ""
        if style_name.startswith("Heading") or style_name in ("Title", "Subtitle"):
            continue
        if para._element.pPr is not None and para._element.pPr.find(qn("w:numPr")) is not None:
            continue
        if not para.text.strip():
            continue
        if para._element.findall(".//" + qn("w:drawing")):
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        pf = para.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        first = para.text.strip()[:2]
        if first in ("图 ", "表 "):
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if first == "关键":
            continue
        pf.first_line_indent = Pt(21)

    # 标题居中（一级标题）
    for para in doc.paragraphs:
        if para.style.name == "Heading 1":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 表格：网格线样式 + 表头加粗 + 小字号
    for table in doc.tables:
        set_table_borders(table)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_idx, row in enumerate(table.rows):
            for cell in row.cells:
                if r_idx == 0:
                    shade_cell(cell)
                for para in cell.paragraphs:
                    para.paragraph_format.first_line_indent = Pt(0)
                    para.paragraph_format.line_spacing = 1.0
                    para.paragraph_format.space_after = Pt(0)
                    for run in para.runs:
                        set_run_font(run, "Times New Roman", "宋体", 9,
                                     bold=True if r_idx == 0 else None)

    doc.save(path)
    print(f"[ok] 已排版：{path}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "report/report.docx"
    if not Path(target).exists():
        raise SystemExit(f"找不到文件：{target}")
    main(target)
