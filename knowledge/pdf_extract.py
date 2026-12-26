"""从 PDF 提取实验稿，第 8 页额外尝试将表格转换成 Markdown。"""

from pathlib import Path
import re
import pymupdf as fitz

def clean_page_text(page) -> str:
    """提取并清理当前 PDF 页中的水印、页眉和印刷页码。"""

    page_height = page.rect.height
    cleaned_blocks = []

    # 每个 block 包含文字块坐标和文字内容
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[:5]

        # 水印有可能和其他文字出现在同一个块中，
        # 因此只删除水印文字，不直接丢掉整个块。
        text = text.replace("全国团体标准信息平台", "")

        stripped_text = text.strip()

        # 清理水印后，如果文字块已经为空，就跳过
        if not stripped_text:
            continue

        # 当前页顶部 10% 范围内，且内容完全匹配标准编号
        is_header = (
            y0 < page_height * 0.10
            and stripped_text == "T/CAMETA 001006.1-2022"
        )

        # 当前页底部 10% 范围内，且内容是单独的印刷页码
        # 兼容阿拉伯数字和罗马数字，如 5、I、II
        is_footer_page_number = (
            y1 > page_height * 0.90
            and re.fullmatch(r"(?:\d+|[IVXLCDMivxlcdm]+)", stripped_text)
            is not None
        )

        if is_header or is_footer_page_number:
            continue

        cleaned_blocks.append(text)

    return "\n".join(cleaned_blocks)
def mark_headings(text):
    """给可能的编号标题添加 Markdown 二级标题标记。"""
    marked_lines = []

    # 匹配“7 标题”“7.3 标题”“7.3.1 标题”等行
    heading_pattern = re.compile(r"^(\d+(?:\.\d+)*)\s+(\S.*)$")

    for line in text.splitlines(keepends=True):
        # 用去掉首尾空白的内容判断，但保留原始行的换行
        if heading_pattern.fullmatch(line.strip()):
            marked_lines.append("## " + line)
        else:
            marked_lines.append(line)

    return "".join(marked_lines)
def table_to_markdown(rows):
    """将提取出的二维单元格列表转换成 Markdown。"""
    if not rows:
        return ""
    count = max(len(row) for row in rows)
    if not count:
        return ""
    lines = []
    for row in rows:
        cells = [" ".join(str(value or "").split()).replace("|", r"\|") for value in row]
        cells += [""] * (count - len(cells))
        lines.append("| " + " | ".join(cells) + " |")
    lines.insert(1, "| " + " | ".join(["---"] * count) + " |")
    return "\n".join(lines)


def clean_page_with_tables(page, page_number):
    """保留正文顺序；仅将可识别的表格替换为 Markdown。"""
    found = page.find_tables().tables
    accepted = []
    for table in found:
        rows = table.extract()
        if table.col_count >= 2 and len(rows) >= 2:
            accepted.append({"rect": fitz.Rect(table.bbox), "text": table_to_markdown(rows), "placed": False})
        else:
            print(f"第 {page_number} 页有表格未能可靠识别，保留原始文本，请人工核对。")
    if not accepted:
        return clean_page_text(page)

    output = []
    height = page.rect.height
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            text = text.replace("全国团体标准信息平台", "")
            stripped = text.strip()
            if not stripped:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if y0 < height * 0.10 and stripped == "T/CAMETA 001006.1-2022":
                continue
            if y1 > height * 0.90 and re.fullmatch(r"(?:\d+|[IVXLCDMivxlcdm]+)", stripped):
                continue
            center = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
            matched = next((item for item in accepted if item["rect"].contains(center)), None)
            if matched:
                if not matched["placed"]:
                    output.append("\n" + matched["text"] + "\n")
                    matched["placed"] = True
                continue
            output.append(text)
    for item in accepted:
        if not item["placed"]:
            print(f"第 {page_number} 页的表格未能定位到正文，请人工检查。")
    return "\n".join(output)


def extract_pdf_text(pdf_path: Path, output_path: Path) -> None:
    """逐页提取 PDF 文字，并保存为 UTF-8 文本文件。"""

    if not pdf_path.exists():
        print(f"找不到 PDF 文件：{pdf_path}")
        return

    # 使用 with 打开 PDF，处理结束后自动关闭文件
    with fitz.open(pdf_path) as pdf:
        print(f"PDF 总页数：{len(pdf)}")

        # 打开输出文件，后面逐页写入
        with output_path.open("w", encoding="utf-8") as output_file:
            for page_index, page in enumerate(pdf):
                page_number = page_index + 1
                text = clean_page_with_tables(page, page_number) if page_number == 8 else clean_page_text(page)
                text = mark_headings(text)

                # 将页码和提取结果写入文件
                output_file.write(f"\n{'=' * 20} 第 {page_number} 页 {'=' * 20}\n")
                output_file.write(text)
                output_file.write("\n")

                # 在终端显示每页的提取情况
                print(f"第 {page_number} 页：提取到 {len(text)} 个字符")

    print(f"\n提取完成，结果保存在：{output_path}")


if __name__ == "__main__":
    pdf_path = Path(__file__).resolve().parents[1] / "docs" / "工业网关通用技术要求.pdf"

    # 提取结果保存在 PDF 所在目录
    output_path = pdf_path.parent / f"{pdf_path.stem}_表格插入实验.md"

    extract_pdf_text(pdf_path, output_path)
