"""按章节或段落切分文档。直接运行可对比第 7.5 节的四种分块方式。"""

from pathlib import Path
################################################################
# 将文本按固定字符数切分，返回文本块列表
# text：待切分的完整文本
# chunk_size：每块最多包含的字符数
def split_text(text, chunk_size):
    text_list = []
    for i in range(0, len(text), chunk_size):
            text_list.append(text[i:i+chunk_size])
    return text_list
################################################################
def split_with_overlap(text, chunk_size, overlap):
    """按照固定字符长度进行分块，并在相邻文本块之间保留指定长度的重叠内容。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size必须大于0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and {}".format(chunk_size))
    text_list = []
    for i in range(0, len(text), chunk_size - overlap):
        text_list.append(text[i:i + chunk_size])
        if i + chunk_size >= len(text):
            break
    return text_list
################################################################
# 根据 Markdown 的二级标题（## ）将文本分成章节，返回章节列表
# text：待切分的完整 Markdown 文本
def split_by_section(text):
    text_real=[]
    current=""
    text_list=text.splitlines(keepends=True)
    for t in text_list:
        if t[0:3]=="## ":
            if current:
                text_real.append(current)
            current=t
        else:
            current=current+t
    if current:
        text_real.append(current)
    return text_real
################################################################
def split_paragraph_with_overlap(section, max_chars):
    """按完整段落进行重叠分块，保护表格结构，尽量保留上一块的最后一个段落。"""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于0")

    # 按空行拆分段落，并合并表格标题和表格
    paragraphs = section.split("\n\n")
    paragraphs = merge_table_title(paragraphs)

    chunks = []  # 保存最终的文本块
    current = []  # 保存当前块中的段落

    for s in paragraphs:
        if not s.strip():
            continue
            # 尝试将新段落加入当前块
        candidate = current + [s]

            # 当前块为空，或者加入新段落后没有超长
        if not current or len("\n\n".join(candidate)) <= max_chars:
            current = candidate
        else:
            # 保存当前文本块
            chunks.append("\n\n".join(current))

            # 取出上一块的最后一个段落
            last = current[-1]

            # 尝试将最后一个段落和新段落组合
            overlap_candidate = [last, s]

            # 如果没有超长，则保留重叠段落
            if len("\n\n".join(overlap_candidate)) <= max_chars:
                current = overlap_candidate
            else:
                # 如果超长，则放弃本次重叠
                current = [s]

    # 保存最后一个文本块
    if current:
        chunks.append("\n\n".join(current))

    return chunks



################################################################
#**功能注释：**将章节按段落组合成文本块，先合并紧邻的表名和表格，尽量控制每块长度；单个段落超长时保留为独立块。
#**处理逻辑：**先按空行拆分章节并合并表名与表格，再逐个段落尝试加入当前块；超过长度时保存当前块并开始新块，最后保存剩余内容并返回所有块。
# section：一个章节的文本
# max_chars：期望的每块最大字符数
# 返回值：这个章节分成的文本块列表
def split_section_by_paragraph(section, max_chars):
    paragraph=[]
    list_section=section.split("\n\n")
    section=merge_table_title(list_section)
    current=""
    for s in section:
        if s :
            if current:
                candiate=current+"\n\n"+s
            else:
                candiate=s
            if len(candiate)<=max_chars:
               current=candiate
            else:
                if current:
                    paragraph.append(current)
                current=s
    if current:
        paragraph.append(current)
    return paragraph
#**********************************************************************
# 将紧邻的 Markdown 表格标题和表格合并为一个段落。
#paragraphs：段落列表。当前规则中，标题以 "### " 开头， 紧随其后的表格以 "|" 开头。
#返回：合并后的段落列表；不符合合并条件的段落保持原样。
def merge_table_title(paragraphs):
    table_title=[]
    flag=0
    for id,content in enumerate(paragraphs):
        if flag==1:
            flag=0
            continue
        if id<=len(paragraphs)-2:
            if content.startswith("### ") and paragraphs[id+1].startswith("|"):
                current=paragraphs[id]+"\n\n"+paragraphs[id+1]
                table_title.append(current)
                flag=1
                continue
        table_title.append(content)
    return table_title



################################################################
def add_chunk_metadata(chunks, source, page, section_title):
    """为每个文本块添加来源文件、PDF 页码和章节标题。"""
    result = []

    for chunk in chunks:
        item = {
            "content": chunk,
            "source": source,
            "page": page,
            "section_title": section_title,
        }
        result.append(item)

    return result
################################################################
# 读取 Markdown 文件，按章节分块，并对 7.5 章节进行段落分块和打印
def main():
    path=Path(__file__).resolve().parents[1] / "docs" / "industrial_gateway_clean.md"
    text=path.read_text(encoding="utf-8")
    # 按章节进行分块
    sections = split_by_section(text)

    # 找到7.5章节
    for section in sections:
        if section.startswith("## 7.5 "):

            # 提取标题、元数据和正文
            title, metadata, content = section.strip().split("\n\n", 2)

            print(f"测试章节：{title}")
            print(f"原始正文字符数：{len(content)}")

            # 分别使用四种分块方式
            results = {
                "固定长度，无重叠": split_with_overlap(content, 200, 0),
                "固定长度，重叠20字符": split_with_overlap(content, 200, 20),
                "固定长度，重叠40字符": split_with_overlap(content, 200, 40),
                "按段落重叠": split_paragraph_with_overlap(content, 200),
            }

            # 遍历每种分块方式
            for name, chunks in results.items():
                print("\n" + "=" * 60)
                print(f"分块方式：{name}")
                print(f"文本块数量：{len(chunks)}")

                # 计算所有文本块的字符数之和
                total_chars = sum(len(chunk) for chunk in chunks)

                print(f"分块后总字符数：{total_chars}")
                print(f"相比原文增加字符数：{total_chars - len(content)}")

                # 打印每个文本块
                for index, chunk in enumerate(chunks, start=1):
                    print("\n" + "-" * 50)
                    print(f"第{index}块，字符数：{len(chunk)}")
                    print(chunk)

            break
    else:
        print("没有找到7.5章节")


################################################################
if __name__=="__main__":
    main()