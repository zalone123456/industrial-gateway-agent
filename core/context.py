def format_context(results):
    """将统一格式的检索结果整理成包含资料编号、来源、页码、章节和正文的上下文字符串，供大模型使用。"""
    context = []
    for index,result in enumerate(results,start=1):
        content=result["content"]
        metadata=result["metadata"]
        text = f"""【资料{index}】
来源：{metadata["source"]}
页码：{metadata["page"]}
章节：{metadata["section"]}
正文：
{content}"""
        context.append(text)
    return "\n\n".join(context)
