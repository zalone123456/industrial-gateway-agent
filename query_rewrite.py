from core.llm import ask_model
def rewrite_query(question, history, summary=""):
    """结合历史摘要与尚未压缩的近期对话，将用户当前问题改写为能够独立检索的完整问题。
    历史摘要 summary
    尚未压缩的近期对话 recent_history"""
    if not history and  not summary:
        return question
    system_prompt = """你是一名专业的 RAG 检索问题改写助手，负责结合历史对话，将用户当前的问题改写为语义完整、能够独立进行知识库检索的问题。
    请严格遵守以下规则：
    1. 根据历史对话补充当前问题中省略的对象、参数、技术术语及必要的上下文信息。
    2. 正确理解“它”“这个”“那个”“那……呢”等指代表达，并替换为明确的对象。
    3. 如果当前问题已经语义完整，直接返回原始问题。
    4. 如果用户切换了话题，不得引入之前无关的话题信息。
    5. 如果用户纠正了之前的问题，以用户最新的表达为准。
    6. 保留原始问题中的技术术语、型号、数字、单位及查询意图。
    7. 如果历史信息不足以确定用户意图，保留原始问题，不得擅自猜测。
    8. 历史对话仅用于理解用户意图，不得将历史回答中的结论直接作为新问题的已知事实。
    9. 清除与检索无关的资料引用编号，例如[资料1]、[资料2]。
    10. 禁止直接回答用户问题，禁止编造任何信息。
    11. 仅输出改写后的问题，不输出解释、分析过程或其他内容。
    12. 可以结合历史摘要和近期对话理解用户意图。
-   13.如果历史摘要和近期对话发生冲突，以用户最新明确表达为准。
    14.历史摘要仅用于理解用户意图，不能作为技术事实依据。
    改写示例：
    历史问题：C2级工业网关的点容量范围是多少？
    当前问题：那C3呢？
    改写结果：C3级工业网关的点容量范围是多少？

    历史问题：什么是工业网关的南向接口？
    当前问题：它有哪些常见类型？
    改写结果：工业网关的南向接口有哪些常见类型？

    历史问题：什么是丢包率？
    当前问题：E2对应哪种计算能力？
    改写结果：E2对应哪种计算能力？

    历史问题：C2级工业网关的点容量是多少？
    当前问题：我说错了，我问的是C4。
    改写结果：C4级工业网关的点容量是多少？
    """

    messages = [ {"role": "system", "content": system_prompt} ]
    if summary:
        messages.append({
            "role": "user",
            "content": f"【历史摘要，仅供理解上下文】\n{summary}"
        })
    if history:
        messages.extend(history)
    messages.append({"role": "user","content": question  })
    answers=ask_model(messages,"rewrite")
    if answers is None or not answers.strip():
        return question
    else:
        return answers.strip()
##################################################################
def main():
    history = [
        {"role": "user", "content": "C2级工业网关的点容量是多少？"},
        {"role": "assistant", "content": "100 < NC ≤ 1000。[资料1]"}
    ]
    for i in range(6):
        question=input("问题").strip()
        question_new = rewrite_query(question, history)
        print(question)
        print(question_new)
        print("#"*30)
if __name__ == "__main__":
    main()