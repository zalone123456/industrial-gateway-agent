from langgraph.graph import StateGraph,START,END
from typing import TypedDict
from reception_agent import ReceptionResult, reception_agent
#################################################################
class ReceptionState(TypedDict):
    question: str
    history:list
    summary:str
    reception_result: ReceptionResult | None
    clarification_count:int
    answer:str
    error:str
#######################################################################
def reception_node(state: ReceptionState):
    """调用接待Agent识别用户意图，并将结构化结果保存到共享状态中。"""
    question = state["question"]
    history = state["history"]
    summary = state["summary"]
    reception_result=reception_agent(question, history, summary)
    if reception_result is None:
        return {"error":"用途识别失败"}
    else:
        return{"reception_result":reception_result}
#######################################################################
def route_after_reception(state: ReceptionState):
    """根据接待结果决定直接回复、主动追问、交接专家或结束工作流。"""
    error=state["error"]
    reception_result=state["reception_result"]
    if error or reception_result is None:
        return "error"
    elif reception_result.need_clarification:
        return "clarification"
    elif reception_result.intent!="technical":
        return "direct_reply"
    else:
        return "handoff"
#######################################################################
def direct_reply_node(state: ReceptionState):
    """处理普通闲聊和超出业务范围的问题，返回接待Agent生成的直接回复。"""
    reception_result=state["reception_result"]
    answer = reception_result.direct_answer
    return {"answer":answer,"clarification_count":0}
#######################################################################
def clarify_node(state: ReceptionState):
    """当用户信息不足时主动追问，并限制最大连续追问次数。"""
    reception_result=state["reception_result"]
    clarification_count = state["clarification_count"]
    if clarification_count >= 2:
        answer = "请重新完整描述您的需求，以便我为您提供准确的帮助。"
        clarification_count=0
    else:
        answer = reception_result.clarification_question
        clarification_count=clarification_count+1
    return {"answer":answer,"clarification_count":clarification_count}
#######################################################################
def handoff_node(state: ReceptionState):
    """整理用户的技术需求，生成交给文档专家Agent的结构化信息。"""
    question = state["question"]
    reception_result = state["reception_result"]
    topic=reception_result.topic
    level=reception_result.level
    rewritten_query = reception_result.rewritten_query
    # 6. 整理交接信息
    answer = f"""已准备交给文档专家Agent

    原始问题：{question}
    技术主题：{topic}
    关注等级：{level if level else "未指定"}
    检索问题：{rewritten_query}
    """
    return {"answer":answer,"clarification_count":0}
#######################################################################
def build_reception_graph():
    """创建并编译接待Agent工作流，注册节点并配置条件路由。"""
    builder=StateGraph(ReceptionState)
    builder.add_node("reception_agent",reception_node)
    builder.add_node("direct_reply",direct_reply_node)
    builder.add_node("clarification",clarify_node)
    builder.add_node("handoff",handoff_node)

    builder.add_edge(START,"reception_agent")
    builder.add_conditional_edges("reception_agent",route_after_reception,
                                  {
                                      "error": END,
                                      "direct_reply": "direct_reply",
                                      "clarification": "clarification",
                                      "handoff": "handoff"
                                  })
    builder.add_edge("direct_reply",END)
    builder.add_edge("clarification",END)
    builder.add_edge("handoff",END)
    return builder.compile()
############################################################################
def run_reception(question, graph, history, clarification_count, summary=""):
    """初始化接待工作流状态，执行工作流并返回最终状态。"""
    # 1. 初始化工作流共享状态
    initial_state: ReceptionState = {
        "question": question,                        # 当前用户问题
        "history": history,                          # 传入的历史对话
        "summary": summary,                          # 历史摘要
        "reception_result": None,                    # 接待结果初始为空
        "clarification_count": clarification_count,  # 继承上一轮追问次数
        "answer": "",                                # 本轮回答
        "error": ""                                  # 错误信息
    }
    result=graph.invoke(initial_state)
    return result
###########################################################################################
def main():
    graph = build_reception_graph()
    history = []  # 保存历史对话
    clarification_count = 0  # 记录连续追问次数
    summary = ""  # 保存历史摘要
    while True:
        question=input("问题").strip()
        if not question:
            continue
        elif question=="/exit":
            return
        elif question=="/clear":
            history = []
            clarification_count = 0
            summary = ""
            print("清空完成")
            continue
        result=run_reception(question, graph, history, clarification_count, summary)
        if  result["error"]:
            print(f"{result["error"]}")
            continue
        clarification_count = result["clarification_count"]
        history.append({"role":"user","content":result["question"]})
        history.append({"role":"assistant","content":result["answer"]})
        print(result["answer"])
if __name__ == "__main__":
    main()