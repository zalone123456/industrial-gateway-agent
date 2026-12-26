from typing import TypedDict
from langgraph.graph import StateGraph, START, END
# 导入接待Agent的结构化结果
from reception_agent import ReceptionResult
# 导入文档专家Agent的请求和回答对象
from expert_agent import ExpertRequest, ExpertAnswer,build_expert_request
from reception_graph import build_reception_graph, run_reception
from expert_graph import  build_expert_graph,run_expert
from memory import compress_history
##########################################################################
class MultiAgentState(TypedDict):
    """管理双Agent工作流的共享状态及任务交接信息。"""
    # ==================== 1. 用户输入 ====================
    question: str                  # 用户当前输入的原始问题
    # ==================== 2. 会话记忆 ====================
    recent_history: list           # 尚未压缩的近期历史对话
    summary: str                   # 已经压缩的累计历史摘要
    clarification_count: int       # 连续主动追问的次数
    retrieval_mode: str  # 专家请求的检索策略
    retry_count: int  # 专家回答重新生成的次数
    retrieval_query: str  # 实际发送给检索系统的问题
    actual_mode: str  # 实际使用的检索策略
    fallback_used: bool  # 是否发生自动降级
    fallback_reason: str  # 自动降级原因
    evidence_recovered: bool  # 是否恢复表格证据
    # ==================== 3. 接待Agent ====================
    reception_result: ReceptionResult | None  # 意图识别、信息提取及问题补全结果
    # ==================== 4. Agent任务交接 ====================
    expert_request: ExpertRequest | None      # 传递给文档专家的结构化请求
    # ==================== 5. 文档专家Agent ====================
    expert_answer: ExpertAnswer | None        # 专家生成的结构化回答
    # ==================== 6. 最终输出 ====================
    answer: str                    # 最终展示给用户的回答正文
    sources: list                  # 实际引用的资料来源
    error: str                     # 工作流执行过程中产生的错误信息

##########################################################################
# 在函数外部编译一次，作为模块级全局变量
reception_graph = build_reception_graph()
expert_graph=build_expert_graph()
##########################################################################
def reception_step(state: MultiAgentState):
    """调用接待子图，获取用户意图、追问次数及接待结果。"""
    question = state["question"]
    recent_history = state["recent_history"]
    summary = state["summary"]
    clarification_count = state["clarification_count"]
    result=run_reception(question,reception_graph,recent_history,clarification_count,summary)

    if result["error"]:
        return {"error": result["error"]}
    reception_result=result["reception_result"]
    if not reception_result :
        return {"error": "获得回答错误"}
    intent = reception_result.intent
    need_clarification = reception_result.need_clarification

    if intent in ["chat","out_of_scope"] or  (intent == "technical" and need_clarification):
        answer = result["answer"]
    else:
        answer = ""
    return {
        "reception_result": reception_result,
        "clarification_count": result["clarification_count"],
        "answer": answer,
        "error": result["error"],
    }
################################################################################################################
def handoff_step(state: MultiAgentState):
    """将接待Agent的识别结果转换为文档专家Agent所需的结构化请求。"""
    question = state["question"]
    reception_result = state["reception_result"]
    expert_request = build_expert_request(question, reception_result)
    if expert_request is None:
        return {"error":"专家请求构建失败"}
    return {"expert_request": expert_request,"error":""}
################################################################################################################
def expert_step(state: MultiAgentState):
    """调用文档专家子图，获取结构化回答及实际引用来源。"""
    expert_request = state["expert_request"]
    result=run_expert(expert_request,expert_graph)
    # 提取三个返回分支都需要的调试信息
    debug_info = {
        "retrieval_mode": result["retrieval_mode"],
        "retrieval_query": result["retrieval_query"],
        "actual_mode": result["actual_mode"],
        "fallback_used": result["fallback_used"],
        "fallback_reason": result["fallback_reason"],
        "evidence_recovered": result["evidence_recovered"],
        "retry_count": result["retry_count"]
    }
    if result["error"]:
        return {
            "error": result["error"],
            **debug_info
        }
    if result["expert_answer"] is None:
        return {"error": "专家回答生成失败",
             **debug_info
        }
    expert_answer=result["expert_answer"]
    return {"expert_answer": result["expert_answer"],"answer":expert_answer.answer
            ,"sources": result["sources"],"error": result["error"],
             **debug_info}
##########################################################################
def route_after_reception(state: MultiAgentState):
    """根据接待结果决定结束工作流或交接给文档专家。"""
    error=state["error"]
    reception_result=state["reception_result"]
    if error:
        return "end"
    if reception_result is None:
        return "end"
    if  reception_result.need_clarification :
        return "end"
    if reception_result.intent in ["chat","out_of_scope"] :
        return "end"
    if reception_result.intent == "technical" and not reception_result.need_clarification:
        return "handoff"
##########################################################################
def route_after_handoff(state: MultiAgentState):
    """根据专家请求构建结果，决定进入专家工作流或结束父图。"""
    error=state["error"]
    expert_request = state["expert_request"]
    if error :
        return "end"
    if expert_request is None:
        return "end"
    return "expert"
################################################################################################################
def build_multi_agent_graph():
    """创建并编译双Agent父图，注册节点并配置执行路径。"""
    # 1. 创建父图，使用 MultiAgentState 作为共享状态
    builder = StateGraph(MultiAgentState)
    # 2. 注册三个工作流节点
    builder.add_node("reception", reception_step)  # 接待节点：识别意图、主动追问、补全问题
    builder.add_node("handoff", handoff_step)      # 交接节点：构建专家请求对象
    builder.add_node("expert", expert_step)        # 专家节点：检索知识库、生成回答及提取来源

    # 3. 设置工作流入口，所有用户问题首先进入接待节点
    builder.add_edge(START, "reception")
    # 4. 配置接待节点的条件路由，判断是否需要交接给专家
    builder.add_conditional_edges(
        "reception",
        route_after_reception,
        {
            "end": END,             # 闲聊、超出范围、需要追问或发生错误，结束本轮工作流
            "handoff": "handoff"    # 技术问题明确，进入任务交接节点
        }
    )
    # 5. 配置交接节点的条件路由，判断专家请求是否构建成功
    builder.add_conditional_edges(
        "handoff",
        route_after_handoff,
        {
            "end": END,           # 专家请求构建失败，结束本轮工作流
            "expert": "expert"    # 专家请求构建成功，进入专家节点
        }
    )
    # 6. 专家节点执行完成后，结束本轮工作流
    builder.add_edge("expert", END)
    # 7. 编译并返回可执行的双Agent父图
    return builder.compile()
######################################################################################
def update_memory(result: MultiAgentState, history, recent_history, summary):
    """保存用户原始问题和最终回答，并更新近期对话及累计历史摘要。"""
    #history	保存全部原始聊天记录
    #recent_history	保存尚未压缩的聊天记录
    error=result["error"]
    if error or not result["answer"].strip():
        return summary, recent_history
    question = result["question"]
    answer=result["answer"]
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    recent_history.append({"role": "user", "content": question})
    recent_history.append({"role": "assistant", "content": answer})
    summary,recent_history=compress_history(summary,recent_history)
    return summary,recent_history
######################################################################################
def run_multi_agent(question, graph, recent_history, summary, clarification_count):
    """初始化双Agent父图状态，执行工作流并返回完整执行结果。"""
    # 1. 初始化父图共享状态
    initial_state: MultiAgentState = {
        # 用户当前输入
        "question": question,
        # 继承上一轮的会话记忆
        "recent_history": recent_history,          # 尚未压缩的近期对话
        "summary": summary,                        # 累计历史摘要
        "clarification_count": clarification_count,  # 连续追问次数
        # 每轮重新初始化Agent执行结果
        "reception_result": None,  # 接待Agent识别结果
        "expert_request": None,    # 专家请求对象
        "expert_answer": None,     # 专家结构化回答
        # 每轮重新初始化最终输出
        "answer": "",              # 最终回答正文
        "sources": [],             # 实际引用来源
        "error": "",                # 错误信息
        "retrieval_mode": "",
        "retry_count": 0,
        "retrieval_query": "",
        "actual_mode": "",
        "fallback_used": False,
        "fallback_reason": "",
        "evidence_recovered": False,
    }
    # 2. 执行双Agent父图
    result = graph.invoke(initial_state)
    # 3. 返回完整的工作流执行结果
    return result
##########################################################################

def print_debug_info(result: MultiAgentState):
    """打印双Agent工作流的调试信息，方便定位各阶段的问题。"""

    # 1. 提取父图中的结构化数据
    reception_result = result["reception_result"]  # 接待Agent识别结果
    expert_request = result["expert_request"]      # 专家交接请求
    expert_answer = result["expert_answer"]        # 专家结构化回答
    error = result["error"]                        # 工作流错误信息

    print("\n================ 调试信息 ================")

    # 2. 打印接待Agent的识别结果
    if reception_result is not None:
        print("\n========== 接待Agent ==========")
        print(f"用户意图：{reception_result.intent}")
        print(f"技术主题：{reception_result.topic}")
        print(f"关注等级：{reception_result.level}")
        print(f"是否需要追问：{reception_result.need_clarification}")
        print(f"追问内容：{reception_result.clarification_question}")
        print(f"连续追问次数：{result['clarification_count']}")

    # 3. 打印Agent之间的任务交接信息
    # 普通闲聊和主动追问不会生成专家请求
    if expert_request is not None:
        print("\n========== 任务交接 ==========")
        print(f"原始问题：{expert_request.original_question}")
        print(f"补全后的检索问题：{expert_request.rewritten_query}")
        print(f"增强后的检索问题：{result['retrieval_query']}")

    # 4. 打印文档专家Agent的执行信息
    if expert_request is not None:
        print("\n========== 文档专家Agent ==========")

        # 4.1 打印检索策略、降级信息、证据恢复及重试次数
        if result["retrieval_mode"]:
            print(f"请求检索策略：{result['retrieval_mode']}")
            print(f"实际检索策略：{result['actual_mode'] or '未确定'}")
            print(f"是否发生降级：{result['fallback_used']}")

            # 只有发生降级时，才打印降级原因
            if result["fallback_used"]:
                print(f"降级原因：{result['fallback_reason']}")

            print(f"是否恢复表格证据：{result['evidence_recovered']}")
            print(f"回答重试次数：{result['retry_count']}")

        # 4.2 打印专家生成的结构化回答信息
        if expert_answer is not None:
            print(f"回答状态：{expert_answer.answer_status}")
            print(f"引用编号：{expert_answer.citation_ids}")
            print(f"缺失信息：{expert_answer.missing_information}")

    # 5. 打印工作流执行过程中出现的错误
    if error:
        print("\n========== 错误信息 ==========")
        print(f"错误原因：{error}")

    print("\n==========================================")

##########################################################################
def main():
    graph=build_multi_agent_graph()
    history=[]
    recent_history=[]
    summary=""
    clarification_count=0
    debug = False  # 默认关闭调试模式
    # 3. 持续接收用户输入
    while True:
        question = input("问题：").strip()
        # 3.1 忽略空输入
        if not question:
            continue
        # 3.2 退出程序
        elif question == "/exit":
            print("已退出问答系统")
            return
        # 3.3 查看全部历史对话
        elif question == "/history":
            if not history:
                print("当前暂无历史记录")
                continue
            print("\n========== 历史对话 ==========")
            for item in history:
                if item["role"] == "user":
                    print(f"用户：{item['content']}")
                elif item["role"] == "assistant":
                    print(f"助手：{item['content']}\n")
            print("==============================")
            continue
        # 3.4 查看累计历史摘要
        elif question == "/summary":
            if not summary:
                print("当前暂无历史摘要")
                continue
            print("\n========== 历史摘要 ==========")
            print(summary)
            print("==============================")
            continue

        # 3.5 清空全部会话记忆
        elif question == "/clear":
            history.clear()          # 清空全部原始对话
            recent_history.clear()   # 清空尚未压缩的近期对话
            summary = ""             # 清空累计历史摘要
            clarification_count = 0  # 重置连续追问次数

            print("已清空全部会话记忆")
            continue
        elif question == "/debug":
            debug = not debug
            print("开启调试模式" if debug else "关闭调试模式")
            continue
        # 4. 调用双Agent父图（下一步编写）
        # 4. 调用双Agent父图
        result = run_multi_agent(
            question,
            graph,
            recent_history,
            summary,
            clarification_count
        )
        if debug:
            print_debug_info(result)
        # 4.1 判断工作流是否执行失败
        if result["error"]:
            print(f"执行失败：{result['error']}")
            continue

        # 4.2 更新连续追问次数，供下一轮对话使用
        clarification_count = result["clarification_count"]

        # 4.3 提取最终回答和实际引用来源
        answer = result["answer"]
        sources = result["sources"]

        # 5. 展示最终回答
        print(f"\n回答：\n{answer}")

        # 5.1 存在参考来源时，展示引用信息
        if sources:
            print("\n参考来源：")
            for source in sources:
                print(f"[资料{source['index']}] {source['source']}")
                print(f"第{source['page']}页 {source['section']}")

        # 6. 更新会话记忆（下一步编写）
        summary, recent_history = update_memory(result, history, recent_history, summary)
if __name__ == "__main__":
    main()