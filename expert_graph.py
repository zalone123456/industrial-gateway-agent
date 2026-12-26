from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from expert_agent import ExpertRequest, ExpertAnswer
from expert_agent import select_retrieval_mode, expert_retrieve
from expert_agent import generate_expert_answer
from expert_agent import validate_expert_answer
from expert_agent import enhance_retrieval_query
from expert_agent import recover_table_evidence
from core.context import format_context
####################################################################
class ExpertState(TypedDict):
    """文档专家Agent工作流的共享状态。"""

    request: ExpertRequest        # 接待Agent传来的结构化请求

    # 检索相关信息
    retrieval_query: str          # 增强后的检索问题
    retrieval_mode: str           # 请求的检索策略
    actual_mode: str              # 实际使用的检索策略
    fallback_used: bool           # 是否发生自动降级
    fallback_reason: str          # 降级原因
    evidence_recovered: bool  # 是否从候选资料中恢复了表格证据
    # 知识库资料
    candidates: list              # 原始向量检索候选资料
    documents: list               # 最终用于生成回答的资料
    context: str                  # 格式化后的参考资料

    # 专家回答
    expert_answer: ExpertAnswer | None  # 大模型生成的结构化回答
    sources: list                 # 实际引用的参考来源

    # 异常处理
    retry_count: int              # 回答重新生成次数
    error: str                    # 错误信息
####################################################################
def retrieve_node(state: ExpertState):
    """根据用户需求选择检索策略，执行知识库检索并更新共享状态。"""

    # 1. 获取接待Agent传来的专家请求
    request = state["request"]

    # 2. 根据问题类型选择检索策略
    mode = select_retrieval_mode(request)

    # 3. 对检索问题进行查询增强
    retrieval_query = enhance_retrieval_query(request)

    # 4. 执行知识库检索，获取完整检索信息
    result = expert_retrieve(retrieval_query, mode)

    evidence_recovered = False

    if not result["error"]:
    # 执行证据恢复逻辑
        new_documents, evidence_recovered = recover_table_evidence(
            request,
            result["documents"],
            result["candidates"]
        )
        if evidence_recovered:
            result["documents"] = new_documents
            result["context"] = format_context(result["documents"])


    # 5. 将检索信息更新到LangGraph共享状态
    return {
        "retrieval_query": retrieval_query,           # 增强后的检索问题
        "retrieval_mode": result["requested_mode"],  # 请求的检索策略
        "actual_mode": result["actual_mode"],        # 实际检索策略
        "fallback_used": result["fallback_used"],    # 是否发生降级
        "fallback_reason": result["fallback_reason"],# 降级原因
        "candidates": result["candidates"],          # 原始候选资料
        "documents": result["documents"],            # 最终检索资料
        "context": result["context"],                # 格式化后的参考资料
        "error": result["error"],                     # 错误信息
        "evidence_recovered": evidence_recovered
    }
####################################################################\
def route_after_retrieve(state: ExpertState):
    """根据检索结果判断下一步工作流的执行方向。"""
    error = state["error"]
    documents = state["documents"]
    if error :
        return "error"
    elif documents==[]:
        return "insufficient"
    else:
        return "answer"

####################################################################\
def insufficient_node(state: ExpertState):
    """当知识库未检索到候选资料时，直接构造资料不足的回答。"""

    # 1. 获取用户请求
    request = state["request"]

    # 2. 创建结构化回答对象
    expert_answer = ExpertAnswer(
        answer_status="insufficient",
        answer="当前参考资料中没有相关信息，无法确认。",
        citation_ids=[],
        missing_information=[request.rewritten_query]
    )

    # 3. 更新共享状态
    return {
        "expert_answer": expert_answer,
        "sources": []
    }
####################################################################\

def answer_node(state: ExpertState):
    """根据专家请求和检索上下文生成结构化回答，并更新共享状态。"""
    request = state["request"]
    context=state["context"]
    error=state["error"]
    expert_result=generate_expert_answer(request, context,error)
    return {"expert_answer": expert_result}
####################################################################\
def validate_node(state: ExpertState):
    """校验专家回答的业务规则，并统一资料不足时的拒答内容。"""

    # 1. 获取共享状态中的专家回答和检索资料
    expert_answer = state["expert_answer"]
    documents = state["documents"]

    # 2. 执行业务逻辑校验
    is_valid, error = validate_expert_answer(expert_answer, documents)

    # 3. 校验通过
    if is_valid:

        # 4. 如果资料不足，复制原对象并修改回答正文
        if expert_answer.answer_status == "insufficient":
            expert_answer = expert_answer.model_copy(
                update={
                    "answer": "当前参考资料中没有相关信息，无法确认。"
                }
            )

        # 5. 更新共享状态
        return {
            "expert_answer": expert_answer,
            "error": ""
        }

    # 6. 校验失败，返回错误信息，交给后续路由判断是否重试
    else:
        print(f"回答校验失败：{error}")
        return {"error": error}
####################################################################\
def route_after_validate(state: ExpertState):
    """根据回答校验结果和重试次数，决定提取来源、重新生成或结束工作流。"""
    error = state["error"]
    retry_count = state["retry_count"]
    if not error:
        return "source"
    if retry_count < 1:
        return "retry"
    else:
        return "error"
####################################################################\
def source_node(state: ExpertState):
    """根据专家回答中的引用编号，提取实际引用的资料来源。"""
    expert_answer = state["expert_answer"]
    documents = state["documents"]
    sources = []

    for citation_id in expert_answer.citation_ids:
        document = documents[citation_id - 1]
        metadata = document["metadata"]
        chunk_id = document["id"]

        sources.append({
            "index": citation_id,
            "id": chunk_id,
            "source": metadata["source"],
            "page": metadata["page"],
            "section": metadata["section"]
        })

    return {"sources": sources}
####################################################################\
def retry_node(state: ExpertState):
    """更新回答重试次数，为重新生成专家回答做准备。"""
    retry_count = state["retry_count"]
    retry_count = retry_count +1
    return {"retry_count": retry_count}
####################################################################\
def build_expert_graph():
    """创建并编译文档专家工作流，注册节点并配置执行路径。"""
    builder=StateGraph(ExpertState)
    builder.add_node("retrieve",retrieve_node)
    builder.add_node("answer",answer_node)
    builder.add_node("validate",validate_node)
    builder.add_node("source",source_node)
    builder.add_node("retry",retry_node)
    builder.add_node("insufficient",insufficient_node)

    builder.add_edge(START,"retrieve")
    builder.add_conditional_edges("retrieve",route_after_retrieve,
                                  {"error":END,"insufficient":"insufficient","answer":"answer"})
    builder.add_edge("insufficient",END)
    builder.add_edge("answer","validate")
    builder.add_conditional_edges("validate",route_after_validate,
                                  {"source":"source","retry":"retry","error":END})
    builder.add_edge("source",END)
    builder.add_edge("retry","answer")
    return builder.compile()
####################################################################\
def run_expert(request: ExpertRequest, graph):
    """初始化文档专家工作流状态，执行工作流并返回最终状态。"""

    # 1. 初始化共享状态
    initial_state: ExpertState = {
        "request": request,          # 接待Agent传递的请求
        "retrieval_mode": "",        # 检索策略
        "documents": [],             # 原始检索资料
        "context": "",               # 格式化后的参考资料
        "expert_answer": None,       # 专家结构化回答
        "sources": [],               # 实际引用的参考来源
        "retry_count": 0,            # 初始重试次数
        "error": "" ,                 # 错误信息
        "retrieval_query": "" ,# 实际发送给知识库的检索问题
        "actual_mode": "",  # 实际检索策略
        "fallback_used": False,  # 默认没有发生降级
        "fallback_reason": "",  # 默认没有降级原因
        "candidates": [],  # 初始候选资料为空
        "evidence_recovered": False,  # 默认没有恢复表格证据

    }

    # 2. 执行LangGraph工作流
    result = graph.invoke(initial_state)

    # 3. 返回完整的工作流状态
    return result
####################################################################\
def main():
    """手动构造专家请求，测试文档专家工作流并展示回答及参考来源。"""
    graph=build_expert_graph()
    # 2. 手动构造专家请求，模拟接待Agent传递的数据
    request = ExpertRequest(
        original_question="断网缓存至少要保存多少天？",
        rewritten_query="工业网关通用技术要求中规定断网缓存数据至少要保存多少天？",
        topic="数据缓存性能",
        level=None
    )
    result = run_expert(request, graph)
    # 查看实际检索到的文本块
    print("\n========== 检索结果 ==========")

    for index, document in enumerate(result["documents"], start=1):
        print(f"资料{index}")
        print(f"文本块ID：{document['id']}")
        print(f"正文：{document['content']}")
        print("-" * 50)
    if result["error"]:
        print(result["error"])
        return
    expert_answer=result["expert_answer"]
    # 6. 打印专家工作流运行结果
    print(f"检索到的文本块数量：{len(result['documents'])}")
    print(f"\n原始问题：{request.original_question}")
    print(f"检索问题：{request.rewritten_query}")

    print(f"\n检索策略：{result['retrieval_mode']}")
    print(f"重试次数：{result['retry_count']}")
    print(f"回答状态：{expert_answer.answer_status}")

    print(f"\n回答正文：\n{expert_answer.answer}")

    print(f"\n引用编号：{expert_answer.citation_ids}")
    print(f"缺失信息：{expert_answer.missing_information}")
    # 7. 打印实际引用的参考来源
    sources = result["sources"]

    if sources:
        print("\n参考来源：")

        for source in sources:
            print(f"[资料{source['index']}] {source['source']}")
            print(f"第{source['page']}页 {source['section']}")
            print(f"文本块ID：{source['id']}")
            print("-" * 50)
if __name__ == "__main__":
    main()