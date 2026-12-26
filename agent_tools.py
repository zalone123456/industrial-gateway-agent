from retrieval import retrieve
from core.context import format_context
import json
#######################################################
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "检索工业网关技术知识库。"
                "当用户询问工业网关的技术参数、性能要求、接口类型、"
                "功能定义及相关标准时调用此工具。"
                "普通闲聊、问候无需调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用于知识库检索的完整、明确的技术问题。"
                    }
                },
                "required": ["query"]
            }
        }
    }
]
##############################################################################################################
def search_knowledge(query):
    """检索工业网关知识库，返回包含正文、来源、页码和章节的参考资料。"""
    if not isinstance(query, str) or not query.strip():
        return "查询内容不能为空"
    results=retrieve(query,mode="rerank")
    if results is None :
        return "知识库检索失败"
    if results ==[]:
        return "未找到相关资料"
    str_result=format_context(results)
    return str_result
##############################################################################################################
tool_registry = {
    "search_knowledge": search_knowledge
}
def execute_tool(call):
    """解析并校验工具调用请求，执行对应工具，返回字符串形式的执行结果。"""
    name = call.function.name
    if name not in tool_registry:
        print("工具不存在")
        return "工具不存在"
    try:
        arguments = json.loads(call.function.arguments)
    except (json.JSONDecodeError, TypeError):
        return "工具参数JSON格式错误"
    if not isinstance(arguments, dict):
        return "工具参数必须是字典"
    if set(arguments.keys()) != {"query"}:
        return "工具参数必须且只能包含query"
    query = arguments["query"]
    if not isinstance(query, str) or not query.strip():
        return "query必须是非空字符串"
    try:
        func = tool_registry[name]
        result = func(**arguments)
        return result
    except Exception as e:
        print(f"工具执行异常：{type(e).__name__}")
        return "知识库检索失败，请稍后重试"
