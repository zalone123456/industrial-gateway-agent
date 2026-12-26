from pydantic import BaseModel, ValidationError
from typing import Literal
from core.llm import ask_model
import re
##########################################################################################################
class ReceptionResult(BaseModel):
    intent:Literal["chat","technical","out_of_scope"]#限制为前面学习的三种意图
    topic:str|None#	技术主题
    level:str|None#性能等级
    need_clarification:bool#是否需要追问
    clarification_question:str|None#追问内容
    rewritten_query:str|None#补全后的检索问题
    direct_answer: str | None#	闲聊或超出范围时的直接回复
##########################################################################################################
def has_level_topic_conflict(topic, level):
    """判断技术主题与性能等级是否存在明确的业务冲突。"""
    # 1. 信息不足时，暂时不判定为冲突
    if not topic or not level:
        return False
    # 2. 统一文本格式
    topic = topic.strip().upper()
    level = level.strip().upper()
    # 3. 定义不同性能等级集合
    c_levels = {"C1", "C2", "C3", "C4", "C5"}
    e_levels = {"E1", "E2", "E3"}
    # 4. 提取英文单词及缩写，避免将 CAN 误判为 CA
    words = re.findall(r"[A-Z0-9_]+", topic)
    # 5. 判断技术主题
    is_capacity = "点容量" in topic or "NC" in words
    is_edge = (
        "边缘计算" in topic
        or "计算能力" in topic
        or "CA" in words
    )
    # 6. 同时涉及两个技术主题时，暂时不判定冲突
    if is_capacity and is_edge:
        return False
    # 7. 点容量与 E 类等级冲突
    if is_capacity and level in e_levels:
        return True
    # 8. 边缘计算与 C 类等级冲突
    if is_edge and level in c_levels:
        return True
    # 9. 其他情况均未发现明确冲突
    return False
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
def has_original_question_conflict(question):
    """判断用户原始问题中是否存在明确的技术主题与性能等级冲突。"""
    # 1. 判断问题是否为空
    if not isinstance(question, str) or not question.strip():
        return False
    # 2. 统一文本格式
    question = question.strip().upper()
    # 3. 使用正则表达式提取性能等级
    levels = re.findall(
        r"(?<![A-Z0-9_])(?:C[1-5]|E[1-3])(?![A-Z0-9_])",
        question
    )
    # 4. 没有提取到等级，无法判断冲突
    if not levels:
        return False
    # 5. 存在多个不同等级时，暂时不判断冲突
    # 避免误判用户提出的等级对比问题
    if len(set(levels)) > 1:
        return False
    # 6. 获取用户提到的性能等级
    level = levels[0]
    # 7. 复用之前的函数判断技术主题与等级是否冲突
    return has_level_topic_conflict(question, level)
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
def validate_rewritten_query(question, rewritten_query):
    """校验改写后的检索问题是否存在异常，返回校验结果和错误原因。"""
    # 1. 检查改写问题是否为空
    if not isinstance(rewritten_query, str) or not rewritten_query.strip():
        return False, "改写后的检索问题不能为空"
    # 2. 去除首尾空格
    rewritten_query = rewritten_query.strip()
    # 3. 检查是否包含资料引用编号
    if re.search(r"资料\s*\d+", rewritten_query):
        return False, "改写后的问题不能包含资料引用编号"
    # 4. 检查是否直接生成了拒答内容
    refusal_keywords = [
        "无法确认",
        "无法回答",
        "无法确定",
        "资料不足",
        "没有相关信息",
        "未提供相关信息",
        "缺少相关资料"
    ]
    if any(word in rewritten_query for word in refusal_keywords):
        return False, "改写后的问题不能包含拒答内容，请重新生成检索问题"
    # 检查改写问题是否新增了分条列举的回答内容
    list_pattern = r"[：:]\s*\n\s*(?:[-*•]|\d+[.、])\s+"

    if re.search(list_pattern, rewritten_query) and not re.search(
            list_pattern, question
    ):
        return False, "改写后新增了分项列表，请只输出检索问题"
    # 5. 检查是否出现明显的回答内容
    answer_keywords = [
        "根据参考资料",
        "根据现有资料",
        "根据知识库",
        "答案是",
        "回答如下",
        "具体如下",
        "通常进入",
        "具体取决于"
    ]
    if any(word in rewritten_query for word in answer_keywords):
        return False, "疑似直接生成回答，请仅输出检索问题"
    # 6. 检查是否直接给出了技术参数结论
    answer_pattern = r"(?:点容量|计算能力)(?:范围)?(?:为|是)\s*[0-9]"
    if re.search(answer_pattern, rewritten_query):
        if not any(word in rewritten_query for word in ["是否", "吗", "？", "?"]):
            return False, "改写后的问题疑似包含技术参数答案"

    # 7. 定义性能等级的正则表达式
    level_pattern = r"(?<![A-Z0-9_])(?:C[1-5]|E[1-3])(?![A-Z0-9_])"

    # 8. 提取用户原始问题中的等级
    original_levels = set(
        re.findall(level_pattern, question.upper())
    )

    # 9. 提取改写后问题中的等级
    rewritten_levels = set(
        re.findall(level_pattern, rewritten_query.upper())
    )

    # 10. 用户明确指定单个等级时，禁止擅自修改或遗漏
    if len(original_levels) == 1:
        if original_levels != rewritten_levels:
            return False, "改写后修改或遗漏了用户明确指定的性能等级"

    # 11. 所有校验通过
    return True, ""

##########################################################################################################
def reception_agent(question, history=None, summary=""):
    """结合用户问题、近期对话和历史摘要，识别用户意图并返回结构化接待结果。"""
    # 1. 检查用户原始问题是否存在技术主题与性能等级冲突
    if has_original_question_conflict(question):
        # 2. 存在冲突时，直接构建结构化追问结果
        return ReceptionResult(
            intent="technical",
            topic=None,
            level=None,
            need_clarification=True,
            clarification_question=(
                "请问您想了解C类等级的点容量，"
                "还是E类等级的边缘计算能力？"
            ),
            rewritten_query=None,
            direct_answer=None
        )


    # 1. 构建系统提示词
    system_prompt = """你是一名工业网关技术支持系统的接待助手。
    你的职责是识别用户意图、提取关键信息、判断是否需要主动追问，
    并为后续文档专家Agent准备完整的检索问题。

    请严格遵守以下规则：

    一、意图识别
    1. chat：普通问候、闲聊、询问助手功能。
    2. technical：工业网关相关的技术参数、功能、性能、接口、
       协议、标准及产品相关咨询。
    3. out_of_scope：明确超出工业网关业务范围的问题。

    二、信息提取
    1. topic：提取用户关注的技术主题，例如点容量、南向接口、
       数据缓存、边缘计算能力等。
    2. level：提取用户关注的性能等级，例如C3、C4、E2等。
    3. 无法提取或不需要的字段填写null，禁止编造信息。

    三、历史记忆与问题补全
    1. 结合历史摘要和近期对话理解用户意图。
    2. 正确理解“它”“这个”“那C3呢”等指代和省略表达。
    3. 用户纠正之前的信息时，以用户最新明确表达为准。
    4. 用户切换话题时，不得引入之前无关的信息。
    5. 历史回答仅用于理解上下文，不能作为技术事实依据。

    四、主动澄清
    1. 当缺少完成当前任务所必需的信息时，need_clarification为true。
    2. 提出一个简短、明确、有针对性的追问。
    3. 用户信息已经充分时，不得重复追问。
    4. 用户询问全部等级时，无需指定某个具体等级。
    5. 不得因为知识库可能缺少资料而要求用户补充信息。
    6. 用户询问通用技术要求、性能指标、标准编号、合规要求或功能定义时，如果技术主题已经明确，应直接生成检索问题，无需追问具体型号、接口类型或性能等级。
    7. 区分必要信息与可选信息。只有缺少的信息会导致无法确定用户查询目标时，才允许主动追问。
    8. 如果用户的问题能够直接用于知识库检索，且不存在明显 的语义歧义或信息冲突，应优先交给文档专家Agent处理。

    五、回答与交接
    1. 普通闲聊直接生成direct_answer。
    2. 超出业务范围时，礼貌说明助手的服务范围。
    3. 技术问题信息完整时，生成能够独立检索的rewritten_query。
    4. 禁止直接回答技术问题，技术问题交给文档专家Agent处理。
    5. 需要追问时，只填写clarification_question，
       rewritten_query和direct_answer均为null。
    6. 无需追问时，clarification_question为null。
    7. direct_answer和rewritten_query不能同时存在有效内容。

    六、输出格式
    必须严格输出合法的JSON对象，包含以下七个字段，不得遗漏。
    禁止输出Markdown代码块、分析过程、解释或其他额外内容。

    {
        "intent": "technical",
        "topic": "点容量",
        "level": "C3",
        "need_clarification": false,
        "clarification_question": null,
        "rewritten_query": "C3级工业网关的点容量范围是多少？",
        "direct_answer": null
    }

    示例一：
    用户输入：我想了解某个等级的点容量。
    输出：
    {
        "intent": "technical",
        "topic": "点容量",
        "level": null,
        "need_clarification": true,
        "clarification_question": "请问您想了解哪个等级的点容量？",
        "rewritten_query": null,
        "direct_answer": null
    }

    示例二：
    用户输入：你好
    输出：
    {
        "intent": "chat",
        "topic": null,
        "level": null,
        "need_clarification": false,
        "clarification_question": null,
        "rewritten_query": null,
        "direct_answer": "你好！我是工业网关技术支持助手，有什么可以帮助您的？"
    }

    示例三：
    历史对话：用户询问C3级工业网关的点容量。
    用户输入：那C4呢？
    输出：
    {
        "intent": "technical",
        "topic": "点容量",
        "level": "C4",
        "need_clarification": false,
        "clarification_question": null,
        "rewritten_query": "C4级工业网关的点容量范围是多少？",
        "direct_answer": null
    }
    """
    # 2. 构建消息列表
    messages = [
        {"role": "system", "content": system_prompt}
    ]
    # 添加历史摘要
    if summary:
        messages.append({
            "role": "user","content": f"【历史摘要，仅供理解上下文】\n{summary}" })
    # 添加近期对话
    if history:
        messages.extend(history)
    # 添加当前用户问题
    # 添加当前用户问题，并再次强调接待Agent的职责和输出格式
    user_prompt = f"""
    【当前用户问题】
    {question}

    【任务提醒】
    1. 你当前的身份是接待Agent。
    2. 历史对话仅用于理解用户意图和补全当前问题。
    3. 禁止模仿历史助手的技术回答形式。
    4. 技术问题只进行意图识别、信息提取、主动澄清和问题补全。
    5. 禁止直接回答技术问题，禁止生成技术参数及资料引用。
    6. 严格按照系统提示词规定的七个字段输出完整的JSON对象。
    7. 禁止输出Markdown代码块、解释及其他额外内容。
    """

    messages.append({
        "role": "user",
        "content": user_prompt
    })
    for i in range(2):
        results=ask_model(messages,"reception")
        if not results:
            continue
        try:
            reception_result=ReceptionResult.model_validate_json(results)
            is_valid, error_msg = validate_reception_result(reception_result,question)
            if not is_valid:
                messages.append({
                    "role": "assistant",
                    "content": results
                })
                messages.append({"role": "user","content": f"上一次输出未通过格式校验，错误信息如下：\n{error_msg}\n"
                           "请根据错误信息修正，重新输出完整且合法的JSON。"})
                print(error_msg)
                continue
            return reception_result
        except ValidationError as e:
            # 保存模型上一次的错误输出
            messages.append({
                "role": "assistant",
                "content": results
            })

            # 将校验错误反馈给模型
            messages.append({
                "role": "user",
                "content": f"上一次输出未通过格式校验，错误信息如下：\n{e}\n"
                           "请根据错误信息修正，重新输出完整且合法的JSON。"
            })
            continue
    print("失败")
    return None
############################################################################################
def validate_reception_result(result: ReceptionResult,question:str) -> tuple[bool, str]:
    """检查接待Agent输出是否符合业务逻辑，返回校验结果和具体错误原因。"""

    # 1. 提取需要检查的字段
    intent = result.intent
    need_clarification = result.need_clarification
    clarification_question = result.clarification_question
    rewritten_query = result.rewritten_query
    direct_answer = result.direct_answer

    # 2. 需要主动追问的情况
    if need_clarification:

        # 只有技术咨询允许主动追问
        if intent != "technical":
            return False, "只有technical类型的意图才允许主动追问"

        # 必须存在有效的追问内容
        if not clarification_question or not clarification_question.strip():
            return False, "需要追问时，clarification_question必须是非空字符串"

        # 追问时不能生成检索问题
        if rewritten_query is not None:
            return False, "需要追问时，rewritten_query必须为null"

        # 追问时不能直接回答
        if direct_answer is not None:
            return False, "需要追问时，direct_answer必须为null"

        return True, ""

    # 3. 无需追问时，追问内容必须为空
    if clarification_question is not None:
        return False, "无需追问时，clarification_question必须为null"

    # 4. 信息完整的技术咨询
    if intent == "technical":

        # 必须存在有效的检索问题
        if not rewritten_query or not rewritten_query.strip():
            return False, "技术问题信息完整时，必须提供非空的rewritten_query"


        # 接待Agent不能直接回答技术问题
        if direct_answer is not None:
            return False, "技术咨询应交给文档专家Agent，direct_answer必须为null"

        # 检查模型提取的技术主题与性能等级是否冲突
        if has_level_topic_conflict(result.topic, result.level):
            return False, "topic与level存在冲突，请根据用户原始问题重新提取"

        # 检查模型改写后的检索问题是否存在等级冲突
        if has_original_question_conflict(rewritten_query):
            return False, "rewritten_query中的技术主题与性能等级冲突，请重新改写"

        # 校验改写后的检索问题
        return validate_rewritten_query(question, rewritten_query)


    # 5. 普通闲聊或超出业务范围
    if intent in ("chat", "out_of_scope"):

        # 必须存在有效的直接回复
        if not direct_answer or not direct_answer.strip():
            return False, "闲聊或超出业务范围时，必须提供非空的direct_answer"

        # 不允许生成检索问题
        if rewritten_query is not None:
            return False, "闲聊或超出业务范围时，rewritten_query必须为null"

        return True, ""

    # 6. 其他未预期情况
    return False, "无法识别的用户意图，请检查intent字段"
###########################################################################################
def main():
    while True:
        question=input("问题").strip()
        if not question:
            continue
        if question == "/exit":
            return
        reception_result=reception_agent(question,history=None,summary="")
        if reception_result is None:
            print("意图识别失败，请重新提问")
            continue
        print(reception_result.model_dump())
if __name__ == "__main__":
    main()