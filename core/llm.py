from openai import OpenAI,APITimeoutError,APIConnectionError,APIStatusError
from usage_stats import record_usage
import time

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, LLM_MODEL, THINKING_CONFIG

##################################################
def ask_model(messages,task_type="other"):
    if not DEEPSEEK_API_KEY:
        print("Please set the environment variable DEEPSEEK_API_KEY")
        return
    try:
        client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )

        # 1. 获取当前任务的思考模式配置
        thinking_enabled = THINKING_CONFIG.get(task_type, True)

        # 2. 根据思考模式动态构建模型参数
        if thinking_enabled:
            # 开启思考模式
            thinking_params = {
                "reasoning_effort": "high",
                "extra_body": {
                    "thinking": {"type": "enabled"}
                }
            }
        else:
            # 关闭思考模式
            thinking_params = {
                "extra_body": {
                    "thinking": {"type": "disabled"}
                }
            }

        # 3. 记录模型调用开始时间
        start_time = time.perf_counter()

        # 4. 调用大模型，通过字典解包传递思考模式参数
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            stream=False,
            timeout=30,
            **thinking_params
        )


        # 计算调用耗时，秒转换为毫秒
        duration_ms = (time.perf_counter() - start_time) * 1000

        # 记录本次调用的Token消耗及费用
        record_usage(response, task_type, duration_ms, thinking_enabled)

        # 保持原有返回方式
        return response.choices[0].message.content
    except APITimeoutError as e:
        print(f"连接超时{e}")
        return
    except APIConnectionError as e:
        print(f"连接异常{e},请检查网络后重试")
        return
    except APIStatusError as e:
        print(e.status_code)
        return
##################################################################################################################
def ask_model_with_tools(messages, tools):
    """调用大模型并传入工具列表，返回包含回答内容和工具调用请求的完整消息对象。"""
    if not DEEPSEEK_API_KEY:
        print("Please set the environment variable DEEPSEEK_API_KEY")
        return
    try:
        client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        start_time = time.perf_counter()

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            stream=False,
            reasoning_effort="high",
            extra_body={"thinking": {"type": "enabled"}},
            timeout=30,
            tools=tools,
        )
        duration_ms = (time.perf_counter() - start_time) * 1000

        record_usage(response, "tool_call", duration_ms, True)

        return response.choices[0].message
    except APITimeoutError as e:
        print(f"连接超时{e}")
        return
    except APIConnectionError as e:
        print(f"连接异常{e},请检查网络后重试")
        return
    except APIStatusError as e:
        print(e.status_code)
        return
