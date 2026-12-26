import json
from datetime import datetime
from pathlib import Path


# Token 使用记录保存位置
LOG_PATH = Path(__file__).resolve().parent / "evaluation" / "token_usage.jsonl"


def calculate_cost(cache_hit, cache_miss, completion_tokens):
    """按照 DeepSeek Flash 空闲时段单价估算调用费用，单位为元。"""

    # 每百万 Token 的价格
    cache_hit_price = 0.02
    cache_miss_price = 1.00
    output_price = 4.00

    cost = (
        cache_hit * cache_hit_price
        + cache_miss * cache_miss_price
        + completion_tokens * output_price
    ) / 1000000

    return round(cost, 8)

def record_usage(response, task_type, duration_ms, thinking_enabled=None):
    """提取模型返回的Token用量、思考模式，计算费用并保存调用记录。"""
    usage = response.usage

    # 检查接口是否返回用量信息
    if usage is None:
        print("未获取到Token使用信息")
        return

    # 获取输入、输出以及总Token
    prompt_tokens = usage.prompt_tokens
    completion_tokens = usage.completion_tokens
    total_tokens = usage.total_tokens

    # 获取缓存命中和未命中的Token
    cache_hit = getattr(usage, "prompt_cache_hit_tokens", None)
    cache_miss = getattr(usage, "prompt_cache_miss_tokens", None)

    # 获取推理Token
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", None)

    # 缓存信息完整时才计算费用
    cost = None
    if cache_hit is not None and cache_miss is not None:
        cost = calculate_cost(
            cache_hit,
            cache_miss,
            completion_tokens
        )

    # 将本次调用信息整理成字典
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "task_type": task_type,
        "model": response.model,
        "thinking_enabled": thinking_enabled,  # 新增：思考模式
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_hit_tokens": cache_hit,
        "cache_miss_tokens": cache_miss,
        "duration_ms": round(duration_ms, 2),
        "estimated_cost": cost,
        "price_type": "off_peak"
    }

    # 创建日志所在目录
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        # 追加写入，每次调用保存一行JSON
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    except OSError as e:
        print(f"日志保存失败：{e}")

    # 在终端展示本次调用信息
    print(f"\n========== {task_type} ==========")

    if thinking_enabled is not None:
        print(f"思考模式：{'开启' if thinking_enabled else '关闭'}")

    print(f"输入Token：{prompt_tokens}")
    print(f"输出Token：{completion_tokens}")
    print(f"推理Token：{reasoning_tokens}")
    print(f"总Token：{total_tokens}")
    print(f"缓存命中：{cache_hit}")
    print(f"缓存未命中：{cache_miss}")
    print(f"调用耗时：{duration_ms:.2f} ms")
    print(f"估算费用：{cost} 元")
    print("==============================")

    return record
