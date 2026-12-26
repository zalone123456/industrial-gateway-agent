"""Day 17 记忆评测。直接运行四组，或用 --group summary_v2 --limit 7 试跑。
阅读顺序为 run_group → check_query → summarize。实验只调用改写和摘要模型。
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from config import DEEPSEEK_API_KEY
from core import llm
import memory
import query_rewrite
import usage_stats

# 支持的摘要版本
SUMMARY_GROUPS = ("summary_v2", "summary_v3")

# 全部实验组
GROUPS = ("full_history", "sliding_window") + SUMMARY_GROUPS

def save_json(path, data):
    """每轮结束就保存，意外中断时保留已经完成的记录。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_query(item, query):
    """用关键词初筛五个检查点。原始改写也会保留，方便人工复核。"""
    text = re.sub(r"\s+", "", query).upper()
    suspicious = any(s in text for s in ("无法确认", "没有相关信息", "[资料", "根据资料", "回答："))
    suspicious = suspicious or len(text) > 100 or "\n" in query
    if "check" not in item:
        return None, suspicious
    matched = all(word in text for word in item["required"])
    conflict = any(word in text for word in item["forbidden"])
    return matched and not conflict and not suspicious, suspicious


def summarize(rows, calls, complete):
    """按调用累加。推理已包含在输出里，不能重复相加。"""
    passed = [row["passed"] for row in rows if row["passed"] is not None]
    stats = {
        "complete": complete,
        "rounds": len(rows),
        "rewrite_calls": sum(c["task_type"] == "rewrite" for c in calls),
        "summary_calls": sum(c["task_type"] == "summary" for c in calls),
        "passed": sum(passed),
        "checks": len(passed),
        "pass_rate": sum(passed) / len(passed) if passed else None,
        "review_turns": [row["turn"] for row in rows if row["review"]],
    }
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens",
                "cache_hit_tokens", "cache_miss_tokens", "estimated_cost", "duration_ms"):
        values = [call.get(key) for call in calls]
        # 拿不到某个字段时用 null 表示未知，避免把缺失统计成免费调用。
        stats[key] = None if None in values else round(sum(values), 8)
    return stats


def run_group(group, dialogues, folder):
    """回放一组对话。各组之间不共享历史、摘要和用量记录。"""
    history, recent_history, summary = [], [], ""
    rows, calls = [], []
    report = {"group": group, "turns": rows, "calls": calls, "complete": False}
    report_path = folder / f"{group}.json"
    log_path = folder / f"{group}_usage.jsonl"

    def tracked_model(messages, task_type):
        """在改写函数回退到原问题前捕获失败，避免误判为改写成功。"""
        call = {"turn": turn, "task_type": task_type, "success": False}
        calls.append(call)
        answer = llm.ask_model(messages, task_type)
        # 每次调用只读取本组独立日志，日常问答日志不会计入实验。
        lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
        if len(lines) != len(calls):
            raise RuntimeError(f"第 {turn} 轮 {task_type} 请求失败或用量缺失，请检查接口及日志")
        usage = json.loads(lines[-1])
        if usage["task_type"] != task_type:
            raise RuntimeError("调用类型与日志不一致")
        call.update(usage)
        if not answer or not answer.strip():
            raise RuntimeError(f"第 {turn} 轮 {task_type} 返回空文本")
        call["success"] = True
        return answer

    # 仅在本组内替换日志路径及调用入口。仍由项目原有的 ask_model 发出真实请求。
    with patch.object(usage_stats, "LOG_PATH", log_path), \
         patch.object(query_rewrite, "ask_model", tracked_model), \
         patch.object(memory, "ask_model", tracked_model):
        for turn, item in enumerate(dialogues, start=1):
            try:
                # 1. 只把之前轮次的内容送入改写模型，不能提前看到本轮固定回答。
                if group == "full_history":
                    context = history
                elif group == "sliding_window":
                    # 滑动窗口对照组固定保留最近三轮，独立于摘要策略。
                    context = history[-6:]
                else:
                    context = recent_history

                question = item["question"]
                print(f"\n{group} 第 {turn} 轮  {question}")
                query = query_rewrite.rewrite_query(question, context, summary)
                passed, suspicious = check_query(item, query)
                # 第 7、13 轮还要检查实际上下文，排除只靠提示词里的示例猜对等级。
                evidence = None
                if "history_grade" in item:
                    previous = summary + "\n" + "\n".join(m["content"] for m in context)
                    evidence = item["history_grade"] in re.sub(r"\s+", "", previous).upper()
                    passed = passed and evidence
                print("改写结果", query)
                row = {
                    "turn": turn, "question": question, "rewritten": query,
                    "history_rounds": len(context) // 2, "summary_before": summary,
                    "check": item.get("check"), "passed": passed,
                    "grade_in_history": evidence,
                    "review": suspicious or passed is False,
                }

                # 2. 各组写入相同的原始问题和固定回答，不能用模型生成的改写代替。
                pair = [{"role": "user", "content": question},
                        {"role": "assistant", "content": item["answer"]}]
                history.extend(pair)
                if group in SUMMARY_GROUPS:
                    recent_history.extend(pair)
                    # 3. 每轮都交给正式程序判断是否压缩，评测组只指定摘要版本。
                    message_count_before = len(recent_history)
                    summary, recent_history = memory.compress_history(
                        summary, recent_history, version=group
                    )

                    # 未触发或摘要生成失败时，原消息全部保留，报告不记录新摘要。
                    if len(recent_history) < message_count_before:
                        row["new_summary"] = summary
                        row["summary_chars"] = len(summary)
                        print("摘要字符数", len(summary))
                rows.append(row)
                save_json(report_path, report)
            except Exception as exc:
                report["error"] = f"第 {turn} 轮异常，{type(exc).__name__}"
                save_json(report_path, report)
                raise

    report["complete"] = len(rows) == 13
    stats = summarize(rows, calls, report["complete"])
    report["stats"] = stats
    save_json(report_path, report)
    return stats


def main():
    parser = argparse.ArgumentParser(description="对比全量历史、滑动窗口和增量摘要")
    parser.add_argument("--group", choices=GROUPS, help="只运行指定的一个实验组")
    parser.add_argument("--limit", type=int, choices=range(1, 14), default=13)
    args = parser.parse_args()
    data = json.loads((HERE / "memory_dialogues.json").read_text(encoding="utf-8-sig"))
    if len(data) != 13:
        parser.error("测试集应包含 13 轮对话")
    if args.limit > 1 and not DEEPSEEK_API_KEY:
        parser.error("当前运行环境缺少 DEEPSEEK_API_KEY")

    # 使用独立时间目录，复测不会覆盖原始结果。
    folder = HERE / "memory_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("本次报告目录", folder)
    dialogues = data[:args.limit]
    save_json(folder / "dialogues.json", dialogues)
    groups = [args.group] if args.group else GROUPS
    comparison = {}
    for group in groups:
        stats = run_group(group, dialogues, folder)
        comparison[group] = stats
        baseline = comparison.get("full_history", {}).get("total_tokens")
        if baseline and stats["total_tokens"] is not None:
            stats["token_saving_percent"] = round((1 - stats["total_tokens"] / baseline) * 100, 2)
        save_json(folder / "comparison.json", comparison)

    print("\n组别  改写次数  摘要次数  总Token  估算费用(元)  耗时(ms)  关键词初筛通过  Token节省率")
    for name, s in comparison.items():
        saving = str(s["token_saving_percent"]) + "%" if "token_saving_percent" in s else "待对照"
        print(name, s["rewrite_calls"], s["summary_calls"], s["total_tokens"],
              s["estimated_cost"], s["duration_ms"], f"{s['passed']}/{s['checks']}", saving)
        print("建议人工复核的轮次", s["review_turns"])
    print("已保存", folder / "comparison.json")


if __name__ == "__main__":
    main()
