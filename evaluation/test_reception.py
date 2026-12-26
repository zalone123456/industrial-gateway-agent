"""Day 25 接待 Agent 思考模式对照实验。

--preview 只查看题目。直接运行时，12 题 × 2 组 × 2 轮，真实调用会计费。
先读 main → run_case → score → summarize。只运行接待子图，不执行文档检索。
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from config import DEEPSEEK_API_KEY
from core import llm
import reception_agent as agent
import reception_graph
import usage_stats
from pydantic import ValidationError

CASES = HERE / "reception_cases.json"
OUTPUT = HERE / "reception_results"
MODES = {"A": True, "B": False}
LEVEL = re.compile(r"(?<![A-Z0-9_])(?:C[1-5]|E[1-3])(?![A-Z0-9_])")


def schedule(cases, repeats):
    """同一题两组紧挨着测，下一题换先后顺序。第二轮再反转，平衡预热影响。"""
    for turn in range(1, repeats + 1):
        for i, case in enumerate(cases):
            for group in ("AB" if (turn + i) % 2 else "BA"):
                yield turn, case, group


def matching_terms(text, groups):
    """每组至少命中一个同义表达。英文缩写按完整词匹配，避免把 CAN 当成 CA。"""
    text = text.upper()
    words = set(re.findall(r"[A-Z0-9_]+", text))
    compact = re.sub(r"\s+", "", text)
    return all(any(term in (words if term.isascii() else compact) for term in group)
               for group in groups)


def score(case, result, route):
    """只做规则初筛。保留实际回答，供人工复核语义及澄清质量。"""
    expected = case["expected"]
    want = expected["route"]
    result = result or {}
    checks = {
        "intent": result.get("intent") == expected["intent"],
        "route": route == want,
        "clarification_decision": result.get("need_clarification") == (want == "clarification"),
    }
    # 按预期路径选评分字段，走错路径的题也必须留在分母里。
    key = {"handoff": "rewritten_query", "clarification": "clarification_question",
           "direct_reply": "direct_answer"}[want]
    text = (result.get(key) or "").strip()
    valid = bool(text) and route == want and matching_terms(text, expected.get("terms", []))
    if want == "handoff":
        level = expected["level"]
        grades = set(LEVEL.findall(text.upper()))
        checks["level"] = ((result.get("level") or "").strip().upper() or None) == level
        # 关注具体等级时，改写不能沿用旧等级。询问所有等级时允许列举多个等级。
        grade_ok = grades == {level} if level else not grades
        if expected.get("all_capacity_levels") and len(grades) > 1:
            grade_ok = all(g.startswith("C") for g in grades)
        question_like = re.search(r"[?？]|什么|如何|多少|哪些|哪种|几级|定义|分级|范围|对应|查询|请介绍|请说明", text)
        answer_like = re.search(r"[<>＜＞≤≥]|(?:为|是)\s*(?:\d+|多点高级运算|模型实时控制)|无法确认|"
                                r"南向接口(?:是指|指的是|是工业网关提供)", text)
        checks["rewrite"] = bool(valid and grade_ok and question_like and not answer_like)
    elif want == "clarification":
        checks["clarification"] = valid
    else:
        checks["direct_reply"] = valid
    return checks


def validation_error(question, raw):
    """复用项目的格式和业务校验，便于定位重试原因。空响应单独统计。"""
    if not raw:
        return None
    try:
        result = agent.ReceptionResult.model_validate_json(raw)
    except ValidationError as exc:
        return str(exc)
    valid, reason = agent.validate_reception_result(result, question)
    return None if valid else reason


def run_case(graph, case, group, turn):
    """每题重建固定上下文。按接待层调用次数记录原始输出及用量，含重试。"""
    calls = []
    enabled = MODES[group]
    state = {
        "question": case["question"], "history": list(case.get("history", [])),
        "summary": case.get("summary", ""), "clarification_count": 0,
        "reception_result": None, "answer": "", "error": "",
    }

    def track_usage(response, task_type, duration_ms, thinking_enabled=None):
        usage = usage_stats.record_usage(response, task_type, duration_ms, thinking_enabled)
        calls[-1]["usage"] = usage
        return usage

    def track_model(messages, task_type="reception"):
        attempt = {"raw": None, "usage": None}
        calls.append(attempt)
        attempt["raw"] = llm.ask_model(messages, task_type)
        return attempt["raw"]

    # 仅在当前任务内切换开关，退出时自动还原，任何异常都不会改写项目配置。
    route = "error"
    with patch.dict(llm.THINKING_CONFIG, reception=enabled), \
         patch.object(agent, "ask_model", track_model), \
         patch.object(llm, "record_usage", track_usage):
        start = time.perf_counter()
        try:
            # 从实际执行的节点读取路由，避免用预期意图反推路由。
            for update in graph.stream(state.copy(), stream_mode="updates"):
                for node, fields in update.items():
                    state.update(fields)
                    if node != "reception_agent":
                        route = node
        except Exception as exc:
            state["error"] = f"接待子图执行异常 {type(exc).__name__}"
        elapsed = round((time.perf_counter() - start) * 1000, 2)

    for call in calls:
        call["validation_error"] = validation_error(case["question"], call["raw"])
    result = state["reception_result"]
    data = result.model_dump() if result is not None else None
    checks = score(case, data, route)
    reasons = [key for key, passed in checks.items() if not passed]
    if state["error"]:
        reasons.append(state["error"])
    if any(c["usage"] and c["usage"].get("thinking_enabled") is not enabled for c in calls):
        reasons.append("思考模式日志与实验分组不一致")
    return {
        "case_id": case["case_id"], "round": turn, "group": group,
        "thinking_enabled": enabled, "question": case["question"],
        "route": route, "result": data, "answer": state["answer"], "error": state["error"],
        "checks": checks, "passed": not reasons, "failure_reasons": reasons,
        "duration_ms": elapsed, "attempts": calls, "retry_count": max(0, len(calls) - 1),
        "rule_only": not calls and data is not None and not state["error"],
    }


def summarize(rows):
    """分母按题计算。用量按所有尝试相加，推理 Token 已包含在输出中。"""
    calls = [call for row in rows for call in row["attempts"]]
    durations = [r["duration_ms"] for r in rows]
    n = len(rows)
    stats = {
        "tasks": n, "rule_only": sum(r["rule_only"] for r in rows),
        "model_attempts": len(calls),
        "retries": sum(r["retry_count"] for r in rows),
        "validation_failures": sum(bool(c["validation_error"]) for c in calls),
        "empty_responses": sum(not c["raw"] for c in calls),
        "missing_usage": sum(c["usage"] is None for c in calls),
        "mean_ms": round(mean(durations), 2) if n else None,
        "p50_ms": round(median(durations), 2) if n else None,
        "p95_ms": sorted(durations)[ceil(n * .95) - 1] if n else None,
    }
    for name in ["passed", "intent", "route", "clarification_decision",
                 "clarification", "rewrite", "level", "direct_reply"]:
        flags = [r["passed"] for r in rows] if name == "passed" else [
            r["checks"][name] for r in rows if name in r["checks"]]
        stats[name] = {"passed": sum(flags), "total": len(flags),
                       "rate": round(mean(flags), 4) if flags else None}

    # 任一尝试未返回用量时，总量未知。额外列出已记录的部分，便于核账。
    for key in ("total_tokens", "reasoning_tokens", "cache_hit_tokens",
                "cache_miss_tokens", "estimated_cost"):
        values = [(c["usage"] or {}).get(key) for c in calls]
        recorded = round(sum(v for v in values if v is not None), 8)
        stats[key] = recorded if n and None not in values else None
        if None in values:
            stats["recorded_" + key] = recorded
    for key in ("total_tokens", "estimated_cost"):
        value = stats[key]
        stats["mean_" + key] = round(value / n, 8) if value is not None else None
    hit, miss = stats["cache_hit_tokens"], stats["cache_miss_tokens"]
    stats["cache_hit_rate"] = round(hit / (hit + miss), 4) if (
        hit is not None and miss is not None and hit + miss) else None
    return stats


def compare(rows):
    """保留全部结果，另算双方都调用了模型且记录完整的配对样本。"""
    pairs = {}
    for r in rows:
        pairs.setdefault((r["case_id"], r["round"]), {})[r["group"]] = r
    paired, excluded, differences = [], [], []
    for (case_id, turn), pair in pairs.items():
        if len(pair) == 2 and pair["A"]["passed"] != pair["B"]["passed"]:
            differences.append({"case_id": case_id, "round": turn,
                                "A": pair["A"]["failure_reasons"], "B": pair["B"]["failure_reasons"]})
        reason = ""
        if len(pair) != 2:
            reason = "缺少另一组"
        elif any(r["rule_only"] for r in pair.values()):
            reason = "本地规则"
        elif any(not r["attempts"] or not r["attempts"][-1]["raw"]
                 for r in pair.values()):
            reason = "运行失败或无响应"
        elif any(not c["usage"] or c["usage"].get("thinking_enabled") is not r["thinking_enabled"]
                 for r in pair.values() for c in r["attempts"]):
            reason = "用量缺失或分组不符"
        if reason:
            excluded.append({"case_id": case_id, "round": turn, "reason": reason})
        else:
            paired.extend(pair.values())

    def groups(data):
        return {g: summarize([r for r in data if r["group"] == g]) for g in MODES}

    return {"all": groups(rows), "paired_model": groups(paired), "excluded_pairs": excluded,
            "different_outcomes": differences,
            "failed": [f"{r['case_id']}/{r['round']}/{r['group']}" for r in rows if not r["passed"]]}


def print_summary(report):
    print("\n组别  任务  初筛通过  意图正确  路由正确  改写通过  追问通过  校验失败  重试  平均毫秒  平均Token  估算总费用(元)")
    for name, title in [("all", "全部接待任务"), ("paired_model", "仅可配对的模型任务")]:
        print(title)
        for group, s in report[name].items():
            scores = [f"{s[k]['passed']}/{s[k]['total']}" for k in
                      ("passed", "intent", "route", "rewrite", "clarification")]
            print(group, s["tasks"], *scores, s["validation_failures"], s["retries"],
                  s["mean_ms"], s["mean_total_tokens"], s["estimated_cost"])
    print("两组初筛结论不同的题目", report["different_outcomes"] or "无")
    print("需复核的失败项", report["failed"] or "无")
    print("关键词仅作初筛，请复核原始改写、追问和直接回复。None 表示无数据或统计不完整。")


def main():
    parser = argparse.ArgumentParser(description="接待 Agent 思考模式 A/B 评测，A 开启，B 关闭")
    parser.add_argument("--preview", action="store_true", help="仅预览，不调用 API")
    parser.add_argument("--repeats", type=int, default=2, help="每组每题的重复轮数，默认 2")
    parser.add_argument("--limit", type=int, help="仅试跑前 N 题")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8-sig"))
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("轮数和题数必须是正整数")
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        parser.error("请检查题库是否为空或存在重复编号")
    cases = cases[:args.limit]
    total = len(cases) * args.repeats * 2
    print(f"A 开启思考，B 关闭思考。共 {total} 个接待任务，含本地规则，不含重试。")
    if args.preview:
        for case in cases:
            print(case["case_id"], case["question"], "→", case["expected"]["route"], case["focus"])
        return 0
    if not DEEPSEEK_API_KEY:
        parser.error("当前运行环境未设置 DEEPSEEK_API_KEY。可用 --preview 离线查看题目。")

    graph = reception_graph.build_reception_graph()
    folder = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("本次实验目录", folder)
    (folder / CASES.name).write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    # 独立存放实验用量。每题追加保存，网络中断也能查看已跑过的题目。
    with patch.object(usage_stats, "LOG_PATH", folder / "usage.jsonl"), \
         (folder / "tasks.jsonl").open("w", encoding="utf-8") as out:
        for i, (turn, case, group) in enumerate(schedule(cases, args.repeats), 1):
            print(f"\n[{i}/{total}] 第{turn}轮 {group}组 {case['case_id']} {case['question']}", flush=True)
            row = run_case(graph, case, group, turn)
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print("实际路由", row["route"], "初筛", row["failure_reasons"] or "通过")
            # 两组连续完全无响应时提前停下，避免代理或密钥错误导致整批反复请求。
            if len(rows) >= 2 and all(r["attempts"] and not any(a["raw"] for a in r["attempts"])
                                      for r in rows[-2:]):
                print("连续两次任务无模型响应，已暂停。请检查网络和密钥。")
                break

    report = compare(rows)
    report.update({"planned": total, "completed": len(rows), "repeats": args.repeats,
                   "thinking_enabled": MODES, "pricing": "沿用 usage_stats 的统一空闲时段估算价",
                   "scope": "仅接待子图，含接待层重试。关键词初筛需人工复核。"})
    (folder / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    print("报告已保存", folder / "comparison.json")
    return int(len(rows) != total or any(r["error"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
