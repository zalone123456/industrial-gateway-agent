"""Day 25 双 Agent 端到端评测。直接运行会调用真实服务并产生费用。

从 main → run_case → score → summarize 阅读。
--preview 只看题目。--case A12 A20 只测指定会话。--verbose 显示底层调试输出。
每组重新初始化记忆，组内沿用上一轮的真实回答。参考答案只用于事后初筛。
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from contextlib import contextmanager, nullcontext, redirect_stdout
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CASES = HERE / "agent_cases.json"
OUTPUT = HERE / "agent_results"
sys.path.insert(0, str(HERE.parent))

from config import DEEPSEEK_API_KEY, SILICONFLOW_API_KEY


def load_cases():
    """运行前检查题库，避免付费调用后才发现配置错误。"""
    cases = json.loads(CASES.read_text(encoding="utf-8-sig"))
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("题库为空或编号重复")
    for case in cases:
        if not case["turns"]:
            raise ValueError(case["case_id"] + " 缺少对话")
        for turn in case["turns"]:
            e = turn["expected"]
            ok = (turn["question"].strip() and e["reference"] and e["answer_patterns"]
                  and e["route"] in ("direct_reply", "clarification", "expert")
                  and e["intent"] in ("technical", "chat", "out_of_scope")
                  and (e["intent"] == "technical") == (e["route"] != "direct_reply"))
            if e["route"] == "expert":
                status = e["answer_status"]
                ok = (ok and status in ("complete", "partial", "insufficient")
                      and bool(e["required_chunks"]) == (status != "insufficient")
                      and bool(e.get("missing_pattern")) == (status != "complete"))
            if not ok:
                raise ValueError(case["case_id"] + " 预期配置有误")
            for pattern in e["answer_patterns"] + [e.get("query_pattern", ""), e.get("missing_pattern", "")]:
                re.compile(pattern)
    return cases


def compact(text):
    """消除全半角、空格、Markdown 粗体等写法差异，保留下界与上界的开闭。"""
    text = unicodedata.normalize("NFKC", text or "").upper().replace("**", "")
    # 避免把 “C2 100 < NC” 连成 “C2100<NC”。
    text = re.sub(r"\s+", " ", text).replace("`", "")
    text = re.sub(r"(?<!\d) | (?!\d)", "", text).replace("<=", "≤").replace(">=", "≥")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text).strip()


def levels(text):
    text = unicodedata.normalize("NFKC", text or "").upper()
    return set(re.findall(r"(?<![A-Z0-9_])(?:C[1-5]|E[1-3])(?![A-Z0-9_])", text))


def valid_sources(row, expected):
    """[资料2] 是本轮 documents[1]，跨题比较时用稳定的文本块 ID。"""
    refs = row["citation_ids"]
    sources = row["sources"]
    docs = row["documents"]
    if not expected:
        return not (refs or sources or re.search(r"资料\s*\d", row["answer"]))
    inline = {int(n) for n in re.findall(r"\[资料(\d+)\]", row["answer"])}
    if inline != set(refs) or set(refs) != {s["index"] for s in sources}:
        return False
    if len(sources) != len(refs) or len(refs) != len(inline):
        return False
    for source in sources:
        n = source["index"]
        if not 1 <= n <= len(docs) or docs[n - 1]["id"] != source["id"]:
            return False
    return set(expected).issubset({s["id"] for s in sources})


def score(row, expected):
    """按预期路径选择检查项，防止漏调专家时跳过专家评分。"""
    route = expected["route"]
    need_expert = route == "expert"
    answer = compact(row["answer"])
    checks = {
        "执行成功": not row["error"] and bool(answer.strip()),
        "意图": row["intent"] == expected["intent"],
        "路由": row["route"] == route,
        "追问判断": row["need_clarification"] == (route == "clarification"),
        "专家调用": row["expert_calls"] == int(need_expert),
        "回答要点": all(re.search(p, answer) for p in expected["answer_patterns"]),
        "引用及来源": valid_sources(row, expected.get("required_chunks", [])),
    }
    if need_expert:
        status = expected["answer_status"]
        checks["回答状态"] = row["answer_status"] == status
        query = compact(row["rewritten_query"])
        checks["检索问题"] = bool(query and row["retrieval_query"]
                                 and re.search(expected.get("query_pattern", "."), query))
        if "level" in expected:
            level = expected["level"]
            checks["等级"] = (compact(row["level"]) == level and levels(row["rewritten_query"]) == {level}
                              and levels(row["retrieval_query"]) == {level})
        missing = compact(" ".join(row["missing_information"]))
        if status == "complete":
            checks["缺失信息"] = not row["missing_information"]
        else:
            checks["缺失信息"] = bool(re.search(expected["missing_pattern"], missing))
        if status == "insufficient":
            checks["拒答"] = (answer == compact("当前参考资料中没有相关信息，无法确认。")
                              and checks["回答状态"] and checks["引用及来源"] and checks["缺失信息"])
        if status == "partial":
            # “无法确认”与编造的价格、保修年限可能出现在同一条回复里。
            checks["未给出具体报价或保修期"] = not re.search(
                r"(?:[¥￥]\d|[0-9一二三四五六七八九十百千万两]+(?:元|年|个月))", answer)
            checks["部分回答"] = all(checks.values())
    else:
        checks["未检索"] = not (row["retrieval_query"] or row["answer_status"] or row["documents"])
    if "summary_only" in expected:
        # 只看提问前的记忆，防止第 7 轮自己的回答泄露答案。
        level = expected["summary_only"]
        checks["摘要保留等级"] = level in levels(row["summary_before"])
        checks["近期原文已移出等级"] = level not in row["recent_levels_before"]
    return checks


@contextmanager
def observe(agent):
    """仅在当前轮次旁听调用。原模型、专家子图和用量统计函数照常执行。"""
    import expert_agent
    from core import llm
    import memory
    import reception_agent

    trace = {"calls": [], "expert_calls": 0, "documents": []}
    run_expert = agent.run_expert
    record_usage = llm.record_usage

    def track_model(messages, task_type="other"):
        # 先登记尝试，超时或缺少 usage 时不能当作零成本。
        call = {"task_type": task_type, "usage": None, "raw": None}
        trace["calls"].append(call)
        call["raw"] = llm.ask_model(messages, task_type)
        return call["raw"]

    def track_usage(*args, **kwargs):
        record = record_usage(*args, **kwargs)
        trace["calls"][-1]["usage"] = record
        return record

    def track_expert(*args, **kwargs):
        trace["expert_calls"] += 1
        result = run_expert(*args, **kwargs)
        trace["documents"] = result["documents"]
        return result

    with (patch.object(reception_agent, "ask_model", track_model),
          patch.object(expert_agent, "ask_model", track_model),
          patch.object(memory, "ask_model", track_model),
          patch.object(llm, "record_usage", track_usage),
          patch.object(agent, "run_expert", track_expert)):
        yield trace


def total(records, key):
    """统计不全返回 None。未调用模型（例如本地冲突规则）返回 0。"""
    values = [r.get(key) for r in records]
    return None if None in values else round(sum(values), 8)


def run_case(agent, graph, case, verbose=False):
    """一组是一场独立对话。只有本组的真实历史会传给下一轮。"""
    history, recent_history, summary, count = [], [], "", 0
    for number, turn in enumerate(case["turns"], 1):
        question = turn["question"]
        print(f"\n{case['case_id']} 第 {number} 轮  {question}", flush=True)
        before = summary
        recent_levels = sorted({g for m in recent_history for g in levels(m["content"])})
        state = {}
        error = ""
        with observe(agent) as trace, (nullcontext() if verbose else redirect_stdout(None)):
            start = time.perf_counter()
            try:
                state = agent.run_multi_agent(question, graph, recent_history, summary, count) or {}
                error = state.get("error", "父图未返回有效状态")
            except Exception as exc:
                error = "父图异常 " + type(exc).__name__
            answered = time.perf_counter()
            if not error:
                try:
                    count = state["clarification_count"]
                    summary, recent_history = agent.update_memory(state, history, recent_history, summary)
                except Exception as exc:
                    error = "记忆更新异常 " + type(exc).__name__
            ready = time.perf_counter()

        reception = state.get("reception_result")
        expert = state.get("expert_answer")
        if trace["expert_calls"]:
            route = "expert"
        elif reception and reception.need_clarification:
            route = "clarification"
        elif reception and reception.direct_answer:
            route = "direct_reply"
        else:
            route = "error"

        usage = [call["usage"] or {} for call in trace["calls"]]
        row = {
            "case_id": case["case_id"], "category": case["category"], "turn": number,
            "question": question, "expected": turn["expected"], "route": route,
            "intent": reception.intent if reception else None,
            "topic": reception.topic if reception else None,
            "level": reception.level if reception else None,
            "need_clarification": reception.need_clarification if reception else None,
            "clarification_count": count,
            "rewritten_query": reception.rewritten_query if reception else None,
            "retrieval_query": state.get("retrieval_query", ""),
            "retrieval_mode": state.get("retrieval_mode", ""),
            "actual_mode": state.get("actual_mode", ""),
            "fallback_used": state.get("fallback_used", False),
            "fallback_reason": state.get("fallback_reason", ""),
            "evidence_recovered": state.get("evidence_recovered", False),
            "retry_count": state.get("retry_count", 0),
            "answer_status": expert.answer_status if expert else None,
            "answer": state.get("answer") or "",
            "citation_ids": expert.citation_ids if expert else [],
            "missing_information": expert.missing_information if expert else [],
            "sources": state.get("sources") or [], "error": error or "",
            "summary_before": before, "recent_levels_before": recent_levels,
            "summary_after": summary, "recent_messages_after": len(recent_history),
            "duration_ms": round((answered - start) * 1000, 2),
            "memory_ms": round((ready - answered) * 1000, 2),
            "total_tokens": total(usage, "total_tokens"),
            "estimated_cost": total(usage, "estimated_cost"),
            **trace,
        }
        checks = score(row, turn["expected"])
        failed = [name for name, ok in checks.items() if not ok and name != "执行成功"]
        reasons = [error or "回答为空"] if not checks["执行成功"] else []
        if failed:
            reasons.append("未通过 " + "、".join(failed))
        row.update(checks=checks, passed=not reasons, failure_reason=" / ".join(reasons))
        yield row


def rate(flags):
    flags = list(flags)
    return {"passed": sum(flags), "total": len(flags),
            "percent": round(100 * mean(flags), 2) if flags else None}


def summarize(cases, rows):
    """一组全部轮次过关才算通过。按轮统计路由，只在适用轮次统计回答状态等。"""
    passed = {}
    by_category = {}
    for case in cases:
        group = [r for r in rows if r["case_id"] == case["case_id"]]
        if len(group) != len(case["turns"]):
            continue
        ok = all(r["passed"] for r in group)
        passed[case["case_id"]] = ok
        by_category.setdefault(case["category"], []).append(ok)

    checks = sorted({key for r in rows for key in r["checks"]})
    durations = sorted(r["duration_ms"] for r in rows)
    calls = [c for row in rows for c in row["calls"]]
    return {
        "scope": "规则初筛。技术结论、语义和引用支持程度需要人工复核。",
        "planned_cases": len(cases), "planned_turns": sum(len(c["turns"]) for c in cases),
        "case_screen": rate(passed.values()), "turn_screen": rate(r["passed"] for r in rows),
        "by_category": {k: rate(v) for k, v in by_category.items()},
        "by_check": {k: rate(r["checks"][k] for r in rows if k in r["checks"]) for k in checks},
        "clarification_screen": rate(r["passed"] for r in rows if r["expected"]["route"] == "clarification"),
        "failed": [{"case_id": r["case_id"], "turn": r["turn"], "reason": r["failure_reason"]}
                   for r in rows if not r["passed"]],
        "unfinished_cases": [c["case_id"] for c in cases if c["case_id"] not in passed],
        "execution_errors": sum(bool(r["error"]) for r in rows),
        "fallback_turns": sum(r["fallback_used"] for r in rows),
        "evidence_recovered_turns": sum(r["evidence_recovered"] for r in rows),
        "expert_retries": sum(r["retry_count"] for r in rows),
        "model_attempts": dict(Counter(c["task_type"] for c in calls)),
        "calls_without_usage": sum(c["usage"] is None for c in calls),
        "total_tokens": total(rows, "total_tokens"),
        "estimated_cost": total(rows, "estimated_cost"),
        "pricing": "沿用 usage_stats 的 DeepSeek 统一空闲时段估价（元），含重试与摘要，不含向量化和重排。null 表示统计不全。",
        "response_ms": {"mean": round(mean(durations), 2), "p50": round(median(durations), 2),
                        "p95": durations[ceil(len(durations) * 0.95) - 1]},
        "mean_memory_ms": round(mean(r["memory_ms"] for r in rows), 2),
        "timing": "所有已执行轮次。响应时间仅计父图调用，P95 取向上取整的排名。记忆更新时间单列。",
    }


def review_text(row):
    """保留答案与实际证据，人工能逐条对照，查出关键词匹配不了的错误。"""
    label = "初筛通过" if row["passed"] else "需复核 · " + row["failure_reason"]
    texts = [f"## {row['case_id']} 第 {row['turn']} 轮 · {label}",
             f"实际路径　{row['route']}　回答状态　{row['answer_status'] or '无'}",
             "用户提问　" + row["question"], "参考要点　" + row["expected"]["reference"],
             "改写问题　" + (row["rewritten_query"] or "无"),
             "实际回答　" + (row["answer"] or "无")]
    for n, doc in enumerate(row["documents"], 1):
        if n in row["citation_ids"]:
            texts.append(f"**[资料{n}] {doc['id']}**\n\n{doc['content']}")
    texts.append("- [ ] 人工已核对回答内容与引用依据")
    return "\n\n".join(texts) + "\n\n"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="双 Agent 端到端评测。默认完整执行，调用真实服务。")
    parser.add_argument("--preview", action="store_true", help="只检查并预览题库，不调用 API")
    parser.add_argument("--verbose", action="store_true", help="保留项目原有的调试打印")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--case", nargs="+", type=str.upper, help="按编号选择场景，如 A12 A20")
    choice.add_argument("--limit", type=int, help="按顺序试跑前 N 组")
    args = parser.parse_args()
    cases = load_cases()
    if args.case:
        unknown = set(args.case) - {c["case_id"] for c in cases}
        if unknown:
            parser.error("未知编号 " + ", ".join(sorted(unknown)))
        cases = [c for c in cases if c["case_id"] in args.case]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("组数必须为正整数")
        cases = cases[:args.limit]
    print(f"共 {len(cases)} 组，{sum(len(c['turns']) for c in cases)} 轮对话。每组独立初始化记忆。")
    if args.preview:
        for case in cases:
            print(case["case_id"], case["category"])
            for turn in case["turns"]:
                e = turn["expected"]
                print("  ", turn["question"], "→", e["route"], e.get("answer_status", ""))
        return 0

    missing = []
    if not DEEPSEEK_API_KEY:
        missing.append("DEEPSEEK_API_KEY")
    needs_expert = any(t["expected"]["route"] == "expert" for c in cases for t in c["turns"])
    if needs_expert and not SILICONFLOW_API_KEY:
        missing.append("SILICONFLOW_API_KEY")
    if missing:
        parser.error("当前环境缺少 " + ", ".join(missing) + "。可用 --preview 离线查看题库。")

    from core import llm
    import multi_agent as agent
    import usage_stats

    graph = agent.build_multi_agent_graph()
    folder = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("本次报告目录", folder)
    write_json(folder / CASES.name, cases)
    rows = []
    no_response = 0
    # 每轮落盘，单独记录本次用量，不向日常 token_usage.jsonl 追加数据。
    with (patch.object(usage_stats, "LOG_PATH", folder / "usage.jsonl"),
          (folder / "turns.jsonl").open("w", encoding="utf-8") as out,
          (folder / "review.md").open("w", encoding="utf-8") as review):
        review.write("# 双 Agent 回答与证据复核\n\n")
        for case in cases:
            for row in run_case(agent, graph, case, args.verbose):
                rows.append(row)
                print("路由", row["route"], "状态", row["answer_status"] or "无",
                      "初筛", row["failure_reason"] or "通过", flush=True)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                review.write(review_text(row))
                review.flush()
                # 连接连续失败时停止批量消耗。正常拒答或本地规则不计为连接失败。
                silent = row["calls"] and not any(c["raw"] for c in row["calls"])
                no_response = no_response + 1 if silent else 0
                if no_response >= 2:
                    print("连续两轮未收到模型返回，已暂停。请检查网络和密钥。")
                    break
            if no_response >= 2:
                break

    report = summarize(cases, rows)
    report["thinking_config"] = llm.THINKING_CONFIG
    write_json(folder / "summary.json", report)
    print("\n========== 双 Agent 端到端评测 ==========")
    print("计划组数", len(cases), "未完成", report["unfinished_cases"] or "无")
    for title, metric in [("整组初筛", report["case_screen"]), ("按轮初筛", report["turn_screen"]),
                          ("追问场景初筛", report["clarification_screen"]), *report["by_check"].items()]:
        if metric["total"]:
            print(f"{title}  {metric['passed']}/{metric['total']}  {metric['percent']}%")
    print("每轮响应耗时(ms)", report["response_ms"], "记忆平均耗时(ms)", report["mean_memory_ms"])
    print("总 Token", report["total_tokens"], "估算费用(元)", report["estimated_cost"])
    print(report["pricing"], "终端中的 None 同样表示统计不全。")
    print("初筛未通过", report["failed"] or "无")
    print("请人工复核回答与证据", folder / "review.md")
    print("汇总报告", folder / "summary.json")
    return int(bool(report["unfinished_cases"] or report["execution_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
