"""Day 23 查询增强对照实验。直接运行测 6 题，--level E2 只测一题，--preview 仅预览。

每题固定同一个接待结果，A 用补全问题，B 用增强问题。两组都用各自的查询
做向量检索和重排序。只评测表格能否被找回，不调用接待和回答模型。
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from config import SILICONFLOW_API_KEY
from evaluation.test_retrieval import RERANK_POOL, evaluate_question, summarize
from expert_agent import ExpertRequest, enhance_retrieval_query

LEVELS = ("C2", "C3", "C4", "E1", "E2", "E3")
TOP_N = 3
REPORT_DIR = HERE / "query_enhancement_results"


def build_case(level):
    """固定接待 Agent 的输出，避免两次改写不同，影响 A/B 对比。"""
    if level.startswith("C"):
        topic = "点容量"
        original = f"{level}的点容量是多少？"
        expected_id = "gateway_p8_s7.2_c01"  # 表 1，点容量性能分级
    else:
        topic = "计算能力"
        original = f"{level}对应什么计算能力？"
        expected_id = "gateway_p8_s7.5_c02"  # 表 2，边缘计算性能分级

    request = ExpertRequest(
        original_question=original,
        rewritten_query=f"{level}级工业网关的{topic}是多少？",
        topic=topic,
        level=level,
    )
    return request, expected_id


def evaluate_query(level, query, expected_id):
    """跑一次检索，同时保留重排前、后的排名。预期 ID 只用于判分。"""
    item = {
        "id": level,
        "question": query,
        "type": "parameter",
        "answerable": True,
        "expected_chunk_ids": [expected_id],
        "expected_sections": ["7.2" if level.startswith("C") else "7.5"],
    }
    # 复用已有评测函数。重排失败会记录错误，不会用向量结果冒充重排结果。
    record = evaluate_question(
        item, top_k=TOP_N, method="vector", strategy="normal",
        text_mode="title_body", use_rerank=True,
    )
    # 原评测的 first_hit_rank 只看前三名。向量候选要单独检查完整的 Top10。
    ids = record.get("candidate_ids", [])
    record["vector_rank"] = ids.index(expected_id) + 1 if expected_id in ids else None
    record["rerank_rank"] = record["metrics"]["first_hit_rank"] if record["success"] else None
    return record


def compare_ranks(a, b):
    """只比较最终 Top3，未命中时无法得知具体名次。"""
    if not a["success"] or not b["success"]:
        return "执行失败，需补测"
    before, after = a["rerank_rank"], b["rerank_rank"]
    if before is None:
        return "均未命中" if after is None else "新增命中"
    if after is None:
        return "丢失命中"
    if after == before:
        return "排名不变"
    return "排名上升" if after < before else "排名下降"


def print_record(group, record):
    """未进入指定排名范围显示未命中，接口异常单独标出。"""
    vector = record["vector_rank"] or "未命中"
    if "candidate_ids" not in record:
        vector = "失败"
    final = record["rerank_rank"] or "未命中"
    if not record["success"]:
        final = record["error"]
    print(f"  {group}  向量 Top{RERANK_POOL} {vector}，重排 Top{TOP_N} {final}")


def run_comparison(levels, preview=False):
    """同一道题先跑 A 再跑 B，全部配对成功后再汇总。"""
    pairs = []
    for level in levels:
        request, expected_id = build_case(level)
        baseline = request.rewritten_query
        enhanced = enhance_retrieval_query(request)
        print(f"\n{level}  目标文本块 {expected_id}")
        print(f"  A  {baseline}")
        print(f"  B  {enhanced}")
        if preview:
            continue

        a = evaluate_query(level, baseline, expected_id)
        print_record("A", a)
        b = evaluate_query(level, enhanced, expected_id)
        print_record("B", b)
        change = compare_ranks(a, b)
        print(f"  重排对比  {change}")
        pairs.append({"level": level, "target_id": expected_id, "A": a, "B": b, "change": change})

    if preview:
        print("\n仅预览查询，未调用检索接口。")
        return 0

    summary = {group: summarize([pair[group] for pair in pairs]) for group in ("A", "B")}
    failed = [pair["level"] for pair in pairs if not (pair["A"]["success"] and pair["B"]["success"])]
    print(f"\n有效对照 {len(pairs) - len(failed)}/{len(pairs)} 题")
    if failed:
        print("以下题目执行失败，暂不比较平均分，需补测", "、".join(failed))
    else:
        print("组别      向量Hit@10   重排Hit@1   重排Hit@3   重排MRR@3")
        for group, label in (("A", "补全"), ("B", "增强")):
            hits = sum(pair[group]["vector_rank"] is not None for pair in pairs)
            summary[group]["vector_hit_at_10"] = hits / len(pairs)
            metrics = summary[group]["metrics"]
            print(f"{group} {label}    {hits / len(pairs):8.2%}    {metrics['hit_rate_at_1']:8.2%}"
                  f"    {metrics['hit_rate_at_3']:8.2%}    {metrics['mrr_at_3']:8.4f}")

    # 每次运行单独保存。即使有接口失败，也能查到失败组、查询内容和已获得的排名。
    now = datetime.now()
    report = {
        "created_at": now.isoformat(),
        "config": {"A": "rewritten_query", "B": "enhanced_query", "strategy": "normal",
                   "text_mode": "title_body", "vector_top_k": RERANK_POOL, "rerank_top_n": TOP_N},
        "complete": not failed,
        "failed_levels": failed,
        "summary": summary,
        "pairs": pairs,
    }
    path = REPORT_DIR / now.strftime("%Y%m%d_%H%M%S_%f") / "comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("报告已保存", path)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description="对比补全问题和增强问题的表格检索效果")
    parser.add_argument("--level", type=str.upper, choices=LEVELS, help="只测指定等级，默认测全部六题")
    parser.add_argument("--preview", action="store_true", help="只查看查询和预期 ID，不调用接口")
    args = parser.parse_args()
    if not args.preview and not SILICONFLOW_API_KEY:
        parser.error("真实检索需要设置 SILICONFLOW_API_KEY，可先使用 --preview 离线预览")
    return run_comparison([args.level] if args.level else LEVELS, args.preview)


if __name__ == "__main__":
    raise SystemExit(main())
