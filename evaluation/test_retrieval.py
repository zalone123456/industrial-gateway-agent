"""用同一套题和文本块 ID 评测检索效果，不调用回答模型。

--rerank-all 对比向量和混合检索的精排效果。--method hybrid --rerank 单独运行混合精排。
--title-all 运行标题增强的三组实验。--method bm25 --text-mode title_body 只测增强 BM25。
"""

# 建议先看文件末尾的 evaluate_retrieval()，再沿着调用顺序读各个函数。
# questions.json 提供题目和预期证据 → 检索函数返回实际排名 → 逐题打分 → 汇总并保存报告。

import argparse
import json
from math import isfinite
from time import perf_counter
import sys
from datetime import datetime
from pathlib import Path

# 题库放在 evaluation 下，检索实验报告集中保存到 retrieval_results。
# 把上一级项目目录放到模块搜索路径的开头，方便直接运行本文件时导入 chroma_demo。
HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE / "retrieval_results"
sys.path.insert(0, str(HERE.parent))

from config import EMBEDDING_MODEL, RERANK_MODEL
from knowledge.chroma_store import build_chunks, load_sections, search_documents

# strategy 决定怎么切分文档。混合检索沿用普通分块的 Chroma 集合。
STRATEGY_CONFIGS = {
    "normal": {
        "collection": "gateway_docs_v2",
        "chunking": "按章节和段落分块，保留表格与表名",
        "overlap": 0,
    },
    "paragraph_overlap": {
        "collection": "gateway_docs_overlap",
        "chunking": "按章节和段落分块，保留表格与表名，空间允许时重复上一块的最后一个段落",
        "overlap": "最多 1 个完整段落",
    },
}

# 正文模式沿用历史文件名，标题增强的完整报告和部分报告单独保存。
REPORT_FILES = {
    ("hybrid", "normal"): ("hybrid_results.json", "hybrid_partial_results.json"),
    ("vector", "normal"): ("baseline_results.json", "partial_results.json"),
    ("vector", "paragraph_overlap"): ("overlap_results.json", "overlap_partial_results.json"),
    ("bm25", "normal"): ("bm25_results.json", "bm25_partial_results.json"),
    ("bm25", "paragraph_overlap"): ("bm25_overlap_results.json", "bm25_overlap_partial_results.json"),
}


# 与 hybrid_retrieval.py 的手动实验一致。每路最多取 5 条，融合后默认评测前三名。
CANDIDATE_K = 5
RRF_K = 60
TITLE_COLLECTION = "gateway_docs_title_v1"
RERANK_POOL = 10


def report_names(method, strategy, text_mode, use_rerank=False):
    """只有普通分块支持标题增强，不允许回退到正文报告。"""
    if use_rerank:
        if method not in ("vector", "hybrid") or strategy != "normal" or text_mode != "title_body":
            raise ValueError("精排只支持普通分块、标题增强的向量或混合检索。")
        return f"title_{method}_rerank_results.json", f"title_{method}_rerank_partial_results.json"
    if text_mode == "body":
        return REPORT_FILES[method, strategy]
    if text_mode == "title_body" and strategy == "normal" and (method, strategy) in REPORT_FILES:
        return f"title_{method}_results.json", f"title_{method}_partial_results.json"
    raise ValueError(f"不支持的组合 {method}, {strategy}, {text_mode}")


def prepare_bm25(config, questions):
    """整轮评测只加载一次文档、构建一次索引。每道题都复用同一批文本块。"""
    from knowledge.bm25 import build_bm25_index

    chunks = build_chunks(load_sections(), max_chars=config["max_chars"], strategy=config["strategy"])
    # 若分块变化导致标注中的 ID 消失，应先核对题库，不能直接当成检索未命中。
    chunk_ids = {chunk["id"] for chunk in chunks}
    expected_ids = {cid for item in questions for cid in item["expected_chunk_ids"]}
    if expected_ids - chunk_ids:
        raise ValueError(f"预期文本块不存在：{sorted(expected_ids - chunk_ids)}")
    config["chunk_count"] = len(chunks)
    return chunks, build_bm25_index(chunks, text_mode=config.get("text_mode", "body"))


def retrieve_candidates(question, top_k, strategy, method, bm25_data, text_mode="body"):
    """将三种检索结果统一为按排名排列的 (文本块 ID, 原始分值, 元数据)。"""
    if method == "hybrid":
        from knowledge.hybrid import hybrid_search

        chunks, bm25 = bm25_data
        hits = hybrid_search(question, chunks, bm25, candidate_k=CANDIDATE_K,
                             top_k=top_k, rrf_k=RRF_K, text_mode=text_mode)
        if hits is None:
            return None
        rows = []
        for hit in hits:
            # 排名随问题变化，复制元数据，避免把本题排名写回共用的文本块。
            metadata = hit["metadata"].copy()
            metadata["vector_rank"] = hit["vector_rank"]
            metadata["bm25_rank"] = hit["bm25_rank"]
            rows.append((hit["id"], hit["rrf_score"], metadata))
        return rows

    if method == "bm25":
        from knowledge.bm25 import search_bm25

        chunks, bm25 = bm25_data
        hits = search_bm25(question, chunks, bm25, top_k=top_k)
        # 没有匹配词时，排序也可能返回若干零分块。过滤后允许不足 top_k 条。
        return [(hit["id"], hit["score"], hit["metadata"]) for hit in hits if hit["score"] > 0]

    if method != "vector":
        raise ValueError(f"不支持的检索方法：{method}")
    result = search_documents(question, top_k=top_k, strategy=strategy, text_mode=text_mode)
    if result is None:
        return None
    # Chroma 的 [0] 表示本次查询的第一道题。空列表表示检索成功但无候选。
    ids = result["ids"][0]
    if not ids:
        return []
    return list(zip(ids, result["distances"][0], result["metadatas"][0], strict=True))


def collect_for_rerank(question, method, bm25_data):
    """取出精排前的候选，便于区分资料没召回和重排后落选。参数与 rerank_demo 一致。"""
    if method == "hybrid":
        from knowledge.hybrid import hybrid_search

        chunks, bm25 = bm25_data
        return hybrid_search(question, chunks, bm25, candidate_k=CANDIDATE_K,
                             top_k=RERANK_POOL, rrf_k=RRF_K, text_mode="title_body")

    result = search_documents(question, top_k=RERANK_POOL, strategy="normal", text_mode="title_body")
    if result is None:
        return None
    if not result["ids"][0]:
        return []
    return [
        {"id": cid, "content": text, "metadata": metadata}
        for cid, text, metadata in zip(result["ids"][0], result["documents"][0],
                                       result["metadatas"][0], strict=True)
    ]


def rerank_rows(record, method, bm25_data, top_k):
    """调用项目的 rerank 函数，单独计时。接口失败时不拿原始排名代替精排结果。"""
    from knowledge.rerank import rerank

    question = record["question"]
    candidates = collect_for_rerank(question, method, bm25_data)
    if candidates is None:
        record["error"] = "召回失败，请检查问题向量和集合状态"
        return None
    record["candidate_ids"] = [c["id"] for c in candidates]
    if not candidates:
        return []

    ranks = {cid: rank for rank, cid in enumerate(record["candidate_ids"], start=1)}
    n = min(top_k, len(candidates))
    start = perf_counter()
    try:
        hits = rerank(question, candidates, top_n=n)
    finally:
        record["rerank_ms"] = round((perf_counter() - start) * 1000, 3)
    if not hits or len(hits) != n or len({h["id"] for h in hits}) != n:
        record["error"] = "重排序失败，返回结果为空、数量不符或包含重复 ID"
        return None

    rows = []
    for hit in hits:
        score = float(hit["rerank_score"])
        if not isfinite(score):
            record["error"] = "重排序得分无效"
            return None
        metadata = hit["metadata"].copy()
        metadata["candidate_rank"] = ranks[hit["id"]]
        if method == "hybrid":
            for key in ("vector_rank", "bm25_rank", "rrf_score"):
                metadata[key] = hit[key]
        rows.append((hit["id"], score, metadata))
    return rows


def get_first_hit_rank(expected_ids, retrieved_ids):
    """返回前三名中第一个正确文本块的排名，未命中返回 None。"""
    # expected_ids 来自题库，retrieved_ids 按当前检索方法的最终排名排列。
    # [:3] 限定前三条，start=1 让 rank 从第 1 名开始。
    for rank, chunk_id in enumerate(retrieved_ids[:3], start=1):
        if chunk_id in expected_ids:
            # 一命中就退出函数。比如正确块是 A 和 B，检索顺序为 C、B、A，返回 2。
            return rank
    # 只有前三名都没命中，或者检索列表为空，才会走到这里。
    return None


def calculate_recall(expected_ids, retrieved_ids, k=3):
    """前 k 名中找回的不同证据数 / 预期证据数。无答案题不计分。"""
    # set 会去重，同一个证据块即使被列出两次，也只算一份。
    expected = set(expected_ids)
    # 没有预期证据时分母为 0，用 None 表示这道题不参与召回率计算。
    if not expected:
        return None
    # & 取两个集合的交集。Q016 需要 9.1 和 9.2，只找回 9.2，所以得 1/2。
    found = expected & set(retrieved_ids[:k])
    return len(found) / len(expected)


def calculate_metrics(expected_ids, retrieved_ids):
    """计算单题得分。多证据题中，Hit 只需命中一个，Recall 衡量找回比例。"""
    if not expected_ids:
        return None
    # 同一个 rank 可以计算两个命中指标和倒数排名。Recall 还需要检查其余命中项。
    rank = get_first_hit_rank(expected_ids, retrieved_ids)
    return {
        "first_hit_rank": rank,
        # int(True) 为 1，int(False) 为 0，后续相加就能统计命中的题数。
        "hit_at_1": int(rank == 1),
        "hit_at_3": int(rank is not None),
        # RR 是首个命中排名的倒数。第 2 名命中得 0.5，前三名都没命中得 0。
        "rr_at_3": 1 / rank if rank is not None else 0,
        "recall_at_3": calculate_recall(expected_ids, retrieved_ids),
    }


def evaluate_question(item, top_k, strategy="normal", method="vector", bm25_data=None,
                      text_mode="body", use_rerank=False):
    """检索一道题，保留排名、原始分值和来源。失败或无答案时 metrics 为 None。"""
    # item 是 questions.json 里的一道题。预期 ID 仅用来判分，不传给检索函数。
    expected_ids = item["expected_chunk_ids"]
    # 每题生成一条 record。先设为未成功，这样提前返回时也能保留题号和失败原因。
    record = {
        "id": item["id"],
        "question": item["question"],
        "type": item["type"],
        "answerable": item["answerable"],
        "expected_chunk_ids": expected_ids,
        "expected_sections": item["expected_sections"],
        "success": False,
        "error": None,
        "retrieved": [],
        "metrics": None,
    }
    try:
        if use_rerank:
            rows = rerank_rows(record, method, bm25_data, top_k)
            value_key = "rerank_score"
        else:
            rows = retrieve_candidates(item["question"], top_k, strategy, method, bm25_data, text_mode)
            value_key = {"bm25": "score", "vector": "distance", "hybrid": "rrf_score"}[method]
        if rows is None:
            record["error"] = record["error"] or "检索未返回结果，请检查向量化和集合状态"
            return record

        ids = []
        for rank, (chunk_id, value, metadata) in enumerate(rows, start=1):
            ids.append(chunk_id)
            row = {
                "rank": rank,
                "id": chunk_id,
                value_key: float(value),
                "section": metadata["section"],
                "page": metadata["page"],
                "source": metadata["source"],
                # 按完整 ID 匹配。例如 Q001 的两个 7.2 分属不同页，只有第 8 页含数值表。
                "matched": chunk_id in expected_ids,
            }
            if method == "hybrid":
                row["vector_rank"] = metadata["vector_rank"]
                row["bm25_rank"] = metadata["bm25_rank"]
            if use_rerank:
                row["candidate_rank"] = metadata["candidate_rank"]
                if method == "hybrid":
                    row["rrf_score"] = metadata["rrf_score"]
            record["retrieved"].append(row)
    except Exception as exc:
        # 单题失败不打断整批。只记录异常类型，避免把请求中的敏感信息写进文件。
        stage = "重排序" if "rerank_ms" in record else "检索"
        record["error"] = f"{stage}异常：{type(exc).__name__}"
        return record

    # success 表示检索流程执行成功。即使没有命中，执行也可以成功。
    record["success"] = True
    # 无答案题仍保留检索排名和距离，便于查看模型可能收到的无关资料。
    if item["answerable"]:
        record["metrics"] = calculate_metrics(expected_ids, ids)
        if use_rerank:
            record["metrics"]["recall_at_2"] = calculate_recall(expected_ids, ids, k=2)
    return record


def summarize(records):
    """对每道有答案的题等权求平均。失败题需要补测，不能悄悄缩小分母。"""
    # 这三个列表分别保存有答案的题目、成功取得的单题得分，以及所有执行失败的题号。
    answerable = [r for r in records if r["answerable"]]
    scores = [r["metrics"] for r in answerable if r["success"]]
    failed_ids = [r["id"] for r in records if not r["success"]]
    # 完整题库有 20 题，其中 16 题有答案。total 是这 16 题，summary["total"] 是全部 20 题。
    total = len(answerable)
    summary = {
        "total": len(records),
        "answerable": total,
        "unanswerable": len(records) - total,
        "scored": len(scores),
        "failed": len(failed_ids),
        "failed_ids": failed_ids,
        "metrics": None,
    }
    # 要求有答案的题目全部执行成功。例如只跑通 15/16 题时，暂不公布平均分。
    if total and len(scores) == total:
        summary["metrics"] = {
            # 单题 Hit 只有 0 或 1，求和后除以有答案题数就是命中率。
            "hit_rate_at_1": sum(s["hit_at_1"] for s in scores) / total,
            "hit_rate_at_3": sum(s["hit_at_3"] for s in scores) / total,
            # MRR 是各题 RR 的平均值，未命中的题按 0 参与计算。
            "mrr_at_3": sum(s["rr_at_3"] for s in scores) / total,
            # 先算每题找回的比例再取平均。需要两份证据的题与只需一份的题权重相同。
            "recall_at_3": sum(s["recall_at_3"] for s in scores) / total,
        }
        if all("recall_at_2" in s for s in scores):
            summary["metrics"]["recall_at_2"] = sum(s["recall_at_2"] for s in scores) / total
    times = [r["rerank_ms"] for r in records if r["success"] and "rerank_ms" in r]
    if times:
        summary["timed_reranks"] = len(times)
        summary["avg_rerank_ms"] = round(sum(times) / len(times), 2)
    return summary


def print_summary(summary, title):
    """显示参与计分的题数、失败题号及四项指标。"""
    print(f"\n========== {title} ==========")
    print(f"总数 {summary['total']}，有答案 {summary['answerable']}，"
          f"无答案 {summary['unanswerable']}，已计分 {summary['scored']}，失败 {summary['failed']}")
    if summary["failed_ids"]:
        print("执行失败：", "、".join(summary["failed_ids"]))
    if "avg_rerank_ms" in summary:
        print(f"重排序平均耗时 {summary['avg_rerank_ms']:.2f} ms（成功调用 {summary['timed_reranks']} 次，含网络）")
    metrics = summary["metrics"]
    if metrics is None:
        print("没有可计分的题目，或有答案题尚未全部执行成功，暂不计算平均值。")
        return
    # .2% 会把 0.8125 显示为 81.25%，.4f 保留四位小数。报告里仍保存原始数值。
    print(f"Hit Rate@1：{metrics['hit_rate_at_1']:.2%}")
    print(f"Hit Rate@3：{metrics['hit_rate_at_3']:.2%}")
    print(f"MRR@3：{metrics['mrr_at_3']:.4f}")
    print(f"Recall@3：{metrics['recall_at_3']:.2%}")
    if "recall_at_2" in metrics:
        print(f"Recall@2：{metrics['recall_at_2']:.2%}")


def save_results(report):
    """完整结果、试跑结果和失败结果按方法及策略分开保存。"""
    config = report["config"]
    full_name, partial_name = report_names(config["method"], config["strategy"],
                                           config.get("text_mode", "body"), config.get("rerank", False))
    name = full_name if report["complete"] else partial_name
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / name
    # 把字典转成 JSON 字符串，保留中文并缩进两格。遇到 NaN 或无穷大时拒绝保存。
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    # 先写完临时文件，再替换目标文件，避免写到一半就损坏上次保存的结果。
    temp = path.with_suffix(".tmp")
    temp.write_text(data + "\n", encoding="utf-8")
    temp.replace(path)
    print(f"结果已保存到 {path}")
    return path


def load_reference(report, method, strategy, keys, text_mode="body"):
    """核对题目、预期证据和实验参数，防止把不同题库的成绩放在一起。"""
    name = report_names(method, strategy, text_mode)[0]
    path = REPORT_DIR / name
    if not path.exists():
        path = HERE / name  # 兼容早期保存在题库旁的报告
    reference = json.loads(path.read_text(encoding="utf-8"))
    config = reference["config"]
    # 早期的向量报告没有 method 和 strategy，通过集合名核对分块方式。
    if config.get("method", "vector") != method or not reference["complete"]:
        raise ValueError(f"{path.name} 方法不匹配或未完成")
    if (config.get("text_mode", "body") != text_mode or config.get("strategy", strategy) != strategy
            or config.get("rerank", False)):
        raise ValueError(f"{path.name} 文本模式或分块策略不匹配")
    collection = TITLE_COLLECTION if text_mode == "title_body" else STRATEGY_CONFIGS[strategy]["collection"]
    if method in ("vector", "hybrid") and config["collection"] != collection:
        raise ValueError(f"{path.name} 集合不匹配")
    if any(config[key] != report["config"][key] for key in keys):
        raise ValueError(f"{path.name} 实验参数不同")
    fields = ("id", "question", "answerable", "expected_chunk_ids")
    old, new = reference["results"], report["results"]
    if len(old) != len(new) or any(a[key] != b[key] for a, b in zip(old, new) for key in fields):
        raise ValueError(f"{path.name} 题目或预期证据不同")
    return reference


def original_for_title(report, text_mode="body"):
    """同一种方法前后对照，只允许检索文本以及对应集合改变。"""
    method = report["config"]["method"]
    keys = ("max_chars", "top_k", "metric_cutoff", "chunking", "overlap")
    if method in ("vector", "hybrid"):
        keys += ("embedding_model", "distance")
    if method in ("bm25", "hybrid"):
        keys += ("index", "tokenizer", "positive_scores_only", "chunk_count")
    if method == "hybrid":
        keys += ("candidate_k", "rrf_k")
    return load_reference(report, method, "normal", keys, text_mode=text_mode)


def print_comparison(report):
    """复用已保存的完整报告，避免重复请求问题向量。"""
    config = report["config"]
    method = config["method"]
    keys = ("max_chars", "top_k", "metric_cutoff")
    chunk_keys = ("chunking", "overlap")
    vector_keys = ("embedding_model", "distance")
    try:
        enhanced = config.get("text_mode") == "title_body"
        if enhanced:
            baseline = original_for_title(report)
            reports = [baseline, report]
            print(f"\n{method.upper()}        仅正文    标题+正文")
        elif method == "vector":
            baseline = load_reference(report, "vector", "normal", keys + vector_keys)
            reports = [baseline, report]
            print("\n指标             普通分块    段落重叠")
        elif method == "bm25":
            baseline = load_reference(report, "vector", config["strategy"], keys + chunk_keys)
            reports = [baseline, report]
            print("\n指标             向量检索        BM25")
        else:
            baseline = load_reference(report, "vector", "normal", keys + chunk_keys + vector_keys)
            bm25_keys = ("index", "tokenizer", "positive_scores_only", "chunk_count")
            bm25 = load_reference(report, "bm25", "normal", keys + chunk_keys + bm25_keys)
            reports = [baseline, bm25, report]
            print("\n指标             向量检索        BM25    混合检索")
        scores = [r["summary"]["metrics"] for r in reports]
        if not all(scores):
            print("缺少可比较的得分，跳过对比。")
            return
        for key, label in (("hit_rate_at_1", "Hit Rate@1"), ("hit_rate_at_3", "Hit Rate@3"),
                           ("mrr_at_3", "MRR@3"), ("recall_at_3", "Recall@3")):
            fmt = ".5f" if key == "mrr_at_3" else ".2%"
            print(f"{label:<14} " + "  ".join(f"{m[key]:>10{fmt}}" for m in scores))
        if enhanced or method == "hybrid":
            reference = "同方法的正文模式" if enhanced else "向量检索"
            print(f"\n相对{reference}，首次命中排名或召回率发生变化的题目")
            changes = 0
            for old, new in zip(baseline["results"], report["results"]):
                before, after = old["metrics"], new["metrics"]
                if not before or before == after:
                    continue
                changes += 1
                print(f"{new['id']}  首次命中 {before['first_hit_rank'] or '未命中'} → "
                      f"{after['first_hit_rank'] or '未命中'}，Recall@3 "
                      f"{before['recall_at_3']:.0%} → {after['recall_at_3']:.0%}")
            if not changes:
                print("没有变化。")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"无法对比基准报告（{exc}），本次报告已单独保存。")


def evaluate_retrieval(limit=None, top_k=3, strategy="normal", method="vector", text_mode="body",
                       use_rerank=False):
    """strategy 选择分块方式，method 选择检索方法。保留旧代码的向量检索默认值。"""
    if strategy not in STRATEGY_CONFIGS:
        raise ValueError(f"不支持的分块策略：{strategy}")
    if method == "hybrid" and strategy != "normal":
        raise ValueError("hybrid_search 目前只查询普通分块集合，请使用 normal。")
    if (method, strategy) not in REPORT_FILES:
        raise ValueError(f"不支持的检索方法：{method}")
    if text_mode not in ("body", "title_body"):
        raise ValueError(f"不支持的文本模式 {text_mode}")
    if text_mode == "title_body" and strategy != "normal":
        raise ValueError("标题增强实验仅支持 normal 普通分块。")
    config = {
        "text_mode": text_mode,
        "method": method,
        "strategy": strategy,
        "chunking": STRATEGY_CONFIGS[strategy]["chunking"],
        "overlap": STRATEGY_CONFIGS[strategy]["overlap"],
        "max_chars": 200,
        "top_k": top_k,
        "metric_cutoff": 3,
    }
    if method in ("vector", "hybrid"):
        collection = TITLE_COLLECTION if text_mode == "title_body" else STRATEGY_CONFIGS[strategy]["collection"]
        config.update(collection=collection,
                      embedding_model=EMBEDDING_MODEL, distance="cosine")
    if method in ("bm25", "hybrid"):
        config.update(index="BM25Okapi", tokenizer="jieba + lower + isalnum", positive_scores_only=True)
    # limit 控制测几道题，top_k 控制每题取几条结果。即使取回更多，也只评前三名。
    if method == "hybrid":
        config.update(candidate_k=CANDIDATE_K, rrf_k=RRF_K)
    if use_rerank:
        report_names(method, strategy, text_mode, use_rerank=True)
        if top_k != 3:
            raise ValueError("精排实验固定返回前三条，与标题增强基线一致。")
        config.update(rerank=True, rerank_model=RERANK_MODEL, rerank_pool=RERANK_POOL)
    if top_k < 3:
        raise ValueError("计算 @3 指标时，top_k 至少为 3。")
    if limit is not None and limit < 1:
        raise ValueError("limit 必须为正整数或 None。")

    # read_text 读出字符串，json.loads 将题库解析成列表，每个元素是一个问题字典。
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    if not questions:
        raise ValueError("测试集为空。")
    # 当 limit 为 None 时，[:None] 取全部题目。传入 3 时只取前三题。
    selected = questions[:limit]
    print(f"检索方法 {method}，分块策略 {strategy}，文本模式 {text_mode}，Top-K {top_k}，共 {len(selected)} 题")
    bm25_data = None
    if method in ("bm25", "hybrid"):
        # 在循环外建索引，避免 20 道题重复分词和建库。
        bm25_data = prepare_bm25(config, selected)
        print(f"本地 BM25 索引包含 {config['chunk_count']} 个文本块")
    if method in ("vector", "hybrid"):
        print(f"向量集合 {config['collection']}")
    records = []
    for item in selected:
        # 检查题库标注是否一致。bool([]) 为 False，bool(["A"]) 为 True。
        # 例如标为有答案却没有预期 ID，两个值就不相等。raise 会停止评测并指出出错题号。
        if item["answerable"] != bool(item["expected_chunk_ids"]):
            raise ValueError(f"{item['id']} 的可回答标记与预期文本块不一致。")
        print(f"\n{item['id']}  {item['question']}")
        if item["answerable"]:
            print("预期章节：", "、".join(item["expected_sections"]))
            print("预期文本块：", "、".join(item["expected_chunk_ids"]))
        else:
            print("无答案题，仅记录检索结果。")

        # 执行一次检索并保存整条记录。失败也要追加，否则汇总时会漏掉失败的题。
        record = evaluate_question(item, top_k, strategy=strategy, method=method,
                                   bm25_data=bm25_data, text_mode=text_mode, use_rerank=use_rerank)
        records.append(record)
        if use_rerank and "candidate_ids" in record:
            print("重排前的候选 ID（按原排名）", "、".join(record["candidate_ids"]))
        if not record["success"]:
            print(record["error"])
        elif not record["retrieved"]:
            print("检索成功，未返回文本块。")
        for row in record["retrieved"]:
            mark = " [命中]" if row["matched"] else ""
            if use_rerank:
                value = f"Rerank {row['rerank_score']:.6f} | 原排名 {row['candidate_rank']}"
            elif method == "hybrid":
                value = (f"RRF {row['rrf_score']:.6f} | 向量排名 {row['vector_rank']} | "
                         f"BM25排名 {row['bm25_rank']}")
            elif method == "bm25":
                value = f"得分 {row['score']:.4f}"
            else:
                value = f"距离 {row['distance']:.4f}"
            print(f"第{row['rank']}名：{row['section']} | {row['id']} | {value}{mark}")
        # 有得分字典才打印。即使四项指标全是 0，字典仍然非空，照常显示。
        score = record["metrics"]
        if score:
            print(f"Hit@1={score['hit_at_1']}  Hit@3={score['hit_at_3']}  "
                  f"RR@3={score['rr_at_3']:.4f}  Recall@3={score['recall_at_3']:.2%}")

        # 一次运行即可对照昨天手算的前三题，不重复请求 Embedding。
        if len(records) == 3 and len(selected) > 3:
            print_summary(summarize(records), "前三题核对")

    summary = summarize(records)
    # 只有整套题都跑完并且没有执行失败才更新当前策略的正式报告。正常未命中仍算跑完。
    complete = len(records) == len(questions) and summary["failed"] == 0
    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": config,
        "complete": complete,
        "summary": summary,
        "results": records,
    }
    title = "普通分块" if strategy == "normal" else "段落重叠"
    if text_mode == "title_body":
        title += " 标题增强"
    if use_rerank:
        title += " + Rerank"
    print_summary(summary, method.upper() + " " + title + ("（完整评测）" if complete else "（部分结果）"))
    save_results(report)
    if complete and not use_rerank and (text_mode == "title_body" or method in ("bm25", "hybrid") or strategy == "paragraph_overlap"):
        print_comparison(report)
    return report


def recall_at_two(record):
    """旧报告没有 Recall@2，直接从保存的 ID 计算，不需要重新调用模型。"""
    ids = [row["id"] for row in record["retrieved"]]
    return calculate_recall(record["expected_chunk_ids"], ids, k=2)


def evaluate_rerank(methods, limit=None):
    """每种精排方法只和同类型的标题增强基线对照。"""
    table = []
    for method in methods:
        report = evaluate_retrieval(limit=limit, method=method, text_mode="title_body", use_rerank=True)
        if not report["complete"]:
            print(f"{method} 只保存部分结果，不参与正式对比。")
            continue
        try:
            baseline = original_for_title(report, text_mode="title_body")
            pair = []
            for label, data in ((method, baseline), (method + "+Rerank", report)):
                metrics = data["summary"]["metrics"]
                scores = [recall_at_two(r) for r in data["results"] if r["answerable"]]
                recall2 = sum(scores) / len(scores)
                pair.append(f"{label:<16} {metrics['hit_rate_at_1']:>8.2%} {metrics['hit_rate_at_3']:>8.2%} "
                            f"{metrics['mrr_at_3']:>9.5f} {metrics['recall_at_3']:>9.2%} {recall2:>9.2%}")
            table.extend(pair)
            print(f"\n{method} 精排前后，列出重点题和指标变化题")
            for old, new in zip(baseline["results"], report["results"]):
                if not new["answerable"]:
                    continue
                before, after = old["metrics"], new["metrics"]
                r1, r2 = recall_at_two(old), recall_at_two(new)
                if (new["id"] not in ("Q001", "Q006", "Q015", "Q016") and r1 == r2
                        and all(before[k] == after[k] for k in ("first_hit_rank", "recall_at_3"))):
                    continue
                print(f"{new['id']} 首次命中 {before['first_hit_rank'] or '-'} → {after['first_hit_rank'] or '-'}"
                      f"  Recall@2 {r1:.0%} → {r2:.0%}"
                      f"  Recall@3 {before['recall_at_3']:.0%} → {after['recall_at_3']:.0%}")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"无法对比 {method} 标题增强基线（{exc}），精排报告已保存。")
    if table:
        print("\n标题增强方案        Hit@1    Hit@3     MRR@3  Recall@3  Recall@2")
        print("\n".join(table))


def evaluate_title_all(limit=None):
    """逐组复用同一份题库。仅当三组都成功时，才和各自的正文基线一起展示。"""
    enhanced = {}
    for method in ("bm25", "vector", "hybrid"):
        enhanced[method] = evaluate_retrieval(limit=limit, method=method, text_mode="title_body")

    incomplete = [method for method, report in enhanced.items() if not report["complete"]]
    if incomplete:
        print("未完成整套评测，跳过总对比。未完成的方法", ", ".join(incomplete))
        return
    try:
        rows = []
        for method in ("vector", "bm25", "hybrid"):
            report = enhanced[method]
            baseline = original_for_title(report)
            for mode, data in (("body", baseline), ("title_body", report)):
                m = data["summary"]["metrics"]
                rows.append(f"{method:<8} {mode:<11} {m['hit_rate_at_1']:>8.2%} "
                            f"{m['hit_rate_at_3']:>8.2%} {m['mrr_at_3']:>9.5f} {m['recall_at_3']:>9.2%}")
        print("\n方法     文本模式       Hit@1    Hit@3     MRR@3  Recall@3")
        print("\n".join(rows))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"无法进行六组对比（{exc}），各组结果已单独保存。")


# 直接运行本文件时开始评测。被其他脚本导入时不会自动发起检索。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用同一套题评测 BM25、向量检索或混合检索")
    parser.add_argument("--method", choices=("bm25", "vector", "hybrid"), help="默认 BM25，--method hybrid 评测混合检索")
    parser.add_argument("--strategy", choices=STRATEGY_CONFIGS, help="默认普通分块，单独传此参数时沿用向量评测")
    parser.add_argument("--limit", type=int, help="只试跑前几题，例如 --limit 3")
    parser.add_argument("--text-mode", choices=("body", "title_body"), help="默认仅正文，title_body 加入章节标题")
    parser.add_argument("--title-all", action="store_true", help="一次运行三种标题增强检索并展示六组对比")
    parser.add_argument("--rerank-all", action="store_true", help="运行两组标题增强重排序实验")
    parser.add_argument("--rerank", action="store_true", help="配合 --method vector 或 hybrid 单独评测一组重排序")
    args = parser.parse_args()
    # 兼容之前只指定 --strategy 的运行方式。直接点运行则评测普通分块的 BM25。
    method = args.method or ("vector" if args.strategy else "bm25")
    if args.rerank_all or args.rerank:
        if args.title_all or args.strategy or args.text_mode:
            parser.error("精排实验固定普通分块和标题增强，不能与其他实验模式混用")
        if args.rerank_all and (args.method or args.rerank):
            parser.error("--rerank-all 只需单独使用，可以加 --limit 试跑")
        if args.rerank and method not in ("vector", "hybrid"):
            parser.error("--rerank 需要指定 --method vector 或 --method hybrid")
        evaluate_rerank(("vector", "hybrid") if args.rerank_all else (method,), limit=args.limit)
    elif args.title_all:
        if args.method or args.strategy or args.text_mode:
            parser.error("--title-all 只需单独使用，可以加 --limit 试跑")
        evaluate_title_all(limit=args.limit)
    else:
        evaluate_retrieval(limit=args.limit, strategy=args.strategy or "normal",
                           method=method, text_mode=args.text_mode or "body")
