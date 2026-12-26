"""按文本块 ID 合并向量检索和 BM25 排名，使用 RRF 排序。"""

import sys
from pathlib import Path

# 从 PyCharm 直接运行此文件时，把项目根目录加入模块搜索路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowledge.bm25 import build_bm25_index, search_bm25
from knowledge.chroma_store import build_chunks, load_sections, search_documents


def rrf_fusion(vector_ids, bm25_ids, k=60):
    """根据向量检索和BM25检索的排名计算RRF融合得分，并按得分降序返回结果。"""
    #vector_ids	列表	向量检索返回的文本块ID，按照排名排列 vector_ids = ["A", "B", "C"]
    #bm25_ids	列表	BM25检索返回的文本块ID，按照排名排列bm25_ids = ["B", "C", "D"]
    scores = {}
    for index,content in enumerate(vector_ids,start=1):
        score=1/(k+index)
        scores[content] = score
    for index,content in enumerate(bm25_ids,start=1):
        score = 1 / (k + index)
        scores[content] = scores.get(content, 0) + score
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
############################################################
def hybrid_search(question, chunks, bm25, candidate_k=5, top_k=3, rrf_k=60,text_mode="body"):
    """融合向量检索和 BM25 排名，返回带正文、元数据和两路原始排名的文本块。

    chunks 是普通分块列表，bm25 必须用同一份 chunks 按原顺序建好。
    candidate_k 控制每路取多少个候选，top_k 控制最终返回几条，rrf_k 是平滑常数。
    """
    # 1. 两种检索都使用用户的原问题。向量库也要与 chunks 使用相同的分块策略。
    vector_result = search_documents(question, top_k=candidate_k, strategy="normal",text_mode=text_mode)
    if vector_result is None:
        # 和评测脚本的约定一致，None 表示检索失败，[] 表示检索成功但没有候选。
        return None

    # 2. Chroma 按问题分组，[0] 取出第一个问题的所有候选 ID，保留原排名。
    vector_ids = vector_result["ids"][0]

    # 3. BM25 返回字典列表。零分块没有匹配词，不能让它们凭排序位置获得 RRF 得分。
    bm25_hits = search_bm25(question, chunks, bm25, top_k=candidate_k)
    bm25_ids = []
    for hit in bm25_hits:
        if hit["score"] > 0:
            bm25_ids.append(hit["id"])

    # 4. RRF 按 ID 累加两路贡献，返回按融合得分降序排列的 (文本块 ID, 得分) 列表。
    fused_scores = rrf_fusion(vector_ids, bm25_ids, k=rrf_k)

    # 5. 融合后只剩 ID 和得分。用 ID 作键，才能找回原来的正文、元数据和排名。
    chunk_by_id = {}
    for chunk in chunks:
        chunk_by_id[chunk["id"]] = chunk

    # 例如向量结果是 [A, B]，BM25 结果是 [B, C]，那么 B 的两个排名分别是 2 和 1。
    vector_ranks = {}
    for rank, chunk_id in enumerate(vector_ids, start=1):
        vector_ranks[chunk_id] = rank

    bm25_ranks = {}
    for rank, chunk_id in enumerate(bm25_ids, start=1):
        bm25_ranks[chunk_id] = rank

    # 6. 只取融合后的前 top_k 条。每轮解包一个元组，组装一条完整结果。
    results = []
    for chunk_id, rrf_score in fused_scores[:top_k]:
        # 用当前 ID 查原文。若查不到，说明向量库和本地文本块可能不一致。
        if chunk_id not in chunk_by_id:
            raise ValueError(f"本地缺少文本块 {chunk_id}，请检查向量库和分块策略")
        chunk = chunk_by_id[chunk_id]

        results.append({
            "id": chunk_id,
            "content": chunk["content"],     # 该文本块的原文
            "metadata": chunk["metadata"],   # 来源、页码、章节等信息
            "rrf_score": rrf_score,           # 两路排名融合后的得分
            # 某一路没找到该 ID 时，get() 返回 None，保留另一路的真实排名。
            "vector_rank": vector_ranks.get(chunk_id),
            "bm25_rank": bm25_ranks.get(chunk_id),
        })

    # 放在循环外，等所有结果都添加完再一起返回。
    return results
def main():
    """初始化BM25索引，持续接收用户问题，执行混合检索并展示融合结果。"""
    text_mode = "title_body"
    sections= load_sections()
    chunks = build_chunks(sections,max_chars=200,strategy="normal")
    bm25=build_bm25_index(chunks,text_mode)
    while True:
        question=input("问题").strip()
        if not question:
            continue
        elif question=="/exit":
            return
        results = hybrid_search(question,chunks,bm25, candidate_k=5, top_k=3, rrf_k=60,text_mode=text_mode)
        # 检查检索是否执行失败
        if results is None:
            print("混合检索失败")
            continue

        # 检查是否有检索结果
        if not results:
            print("没有找到相关文本块")
            continue

        # 遍历并打印融合后的检索结果
        for index, item in enumerate(results, start=1):
            print(f"\n第 {index} 名")
            print(f"文本块ID：{item['id']}")
            print(f"来源文件：{item['metadata']['source']}")
            print(f"PDF页码：{item['metadata']['page']}")
            print(f"所属章节：{item['metadata']['section']}")
            print(f"向量检索排名：{item['vector_rank']}")
            print(f"BM25检索排名：{item['bm25_rank']}")
            print(f"RRF融合得分：{item['rrf_score']:.6f}")
            print(f"正文：\n{item['content']}")
            print("-" * 60)

if __name__ == "__main__":
        main()