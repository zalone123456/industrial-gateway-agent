"""用重排序模型给候选文本块打分。直接运行可对比两种召回方式。"""

import sys
from pathlib import Path

# 从 PyCharm 直接运行此文件时，把项目根目录加入模块搜索路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from config import RERANK_MODEL, SILICONFLOW_API_KEY, SILICONFLOW_RERANK_URL
from knowledge.bm25 import build_bm25_index
from knowledge.chroma_store import build_chunks, load_sections, search_documents
from knowledge.hybrid import hybrid_search


def rerank_model(question,documents,top_n=3):
    if not SILICONFLOW_API_KEY:
        print("请设置环境变量 SILICONFLOW_API_KEY")
        return
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": RERANK_MODEL,
        "query": question,
        "documents": documents,
        "top_n":top_n,
        "return_documents":False,

    }

    response = requests.post(SILICONFLOW_RERANK_URL, json=payload, headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()
########################################################################################################
def rerank(question, candidates, top_n=3):
    """对候选文本块进行重排序，保留原始文本块信息，并添加重排序得分。"""
    if not candidates:
        return []
    documents = []
    for candidate in candidates:
        metadata=candidate["metadata"]
        content=candidate["content"]
        section=metadata["section"]
        documents.append(section+"\n\n"+content)
    results=rerank_model(question, documents,top_n)
    if not results or "results" not in results:
        print("重排序接口调用失败")
        return None
    results=results["results"]
    reranked_results = []
    for result in results:
        index=result["index"]
        text=candidates[index].copy()
        text["rerank_score"] = result["relevance_score"]
        reranked_results.append(text)
    return reranked_results
########################################################################################################
def vector_rerank_search(question, top_k=3):
    """使用标题增强向量检索召回10个候选文本块，再通过重排序模型返回最相关的前K个结果。"""
    result=search_documents(question, top_k=10,strategy="normal",text_mode="title_body")
    if  result is None:
        return None
    if not result["ids"][0]:
        print("没有候选文本块")
        return []
    ids=result["ids"][0]
    documents=result["documents"][0]
    metadatas=result["metadatas"][0]
    candidates=[]
    for chunk_id, document, metadata in zip(ids, documents, metadatas):
        candidates.append({
            "id":chunk_id,
            "content":document,
            "metadata":metadata,
        })
    reranked_results=rerank(question, candidates, top_k)
    return reranked_results
########################################################################################################
def hybrid_rerank_search(question, chunks, bm25, top_k=3,):
    """使用混合检索获取候选文本块，再通过重排序模型返回最相关的前K个结果。"""
    hybrid_results = hybrid_search(question, chunks, bm25, top_k=10,rrf_k=60,text_mode="title_body")
    if hybrid_results is None:
        return None
    if hybrid_results==[]:
        return []
    result=rerank(question, hybrid_results, top_k)
    return result
########################################################################################################
def print_results(results, title):
    """打印重排序后的排名、文本块ID、所属章节、得分和正文。"""
    print(f"\n{'=' * 15} {title} {'=' * 15}")

    if results is None:
        print("检索或重排序失败")
        return

    if not results:
        print("没有找到相关文本块")
        return

    for rank, item in enumerate(results, start=1):
        print(f"\n第{rank}名")
        print(f"文本块ID：{item['id']}")
        print(f"所属章节：{item['metadata']['section']}")
        print(f"Rerank得分：{item['rerank_score']:.4f}")
        print(f"正文：\n{item['content']}")
        print("-" * 50)
########################################################################################################
def main():
    #读取文档。
    texts=load_sections()
    #分块
    chunks=build_chunks(texts,max_chars=200,strategy="normal")
    #
    bm25=build_bm25_index(chunks,text_mode="title_body")
    while True:
        question=input("问题").strip()
        if question=="":
            continue
        elif question=="/exit":
            return
        vector_results = vector_rerank_search(question, top_k=3)

        hybrid_results = hybrid_rerank_search(
            question, chunks, bm25, top_k=3
        )

        print_results(vector_results, "向量检索 + Rerank")
        print_results(hybrid_results, "混合检索 + Rerank")
if __name__ == "__main__":
    main()