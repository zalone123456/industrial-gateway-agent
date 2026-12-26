import requests

import config
from knowledge.chroma_store import search_documents
from knowledge.rerank import rerank


def normalize_chroma_result(result):
    """将 Chroma 原始查询结果转换为统一的文本块字典列表。"""
    if result is None:
        return None
    if result["ids"][0]==[]:
        return []
    candidates=[]
    for chunk_id,document,metadata in zip(result["ids"][0],result["documents"][0],result["metadatas"][0]):
        candidates.append({
            "id":chunk_id,
            "content":document,
            "metadata":metadata,
        })
    return candidates
##################################################################################################################
def retrieve_with_info(question, mode="vector"):
    """根据指定策略执行检索，返回候选资料、最终资料、
    实际检索策略及降级信息。"""

    # 1. 初始化检索结果
    result = {
        "requested_mode": mode,    # 请求的检索策略
        "actual_mode": "",         # 实际使用的检索策略
        "fallback_used": False,    # 是否发生降级
        "fallback_reason": "",     # 降级原因
        "candidates": [],          # 原始候选资料
        "documents": [],           # 最终用于回答的资料
        "error": ""                # 无法恢复的错误信息
    }
    if mode == "vector":
        raw_result = search_documents(
            question, top_k=config.VECTOR_TOP_K, strategy="normal", text_mode="title_body"
        )
        candidates = normalize_chroma_result(raw_result)
        if candidates is None:
            result["error"] = "向量检索失败"
            return result
        else:
            result["actual_mode"]="vector"
            result["candidates"]=candidates
            result["documents"] = candidates
            return result
    elif mode == "rerank":
        raw_result = search_documents(
            question, top_k=config.RERANK_CANDIDATE_K, strategy="normal", text_mode="title_body"
        )
        candidates = normalize_chroma_result(raw_result)
        if candidates is None:
            result["error"] = "向量检索失败"
            return result
        elif candidates==[]:
            print("候选资料为空")
            return result
        else:
            result["candidates"]=candidates
            try:
                reranked_results = rerank(question, candidates, top_n=config.RERANK_TOP_N)
                if reranked_results:
                    result["actual_mode"] = "rerank"
                    result["documents"] = reranked_results
                    return result
                else:
                    result["fallback_reason"] = "重排序未返回有效结果"
            except requests.RequestException as e:
                result["fallback_reason"] = f"重排序请求异常：{type(e).__name__}"
            result["actual_mode"] = "vector"
            result["fallback_used"] = True
            # 降级时沿用向量召回的顺序，返回数量上限与重排序成功时一致。
            result["documents"] = candidates[:config.RERANK_TOP_N]
            return result
    else:
        raise ValueError("不支持该检索模式")


##################################################################################################################
def retrieve(question, mode="vector"):
    """根据指定模式执行检索，统一返回包含ID、正文和元数据的文本块列表。"""
    result =retrieve_with_info(question, mode)
    if result["error"]:
        return
    else:
        return result["documents"]

####################################################################################
if __name__=="__main__":
    candidates=retrieve("C3级工业网关的点容量NC范围是多少？")
    for candidate in candidates:
        print(candidate)