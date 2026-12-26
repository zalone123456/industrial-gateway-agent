"""用 jieba 分词，再按 BM25 关键词得分检索文本块。"""

import sys
from pathlib import Path

# 从 PyCharm 直接运行此文件时，把项目根目录加入模块搜索路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jieba
from rank_bm25 import BM25Okapi
from knowledge.chroma_store import load_sections, build_chunks
#########################################################################
def tokenize(text):
    """对文本进行中文分词，统一英文大小写，过滤空白和标点符号，返回词语列表。"""
    text = text.lower()
    content=[]
    for word in jieba.lcut(text):
        if word.isalnum():
            content.append(word)
    return content
#########################################################################
def build_bm25_index(chunks, text_mode="body"):
    """对所有文本块进行分词，构建并返回BM25索引对象。"""
    tokenized_corpus=[]
    if not chunks :
        raise ValueError("参数类型错误")
    for chunk in chunks:
        if text_mode == "body":
            content=chunk["content"]
        elif text_mode == "title_body":
            content=chunk["search_text"]
        else:
            raise ValueError(f"不支持的文本模式：{text_mode}")
        tokenized_corpus.append(tokenize(content))
    bm25=BM25Okapi(tokenized_corpus)
    return bm25
#########################################################################
def search_bm25(question, chunks, bm25, top_k=3):
    """计算用户问题与各文本块的BM25相关性得分，按降序返回前K个结果。"""
    tokenized_question=tokenize(question)
    scores=bm25.get_scores(tokenized_question)
    result=[]
    for chunk,score in zip(chunks,scores):
        result.append({
            "id":chunk["id"],
            "content":chunk["content"],
            "metadata":chunk["metadata"],
            "score":score
        })
    result.sort(key=lambda x:x["score"], reverse=True)
    return result[:top_k]
#########################################################################
def main():
    texts=load_sections()
    chunks=build_chunks(texts)
    bm25=build_bm25_index(chunks)
    while True:
        question=input("问题").strip()
        if not question:
            continue
        if question=="/exit":
            return
        result=search_bm25(question, chunks, bm25,top_k=3)
        for index, item in enumerate(result, start=1):
            print(f"\n第 {index} 名")
            print(f"文本块ID：{item['id']}")
            print(f"所属章节：{item['metadata']['section']}")
            print(f"BM25得分：{item['score']:.4f}")
            print(f"正文：\n{item['content']}")
            print("-" * 50)
##########################################################################
if __name__ == "__main__":
    main()