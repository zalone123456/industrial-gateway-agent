"""调用硅基流动生成文本向量。直接运行可比较第 8 页三个章节的余弦相似度。"""

import sys
from pathlib import Path

# 从 PyCharm 直接运行此文件时，把项目根目录加入模块搜索路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
import math
from config import EMBEDDING_MODEL, SILICONFLOW_API_KEY, SILICONFLOW_EMBEDDINGS_URL
from knowledge.chunking import split_by_section

def embed(text):
    if not SILICONFLOW_API_KEY:
        print("请设置环境变量 SILICONFLOW_API_KEY")
        return None,None
    try:
        response = requests.post(
            SILICONFLOW_EMBEDDINGS_URL,
            headers={
                "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "input":text,
                "model": EMBEDDING_MODEL
            },
            timeout=30
        )
        response.raise_for_status()
        data=response.json().get("data")
        if not data:
            return None,None
        if isinstance(data[0],dict):
            embedding= data[0].get("embedding")
            #print(embedding)
            if embedding:
                return embedding,len(embedding)
        return None,None
    except requests.RequestException as exc:
        # 异常原文可能包含请求头，只输出状态码或异常类型。
        reason = f"HTTP {exc.response.status_code}" if exc.response is not None else type(exc).__name__
        print(f"向量化请求失败：{reason}")
        return None, None
#######################################################################################
def cosine_similarity(a, b):
    """计算两个向量的余弦相似度，无法计算时返回 None。"""
    if len(a) != len(b):
        print("两个向量的维度不同，无法计算相似度")
        return None
    # 对应位置相乘后求和
    dot_product = sum(x * y for x, y in zip(a, b))

    # 分别计算两个向量的长度
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))

    if length_a == 0 or length_b == 0:
        print("存在零向量，无法计算相似度")
        return None

    return dot_product / (length_a * length_b)
##############################################################################
def main():
    path=Path(__file__).resolve().parents[1] / "docs" / "工业网关通用技术要求_PDF第8页_整理.md"
    texts=path.read_text(encoding="utf-8")
    # 按章节分块
    sections = split_by_section(texts)
    topics={
        "## 7.2":None,
        "## 7.3":None,
        "## 7.4":None,
    }
    for section in sections:
        for topic in topics:
            if section.startswith(topic):
                topics[topic]=section
    # 检查三个章节是否都找到
    missing = [number for number, section in topics.items() if section is None]

    if missing:
        print(f"没有找到这些章节：{', '.join(missing)}")
        return

    documents_vectors=[]

    for key,value in topics.items():
        embedding,size=embed(value)
        if embedding and size :
            documents_vectors.append({key:embedding})
            print(f"章节：{key}，向量长度：{size}")
        else:
            print(f"{key}读取失败")
            return

    # 把用户问题转成向量
    question = "这台网关的保修期是多久？"
    question_vector, question_length = embed(question)
    if question_length and question_vector:
        print(f"问题：{question}")
        print(f"问题向量长度：{question_length}")
    else:
        print("问题向量化失败")
        return

    results=[]
    for document in documents_vectors:
        for key,value in document.items():
            result=cosine_similarity(question_vector,value)
            if  result is None:
                return
            else:
                results.append((key, result))
    results.sort(key=lambda item: item[1], reverse=True)
    for result in results:
        print(result)

#######################################################################################
if __name__ == "__main__":
 main()