"""读取整理稿，构建和查询 Chroma 索引。直接运行会更新标题增强集合。"""

import sys
from pathlib import Path

# 从 PyCharm 直接运行此文件时，把项目根目录加入模块搜索路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb
from knowledge.chunking import split_by_section, split_section_by_paragraph, split_paragraph_with_overlap
from knowledge.embeddings import embed


def get_collection(strategy="normal", text_mode="body"):
    #strategy	控制如何分块 text_mode	控制使用什么文本进行检索
    """创建 Chroma 持久化客户端，获取或创建使用余弦距离的向量集合，并返回集合对象。"""
    path = Path(__file__).resolve().parents[1] / "chroma_db"
    client=chromadb.PersistentClient(path=str(path))
    if strategy == "normal" and text_mode == "body":
        collection_name = "gateway_docs_v2"
    elif strategy == "paragraph_overlap"and text_mode == "body":
        collection_name = "gateway_docs_overlap"
    elif strategy == "normal"and text_mode == "title_body":
        collection_name = "gateway_docs_title_v1"
    else:
        raise ValueError(f"不支持的参数组合：strategy={strategy}, text_mode={text_mode}")
    collection=client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={"hnsw":{"space":"cosine"}}
    )
    return collection
##################################################################################################
def load_sections():
    """读取整理后的 Markdown 文件，自动提取各章节的标题、页码、章节标识和正文。"""
    path = Path(__file__).resolve().parents[1] / "docs" / "industrial_gateway_clean.md"
    text=path.read_text(encoding="utf-8")
    sections=split_by_section(text)
    texts=[]
    for section in sections:
        if not section.startswith("## "):
            continue
        title, metadata, content = section.strip().split("\n\n",2)
        title=title.removeprefix("## ")
        lines = metadata.splitlines()
        page=lines[0].removeprefix("PDF 页码：")
        page=int(page)
        section_id=lines[1].removeprefix("章节标识：").strip()
        texts.append({"title":title,"page":page,"section_id":section_id,"content":content})
    return texts
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
def build_chunks(sections, max_chars=200,strategy="normal"):
    """将章节按段落进行二次分块，为每个文本块生成唯一ID，并保留来源、页码和章节信息。"""
    chunks=[]
    for section in sections:
        title = section["title"]
        page = section["page"]
        section_id = section["section_id"]
        content = section["content"]
        if strategy == "normal":
            paragraphs=split_section_by_paragraph(content, max_chars)
        elif strategy == "paragraph_overlap":
            paragraphs=split_paragraph_with_overlap(content, max_chars)
        else:
            raise ValueError(f"不支持的分块策略：{strategy}")
        for index,paragraph in enumerate(paragraphs,start=1):
            paragraph_id=f"gateway_p{page}_s{section_id}_c{index:02d}"
            search_text=title+"\n\n"+paragraph
            chunks.append({"id":paragraph_id,"content":paragraph,"search_text":search_text,
            "metadata":{"source":"工业网关通用技术要求.pdf","page":page, "section":title,"section_id":section_id}})
    return chunks

##################################################################################################
def build_index(strategy="normal", text_mode="body"):
    """自动加载文档并分块，生成文本向量，通过 upsert 将文本块及元数据批量写入 Chroma。"""
    collection=get_collection(strategy,text_mode)
    texts=load_sections()
    chunks=build_chunks(texts,max_chars=200,strategy=strategy)
    if not chunks :
        return
    ids = []
    documents = []
    embeddings = []
    metadatas = []
    for chunk in chunks:
        if text_mode == "body":
            embedding,length_embedding = embed(chunk["content"])
        elif text_mode == "title_body":
            embedding,length_embedding = embed(chunk["search_text"])
        else:
            raise ValueError(f"不支持的参数组合： text_mode={text_mode}")
        if  not embedding:
            print("向量化失败")
            return
        ids.append(chunk["id"])
        documents.append(chunk["content"])
        embeddings.append(embedding)
        metadatas.append(chunk["metadata"])
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,

    )
    print(collection.count())
#####################################################################################################
def search_documents(question, top_k=2, strategy="normal", text_mode="body"):
    collection=get_collection(strategy,text_mode)
    if  collection.count() == 0:
        print("检查集合是否为空")
        return
    embed_question,length_question=embed(question)
    if embed_question is None:
        print("向量化失败")
        return
    result=collection.query(
        query_embeddings=[embed_question],
        n_results=top_k,
    )
    return result

#######################################################################################################
def main():
    """在正文集合上试查一次，打印最相关的三条记录及其来源。"""
    collection=get_collection()
    if collection.count() == 0:
        build_index()
    question = input("请输入问题：").strip()
    if not question:
        print("问题不能为空")
        return
    result=search_documents(question, top_k=3)
    if not result:
        return
    for index, (section_id, document, distance,metadata) in enumerate(
            zip(
                result["ids"][0],
                result["documents"][0],
                result["distances"][0],
                result["metadatas"][0],
            ),
            start=1,
    ):
        print(f"\n第 {index} 条")
        print(f"章节ID：{section_id}")
        print(f"来源文件：{metadata['source']}")
        print(f"PDF页码：{metadata['page']}")
        print(f"所属章节：{metadata['section']}")
        print(f"距离：{distance:.4f}")
        print(f"正文：\n{document}")

if __name__ == "__main__":
    build_index(strategy="normal", text_mode="title_body")