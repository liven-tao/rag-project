"""向量库：用 Milvus-Lite 本地文件存向量，负责建表、写入、检索、删除。"""
import os

from langchain_openai import OpenAIEmbeddings
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient

from app.config import cfg

EMBEDDING_DIM = 1536  # 向量维度，和 embedding 模型对应（text-embedding-ada-002 是 1536）

# 上传的原始文件和 Milvus 数据文件都放在项目目录下
os.makedirs("data", exist_ok=True)
os.makedirs(os.path.dirname(cfg.milvus_db_path) or ".", exist_ok=True)

# 向量化模型（把文本变成向量）
embeddings = OpenAIEmbeddings(
    model=cfg.embedding_model,
    api_key=cfg.llm_api_key,
    base_url=cfg.llm_base_url,
    request_timeout=120,
)

# Milvus-Lite 客户端：uri 指向本地文件，不用单独部署 Milvus 服务
mc = MilvusClient(uri=cfg.milvus_db_path)


def ensure_collection():
    """确保集合存在（不存在才创建）。出错只打印警告，不让服务启动失败。"""
    try:
        if mc.has_collection(cfg.collection_name):
            print(f"[OK] 集合 '{cfg.collection_name}' 已存在，直接复用")
            mc.load_collection(collection_name=cfg.collection_name)
            return

        schema = CollectionSchema(
            fields=[
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
            ],
            auto_id=True,
        )
        mc.create_collection(collection_name=cfg.collection_name, schema=schema)

        # 建索引：FLAT 适合小数据集，COSINE 是余弦相似度
        index_params = mc.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type="FLAT", metric_type="COSINE")
        mc.create_index(collection_name=cfg.collection_name, index_params=index_params)
        # 集合要加载到内存才能搜索
        mc.load_collection(collection_name=cfg.collection_name)
        print(f"[OK] Milvus 集合 '{cfg.collection_name}' 创建并加载成功")
    except Exception as e:
        print(f"[WARN] Milvus 初始化跳过（不影响服务启动）: {e}")


def add_chunks(chunks: list[str], source_name: str) -> int:
    """把文本块向量化后写入向量库，返回写入的块数。

    写入前先删掉同名文件的旧向量，避免同一个文件重复入库。
    """
    # 先加载集合，再删除该文件名旧向量
    mc.load_collection(collection_name=cfg.collection_name)
    mc.delete(collection_name=cfg.collection_name, filter=f'source == "{source_name}"')

    if not chunks:
        return 0

    vectors = embeddings.embed_documents(chunks)  # 批量向量化
    data = [
        {"embedding": vec, "content": chunk, "source": source_name}
        for vec, chunk in zip(vectors, chunks)
    ]
    mc.insert(collection_name=cfg.collection_name, data=data)
    return len(chunks)


def search_chunks(question: str) -> list[dict]:
    """检索和问题最相关的 top_k 段，返回 [{"content":..., "source":...}]。"""
    try:
        # Milvus-Lite 每次操作后可能释放集合，搜索前确保已加载
        mc.load_collection(collection_name=cfg.collection_name)
        query_vec = embeddings.embed_query(question)
        results = mc.search(
            collection_name=cfg.collection_name,
            data=[query_vec],
            anns_field="embedding",
            limit=cfg.top_k,
            output_fields=["content", "source"],
        )
        # results[0] 是第一个 query 的匹配列表
        return [
            {"content": hit["entity"]["content"], "source": hit["entity"]["source"]}
            for hit in results[0]
        ]
    except Exception:
        return []


def delete_by_source(source_name: str):
    """按文件名删除该文件的所有向量。"""
    mc.load_collection(collection_name=cfg.collection_name)
    mc.delete(collection_name=cfg.collection_name, filter=f'source == "{source_name}"')


def drop_all():
    """清空整个知识库（删集合再重建一个空集合）。"""
    if mc.has_collection(cfg.collection_name):
        mc.drop_collection(collection_name=cfg.collection_name)
    ensure_collection()
