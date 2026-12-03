"""全局配置：从 .env 读取，RAG 问答和 Agent 助手共用同一套大模型配置。"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """所有配置项集中在这里，改配置只改 .env，不动代码。"""

    # ---- 大模型（OpenAI 兼容接口）----
    llm_api_key: str = "sk-xxx"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-3.5-turbo"
    embedding_model: str = "text-embedding-ada-002"

    # ---- 文档切分 ----
    chunk_size: int = 200
    chunk_overlap: int = 30

    # ---- Milvus-Lite 向量库 ----
    milvus_db_path: str = "./milvus_data/milvus.db"
    collection_name: str = "rag_knowledge_base"
    top_k: int = 3

    # ---- MySQL 对话记忆 ----
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "123456"
    mysql_db: str = "rag_chat"

    model_config = {"env_file": ".env", "extra": "ignore"}


# 全局配置对象，其他模块直接 from app.config import cfg
cfg = Settings()
