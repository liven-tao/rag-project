"""
RAG 智能问答系统 — 后端主程序
启动: uvicorn app.main:app --reload --port 8000
接口文档: http://localhost:8000/docs
"""
import os
import glob
import pymysql

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient, FieldSchema, DataType, CollectionSchema
from langchain_core.prompts import ChatPromptTemplate


# ==================== 一、配置（从 .env 读取）====================
class Settings(BaseSettings):
    llm_api_key: str = "sk-xxx"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-3.5-turbo"
    embedding_model: str = "text-embedding-ada-002"
    milvus_db_path: str = "./milvus_data/milvus.db"
    collection_name: str = "rag_knowledge_base"
    chunk_size: int = 200
    chunk_overlap: int = 30
    top_k: int = 3
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "123456"
    mysql_db: str = "rag_chat"

    model_config = {"env_file": ".env"}


cfg = Settings()


# ==================== 二、请求参数校验 ====================
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问")


# ==================== 三、初始化全局对象 ====================
os.makedirs("data", exist_ok=True)
os.makedirs(os.path.dirname(cfg.milvus_db_path) or ".", exist_ok=True)

embeddings = OpenAIEmbeddings(
    model=cfg.embedding_model, api_key=cfg.llm_api_key, base_url=cfg.llm_base_url,
    request_timeout=120,
)
llm = ChatOpenAI(
    model=cfg.llm_model, api_key=cfg.llm_api_key, base_url=cfg.llm_base_url,
    temperature=0.3, streaming=True, request_timeout=120,
)

# 用 pymilvus 原生 API 操作 Milvus-Lite
mc = MilvusClient(uri=cfg.milvus_db_path)

EMBEDDING_DIM = 1536

MAX_HISTORY = 50  # 只保留最近 50 条对话记录


def _ensure_collection():
    """确保集合存在（不存在才创建），异常时打印错误但不崩溃，让服务能启动"""
    try:
        if mc.has_collection(cfg.collection_name):
            print(f"[OK] 集合 '{cfg.collection_name}' 已存在，直接复用")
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

        # 建索引（用 prepare_index_params 方式，避免直接导入 IndexParams 的版本兼容问题）
        index_params = mc.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="FLAT",      # 适合小数据集的精确检索
            metric_type="COSINE",   # 余弦相似度
        )
        mc.create_index(
            collection_name=cfg.collection_name,
            index_params=index_params,
        )
        # 加载集合到内存，才能搜索
        mc.load_collection(collection_name=cfg.collection_name)
        print(f"[OK] Milvus 集合 '{cfg.collection_name}' 创建并加载成功")
    except Exception as e:
        print(f"[WARN] Milvus 初始化跳过（不影响服务启动）: {e}")


_ensure_collection()


# ==================== 四、对话记忆（MySQL）====================
def _get_mysql():
    """获取 MySQL 连接，每次操作新建，用完即关"""
    return pymysql.connect(
        host=cfg.mysql_host,
        port=cfg.mysql_port,
        user=cfg.mysql_user,
        password=cfg.mysql_password,
        database=cfg.mysql_db,
        charset="utf8mb4",
        autocommit=True,
    )


def _init_mysql():
    """建库 + 建表，服务启动时自动执行"""
    try:
        # 先连 MySQL 不指定库，创建数据库
        conn = pymysql.connect(
            host=cfg.mysql_host, port=cfg.mysql_port,
            user=cfg.mysql_user, password=cfg.mysql_password,
            charset="utf8mb4",
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{cfg.mysql_db}` CHARACTER SET utf8mb4")
        conn.commit()
        cursor.close()
        conn.close()

        # 再连到目标库，建表
        conn = _get_mysql()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                role VARCHAR(10) NOT NULL COMMENT 'user 或 assistant',
                content TEXT NOT NULL COMMENT '消息内容',
                source VARCHAR(256) DEFAULT '' COMMENT '来源文件名',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        # 如果旧表没有 source 列，补上（已有则跳过）
        try:
            cursor.execute("ALTER TABLE chat_history ADD COLUMN source VARCHAR(256) DEFAULT '' COMMENT '来源文件名'")
        except Exception:
            pass  # 列已存在，跳过
        conn.commit()
        cursor.close()
        conn.close()
        print(f"[OK] MySQL 对话记忆表初始化成功（数据库: {cfg.mysql_db}）")
    except Exception as e:
        print(f"[WARN] MySQL 初始化跳过（不影响服务启动）: {e}")


_init_mysql()


def save_message(role: str, content: str, source: str = ""):
    """保存一条对话记录，并清理超过 MAX_HISTORY 条的旧记录"""
    conn = _get_mysql()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (role, content, source) VALUES (%s, %s, %s)",
        (role, content, source),
    )
    # 只保留最近 MAX_HISTORY 条，删掉更早的
    cursor.execute(
        "DELETE FROM chat_history WHERE id NOT IN ("
        "SELECT id FROM (SELECT id FROM chat_history ORDER BY id DESC LIMIT %s) AS t)",
        (MAX_HISTORY,),
    )
    cursor.close()
    conn.close()


def get_history(limit: int = MAX_HISTORY) -> list[dict]:
    """取最近 limit 条对话记录，按时间正序返回（旧的在前）"""
    conn = _get_mysql()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute(
        "SELECT role, content, source FROM chat_history ORDER BY id DESC LIMIT %s",
        (limit,),
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    # 查出来是倒序（最新在前），反过来变成正序（旧的在前）
    return list(reversed(rows))


def clear_history():
    """清空所有对话记录"""
    conn = _get_mysql()
    cursor = conn.cursor()
    cursor.execute("TRUNCATE TABLE chat_history")
    cursor.close()
    conn.close()


def _format_history() -> str:
    """把对话历史格式化成文本，拼进 prompt"""
    history = get_history()
    if not history:
        return "无"
    lines = []
    for msg in history:
        role = "用户" if msg["role"] == "user" else "助手"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


# ==================== 五、RAG 核心逻辑 ====================
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是知识库问答助手。根据以下参考资料回答问题，没有相关内容就说不知道。用中文回答。\n\n"
     "参考资料：\n{context}\n\n"
     "对话历史：\n{history}"),
    ("human", "{question}"),
])


def _read_file(file_path: str) -> str:
    """根据扩展名读取文件内容，返回纯文本"""
    ext = os.path.splitext(file_path)[1].lower()

    # PDF：逐页提取文本
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    # DOCX：逐段落提取文本
    if ext == ".docx":
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # 其他：直接按 UTF-8 读取
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def upload_and_index(file_path: str) -> int:
    """读取文件 → 切分 → 向量化 → 写入 Milvus-Lite，返回段数"""
    text = _read_file(file_path)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap,
    ).split_text(text)

    # 批量生成向量
    vectors = embeddings.embed_documents(chunks)
    source_name = os.path.basename(file_path)

    # 组装数据并写入
    data = [
        {
            "embedding": vec,
            "content": chunk,
            "source": source_name,
        }
        for vec, chunk in zip(vectors, chunks)
    ]
    mc.insert(collection_name=cfg.collection_name, data=data)
    return len(chunks)


def search_chunks(question: str) -> list[dict]:
    """向量检索，返回最相关的 top_k 段（带来源文件名）"""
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


async def rag_stream(question: str):
    """检索相关知识 → 拼接历史对话 → 交给大模型流式生成"""
    chunks = search_chunks(question)
    context = "\n\n".join(c["content"] for c in chunks)
    # 提取本次回答基于哪些文件
    sources = list(set(c["source"] for c in chunks if c.get("source")))
    source_str = ", ".join(sources) if sources else ""
    history = _format_history()
    messages = PROMPT.format_messages(context=context, history=history, question=question)
    # 先存用户问题（标注来源文件）
    save_message("user", question, source_str)
    full_answer = ""
    async for chunk in llm.astream(messages):
        if chunk.content:
            full_answer += chunk.content
            yield chunk.content
    # 流式结束后存完整回答（标注来源文件）
    save_message("assistant", full_answer, source_str)


# ==================== 六、FastAPI 接口 ====================
app = FastAPI(title="RAG 智能问答系统", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


@app.post("/upload", tags=["文档"])
async def upload(file: UploadFile = File(...)):
    """上传文档 → 切分 → 写入向量库，支持所有文本格式"""
    # 允许的文本扩展名（纯文本，用 open() 直接能读的）
    allowed = {".txt", ".md", ".pdf", ".docx", ".py", ".json", ".csv",
               ".html", ".xml", ".yaml", ".yml", ".js", ".java", ".c", ".go", ".log"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"暂不支持 {ext}，支持的格式：txt/md/py/json/csv/html 等文本文件")

    path = os.path.join("data", file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())

    count = upload_and_index(path)
    return {"filename": file.filename, "chunks": count, "message": "上传成功"}


@app.get("/documents", tags=["文档"])
async def list_documents():
    """列出 data/ 文件夹里所有已上传的文件"""
    files = []
    for f in glob.glob(os.path.join("data", "*")):
        if os.path.isfile(f):
            files.append({
                "filename": os.path.basename(f),
                "size": os.path.getsize(f),
            })
    return {"files": files}


@app.post("/chat", tags=["问答"])
async def chat(req: QuestionRequest):
    """SSE 流式问答"""
    async def generate():
        try:
            async for token in rag_stream(req.question):
                yield {"data": token}
            yield {"data": "[DONE]"}
        except Exception as e:
            yield {"data": f"[ERROR] {e}"}

    return EventSourceResponse(generate())


@app.delete("/knowledge", tags=["文档"])
async def clear_knowledge():
    """清空向量知识库 + 删除 data/ 下的原始文件"""
    try:
        if mc.has_collection(cfg.collection_name):
            mc.drop_collection(collection_name=cfg.collection_name)
        _ensure_collection()
        # 删除 data/ 文件夹里的所有原始文件
        for f in glob.glob(os.path.join("data", "*")):
            os.remove(f)
        return {"message": "知识库和原始文件已清空"}
    except Exception as e:
        raise HTTPException(500, f"清空失败: {e}")


@app.delete("/documents/{filename}", tags=["文档"])
async def delete_document(filename: str):
    """删除单个文档：删 data/ 里的文件 + 删 Milvus 里该文件的所有向量"""
    try:
        path = os.path.join("data", filename)
        if not os.path.isfile(path):
            raise HTTPException(404, f"文件不存在: {filename}")
        # 删除原始文件
        os.remove(path)
        # 删除 Milvus 里该文件的所有向量（按 source 字段过滤删除）
        mc.load_collection(collection_name=cfg.collection_name)
        mc.delete(
            collection_name=cfg.collection_name,
            filter=f'source == "{filename}"',
        )
        return {"message": f"已删除 {filename}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"删除失败: {e}")


@app.get("/history", tags=["记忆"])
async def history():
    """获取最近 50 条对话记录"""
    return {"messages": get_history()}


@app.delete("/history", tags=["记忆"])
async def reset_history():
    """清空所有对话记录"""
    clear_history()
    return {"message": "对话记忆已清空"}
