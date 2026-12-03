"""RAG 核心链路：读取文件 -> 切分 -> 入库；提问 -> 检索 -> 交给大模型流式生成。"""
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import cfg
from app.rag import memory, store

# 对话模型：streaming=True 才能逐字输出
llm = ChatOpenAI(
    model=cfg.llm_model,
    api_key=cfg.llm_api_key,
    base_url=cfg.llm_base_url,
    temperature=0.3,
    streaming=True,
    request_timeout=120,
)

# 提示词：把检索到的资料和对话历史一起交给模型
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是知识库问答助手。根据以下参考资料回答问题，没有相关内容就说不知道。用中文回答。\n\n"
     "参考资料：\n{context}\n\n"
     "对话历史：\n{history}"),
    ("human", "{question}"),
])


def read_file(file_path: str) -> str:
    """根据扩展名读取文件内容，返回纯文本。"""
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


def split_text(text: str) -> list[str]:
    """把长文本切成一段一段，段与段之间留一点重叠，避免语义被切断。"""
    return RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    ).split_text(text)


def upload_and_index(file_path: str) -> int:
    """读取文件 -> 切分 -> 向量化 -> 写入向量库，返回切出的段数。"""
    text = read_file(file_path)
    chunks = split_text(text)
    print(f"[OK] 文本切分完成，总片段数量：{len(chunks)}")
    return store.add_chunks(chunks, os.path.basename(file_path))


async def rag_stream(question: str):
    """检索知识 -> 拼接历史 -> 交给大模型流式生成，逐字 yield 文本。"""
    chunks = store.search_chunks(question)
    context = "\n\n".join(c["content"] for c in chunks)
    # 本次回答基于哪些文件
    sources = list({c["source"] for c in chunks if c.get("source")})
    source_str = ", ".join(sources) if sources else ""

    messages = PROMPT.format_messages(
        context=context,
        history=memory.format_history(),
        question=question,
    )

    memory.save_message("user", question, source_str)
    full_answer = ""
    async for chunk in llm.astream(messages):
        if chunk.content:
            full_answer += chunk.content
            yield chunk.content
    memory.save_message("assistant", full_answer, source_str)
