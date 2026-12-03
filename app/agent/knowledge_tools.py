"""知识库检索工具：把 RAG 的向量检索包装成 Agent 可调用的工具。

合并后的架构里，RAG 不再是独立的一条链路，而是 Agent 的一种能力：
用户问文档内容时，Supervisor 把任务交给「知识库专家」，
专家调用本工具去 Milvus 里检索，再把检索到的资料组织成回答。
"""

from __future__ import annotations

from typing import Annotated

from langchain.tools import ToolException, tool
from pydantic import Field

MAX_CHARS_PER_CHUNK = 800  # 单段最多回灌这么多字，避免把上下文撑爆


@tool
def search_knowledge_base(
    query: Annotated[str, Field(description="要检索的问题或关键词，尽量具体，例如'模型的接口地址怎么配置'")],
) -> str:
    """在用户上传的文档知识库中检索相关段落。回答文档内容、资料、上传文件相关的问题前必须先调用它。"""
    # 延迟导入：只有真正检索时才加载向量库和 embedding 客户端（测试环境不需要）
    from app.rag.store import search_chunks

    chunks = search_chunks(query)
    if not chunks:
        raise ToolException("知识库没有检索到相关内容（可能还没上传文档，或问题与文档无关）")

    parts = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(f"[片段{index}] 来源：{chunk['source']}\n{chunk['content'][:MAX_CHARS_PER_CHUNK]}")
    return "\n\n".join(parts)
