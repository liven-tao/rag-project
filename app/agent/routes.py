"""Agent 接口：把 Supervisor 多 Agent 系统暴露成 SSE 流式接口。

接口说明：

- ``POST /agent/chat``   请求体 ``{"message": "...", "thread_id": "..."}``，
  返回 SSE 流，每条事件的 data 是一个 JSON：
  ``route``（路由到哪个专家）、``tool_result``（专家返回）、
  ``token``（最终回复的增量文本）、``done``、``error``。
- ``GET  /agent/sessions`` 会话列表（内存态，重启即清空）。
- ``GET  /agent/health``   健康检查。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.rag import memory

from .agents import EXPERT_TITLES
from .supervisor import build_supervisor

router = APIRouter(prefix="/agent", tags=["Agent"])


class AgentChatRequest(BaseModel):
    """Agent 问答请求体。"""
    message: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    thread_id: str = Field(default="default", description="会话ID，同一个ID共享多轮记忆")


# ---------------------------------------------------------------------------
# 惰性单例：第一个请求到来时才建 agent（建一次要几秒，别在 import 时做）
# ---------------------------------------------------------------------------

_supervisor: Any | None = None
_lock = asyncio.Lock()
_sessions: dict[str, dict[str, Any]] = {}


async def _get_supervisor() -> Any:
    global _supervisor
    if _supervisor is None:
        async with _lock:
            if _supervisor is None:  # 双重检查，并发首请求只建一次
                _supervisor = build_supervisor(checkpointer=InMemorySaver())
    return _supervisor


def _sse(event: dict[str, Any]) -> dict[str, str]:
    """包装成 SSE 事件：data 里放 JSON 字符串。"""
    return {"data": json.dumps(event, ensure_ascii=False)}


@router.get("/health")
async def agent_health():
    """健康检查。"""
    return {"status": "ok"}


@router.get("/sessions")
async def agent_sessions():
    """会话列表（内存态，重启即清空）。"""
    items = sorted(_sessions.values(), key=lambda s: s["updated_at"], reverse=True)
    return {"sessions": items}


@router.post("/chat")
async def agent_chat(req: AgentChatRequest):
    """SSE 流式聊天：先推送路由和工具结果，再逐字推送回答。"""

    async def event_stream() -> AsyncIterator[dict[str, str]]:
        session = _sessions.setdefault(
            req.thread_id,
            {"thread_id": req.thread_id, "title": req.message[:24], "updated_at": 0.0},
        )
        session["title"] = session["title"] or req.message[:24]
        session["updated_at"] = time.time()

        try:
            agent = await _get_supervisor()
        except Exception as exc:  # 缺 API Key 等构建期错误，转成可读事件
            yield _sse({"type": "error", "message": str(exc)})
            return

        config = {"configurable": {"thread_id": req.thread_id}}
        answer_text = ""  # 拼出完整回答，结束后写进 MySQL 历史
        try:
            # updates：节点级更新（路由 / 专家结果）；messages：token 增量
            async for mode, payload in agent.astream(
                {"messages": [{"role": "user", "content": req.message}]},
                config=config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates":
                    for _node, update in (payload or {}).items():
                        for msg in (update or {}).get("messages", []):
                            for tc in getattr(msg, "tool_calls", None) or []:
                                yield _sse({
                                    "type": "route",
                                    "tool": tc["name"],
                                    "agent": EXPERT_TITLES.get(tc["name"], tc["name"]),
                                    "args": tc.get("args", {}),
                                })
                            if type(msg).__name__ == "ToolMessage":
                                yield _sse({
                                    "type": "tool_result",
                                    "tool": msg.name,
                                    "agent": EXPERT_TITLES.get(msg.name or "", msg.name or ""),
                                    "content": str(msg.content),
                                })
                elif mode == "messages":
                    chunk, _meta = payload
                    # ToolMessage 也会进 messages 流，其内容已由 tool_result 事件发过，跳过防重复
                    if getattr(chunk, "type", "") == "tool":
                        continue
                    content = getattr(chunk, "content", "")
                    # tool_call 的 chunk content 为空；只发真正的文本增量
                    if isinstance(content, str) and content:
                        answer_text += content
                        yield _sse({"type": "token", "content": content})
                    elif isinstance(content, list):
                        text = "".join(b.get("text", "") for b in content if isinstance(b, dict))
                        if text:
                            answer_text += text
                            yield _sse({"type": "token", "content": text})

            # 问一句存一条，前端侧边栏的「历史对话」就是读这张表
            memory.save_message("user", req.message)
            memory.save_message("assistant", answer_text)
            yield _sse({"type": "done"})
        except Exception as exc:  # 流式过程中任何异常都转成 error 事件
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return EventSourceResponse(event_stream())
