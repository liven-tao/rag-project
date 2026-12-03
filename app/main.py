"""统一入口：RAG 智能问答 + 多 Agent 助手，一个 FastAPI 应用、一套接口文档。

启动: uvicorn app.main:app --reload --port 8000
接口文档: http://localhost:8000/docs
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.routes import router as agent_router
from app.rag import memory, store
from app.rag.routes import router as rag_router

app = FastAPI(title="RAG + Agent 智能问答系统", version="2.0.0")

# 前端是本地页面，直接放开跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 两组接口挂在同一个应用上
app.include_router(rag_router)
app.include_router(agent_router)

# 启动时初始化向量库集合和 MySQL 表（失败只警告，不影响服务启动）
store.ensure_collection()
memory.init_mysql()


@app.get("/", tags=["健康检查"])
async def root():
    """根路径，用于确认服务已启动。"""
    return {"message": "RAG + Agent 智能问答系统已启动", "docs": "/docs"}
