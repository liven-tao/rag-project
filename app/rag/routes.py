"""RAG 接口：文档上传 / 文件列表 / SSE 流式问答 / 知识库管理 / 对话记忆。"""
import glob
import os

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.rag import memory, pipeline, store

router = APIRouter(tags=["RAG"])

# 支持上传的文件后缀（文本类直接用 open() 读，pdf/docx 单独解析）
ALLOWED_EXTS = {
    ".txt", ".md", ".pdf", ".docx", ".py", ".json", ".csv",
    ".html", ".xml", ".yaml", ".yml", ".js", ".java", ".c", ".go", ".log",
}


class QuestionRequest(BaseModel):
    """问答请求体，question 不能为空。"""
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问")


@router.post("/upload", tags=["RAG-文档"])
async def upload(file: UploadFile = File(...)):
    """上传文档 -> 切分 -> 写入向量库。"""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"暂不支持 {ext}，支持的格式：txt/md/pdf/docx/py/json/csv 等")

    path = os.path.join("data", file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())

    count = pipeline.upload_and_index(path)
    return {"filename": file.filename, "chunks": count, "message": "上传成功"}


@router.get("/documents", tags=["RAG-文档"])
async def list_documents():
    """列出 data/ 文件夹里所有已上传的文件。"""
    files = []
    for f in glob.glob(os.path.join("data", "*")):
        if os.path.isfile(f):
            files.append({"filename": os.path.basename(f), "size": os.path.getsize(f)})
    return {"files": files}


@router.post("/chat", tags=["RAG-问答"])
async def chat(req: QuestionRequest):
    """SSE 流式问答：边生成边返回，实现逐字打字效果。"""
    async def generate():
        try:
            async for token in pipeline.rag_stream(req.question):
                yield {"data": token}
            yield {"data": "[DONE]"}
        except Exception as e:
            yield {"data": f"[ERROR] {e}"}

    return EventSourceResponse(generate())


@router.delete("/knowledge", tags=["RAG-文档"])
async def clear_knowledge():
    """清空向量知识库 + 删除 data/ 下的原始文件。"""
    try:
        store.drop_all()
        for f in glob.glob(os.path.join("data", "*")):
            os.remove(f)
        return {"message": "知识库和原始文件已清空"}
    except Exception as e:
        raise HTTPException(500, f"清空失败: {e}")


@router.delete("/documents/{filename}", tags=["RAG-文档"])
async def delete_document(filename: str):
    """删除单个文档：删原始文件 + 删该文件在向量库里的所有向量。"""
    try:
        path = os.path.join("data", filename)
        if not os.path.isfile(path):
            raise HTTPException(404, f"文件不存在: {filename}")
        os.remove(path)
        store.delete_by_source(filename)
        return {"message": f"已删除 {filename}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"删除失败: {e}")


@router.get("/history", tags=["RAG-记忆"])
async def history():
    """获取最近 50 条对话记录。"""
    try:
        return {"messages": memory.get_history()}
    except Exception as e:
        raise HTTPException(500, f"读取历史失败: {e}")


@router.delete("/history", tags=["RAG-记忆"])
async def reset_history():
    """清空所有对话记录。"""
    try:
        memory.clear_history()
        return {"message": "对话记忆已清空"}
    except Exception as e:
        raise HTTPException(500, f"清空失败: {e}")
