"""
Streamlit 前端页面：一个对话入口
启动: streamlit run frontend/streamlit_app.py

页面结构：
  左侧栏 —— 知识库管理（上传 / 文件列表 / 新对话 / 清空）
  主区域 —— 对话记录 + 输入框
"""
import json
import uuid

import requests
import streamlit as st

st.set_page_config(page_title="智能问答", page_icon="💬", layout="centered")
BACKEND = "http://localhost:8000"

# 支持上传的文件后缀
FILE_TYPES = ["txt", "md", "pdf", "docx", "py", "json", "csv",
              "html", "xml", "yaml", "yml", "js", "java", "c", "go", "log"]

# 示例问题（空对话时展示，点一下就能问）
EXAMPLES = [
    ("文档里模型地址怎么配？", "问文档内容"),
    ("帮我算 (128+72)*3/8", "做数学计算"),
    ("现在几点了？", "查当前时间"),
]

st.title("💬 智能问答")
st.caption("问文档内容会自动检索知识库；算数、读写文件、查时间会自动调用工具。")

st.session_state.setdefault("thread_id", uuid.uuid4().hex[:8])
st.session_state.setdefault("messages", [])


def api(path: str, method: str = "get", timeout: int = 30, **kwargs):
    """调用后端接口，网络异常时返回 None（页面不崩）。"""
    try:
        return requests.request(method, f"{BACKEND}{path}", timeout=timeout, **kwargs)
    except Exception:
        return None


# ==================== 左侧栏：知识库管理 ====================
with st.sidebar:
    st.subheader("📚 知识库")

    uploaded = st.file_uploader("选择文档", type=FILE_TYPES, label_visibility="collapsed")
    if uploaded is not None:
        if st.button("上传并入库", type="primary", use_container_width=True):
            with st.spinner("正在切分和向量化…"):
                resp = api(
                    "/upload", "post", timeout=180,
                    files={"file": (uploaded.name, uploaded.getvalue())},
                )
            if resp is not None and resp.status_code == 200:
                st.success(f"已入库 {resp.json()['chunks']} 个片段")
            else:
                st.error(f"上传失败：{resp.text if resp is not None else '后端未启动'}")

    st.divider()

    resp = api("/documents", timeout=10)
    documents = resp.json()["files"] if resp is not None and resp.status_code == 200 else []
    if documents:
        st.caption(f"共 {len(documents)} 个文档")
        for doc in documents:
            name_col, del_col = st.columns([5, 1], vertical_alignment="center")
            name_col.markdown(f"📄 {doc['filename']}")
            name_col.caption(f"{doc['size'] / 1024:.1f} KB")
            if del_col.button("✕", key=f"del_{doc['filename']}", help="删除该文档"):
                api(f"/documents/{doc['filename']}", "delete", timeout=60)
                st.rerun()
    else:
        st.caption("还没有文档，上传后就能针对文档提问")

    st.divider()

    if st.button("🆕 新对话", use_container_width=True):
        # 换一个 thread_id 等于清空 Agent 的多轮记忆
        st.session_state.thread_id = uuid.uuid4().hex[:8]
        st.session_state.messages = []
        st.rerun()

    if st.button("🧹 清空知识库", use_container_width=True):
        resp = api("/knowledge", "delete", timeout=60)
        if resp is not None and resp.status_code == 200:
            st.success("已清空")
            st.rerun()

    st.divider()

    # 历史对话：读到的是 MySQL 里保存的记录，刷新页面也不会丢
    with st.expander("📜 历史对话"):
        resp = api("/history", timeout=10)
        if resp is None:
            st.caption("后端未连接")
        elif resp.status_code != 200:
            st.caption("读不到历史：请确认 MySQL 服务已启动（管理员执行 net start MYSQL80）")
        else:
            history = resp.json()["messages"]
            if not history:
                st.caption("暂无记录（问一句就会自动存进来）")
            else:
                st.caption(f"共 {len(history)} 条，最新在前")
                # 倒序显示：最近的一问一答排在最上面，不用往下滚
                for msg in reversed(history[-20:]):
                    who = "🧑 你" if msg["role"] == "user" else "🤖 助手"
                    st.markdown(f"**{who}**：{msg['content'][:80]}")
        if st.button("清空历史", use_container_width=True):
            api("/history", "delete", timeout=30)
            st.rerun()

    st.divider()
    st.caption(f"接口文档：[打开 /docs]({BACKEND}/docs)")


# ==================== 主区域：渲染辅助 ====================
def render_events(events: list[dict]):
    """渲染「调用过程」：路由到谁、工具返回了什么。"""
    with st.expander(f"🔀 调用过程 · {len(events)} 步"):
        for event in events:
            if event["kind"] == "route":
                st.markdown(f"➡️ **{event['agent']}**")
                if event["detail"]:
                    st.caption(event["detail"])
            elif event["kind"] == "result":
                st.markdown(f"✅ **{event['agent']}** 返回")
                st.caption(event["detail"][:400] or "（空）")
            else:
                st.error(event["detail"])


def render_message(msg: dict):
    """渲染一条历史消息。"""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("events"):
            render_events(msg["events"])


# ==================== 主区域：对话 ====================
if not st.session_state.messages:
    st.info("可以直接提问。想让我读资料，先在左侧上传文档。")
    cols = st.columns(len(EXAMPLES))
    for col, (text, hint) in zip(cols, EXAMPLES):
        if col.button(text, use_container_width=True, help=hint):
            st.session_state.pending = text
            st.rerun()

for message in st.session_state.messages:
    render_message(message)

typed = st.chat_input("输入问题…")
question = typed or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🤔 正在思考…")
        answer = ""
        events: list[dict] = []

        resp = api(
            "/agent/chat", "post", timeout=300, stream=True,
            json={"message": question, "thread_id": st.session_state.thread_id},
        )
        if resp is None:
            events.append({"kind": "error", "detail": "连接后端失败，请确认 8000 端口的服务已启动"})
        elif resp.status_code != 200:
            events.append({"kind": "error", "detail": f"后端返回 {resp.status_code}"})
        else:
            # 逐行解析 SSE：token 是回答正文，route/tool_result 是调用过程
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                try:
                    event = json.loads(raw_line[5:].strip())
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                if etype == "token":
                    answer += event["content"]
                    placeholder.markdown(answer + "▌")
                elif etype == "route":
                    args = event.get("args") or {}
                    events.append({
                        "kind": "route",
                        "agent": event["agent"],
                        "detail": args.get("task", "") if isinstance(args, dict) else "",
                    })
                elif etype == "tool_result":
                    events.append({
                        "kind": "result",
                        "agent": event["agent"],
                        "detail": str(event.get("content", "")),
                    })
                elif etype == "error":
                    events.append({"kind": "error", "detail": event.get("message", "未知错误")})
                elif etype == "done":
                    break

        placeholder.markdown(answer or "（没有收到回答）")
        if events:
            render_events(events)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer or "（没有收到回答）",
        "events": events,
    })

    # 重跑一次，让侧边栏的「历史对话」把刚落库的这条也读出来（否则总是慢一条）
    st.rerun()
