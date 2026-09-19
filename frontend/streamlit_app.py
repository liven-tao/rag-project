"""
Streamlit 前端页面
启动: streamlit run frontend/streamlit_app.py
"""
import requests
import streamlit as st

st.set_page_config(page_title="RAG 智能问答", page_icon="📚")
BACKEND = "http://localhost:8000"  # 后端地址

st.title("📚 RAG 智能问答系统")

# ==================== 左侧栏：上传文档 + 文件列表 + 管理 ====================
with st.sidebar:
    st.header("📄 文档上传")
    f = st.file_uploader("选择文件（txt/md/pdf/docx/py/json/csv 等）", type=["txt", "md", "pdf", "docx", "py", "json", "csv", "html", "xml", "yaml", "yml", "js", "java", "c", "go", "log"])
    if f and st.button("上传入库"):
        print(f"[前端] 上传文件: {f.name}")
        resp = requests.post(f"{BACKEND}/upload", files={"file": (f.name, f.getvalue())}, timeout=120)
        print(f"[前端] 上传响应: {resp.status_code} {resp.json() if resp.status_code == 200 else resp.text}")
        if resp.status_code == 200:
            st.success(f"✅ 成功！共切分为 {resp.json()['chunks']} 个片段")
            st.rerun()
        else:
            st.error(f"❌ {resp.text}")

    st.divider()
    st.header("📁 已上传文件")
    try:
        resp = requests.get(f"{BACKEND}/documents", timeout=10)
        if resp.status_code == 200:
            files = resp.json()["files"]
            if not files:
                st.info("暂无文件")
            else:
                for finfo in files:
                    col1, col2 = st.columns([4, 1])
                    col1.write(f"📄 {finfo['filename']} ({finfo['size']} bytes)")
                    if col2.button("删除", key=f"del_{finfo['filename']}"):
                        r = requests.delete(
                            f"{BACKEND}/documents/{finfo['filename']}", timeout=30
                        )
                        if r.status_code == 200:
                            col2.success("已删")
                            st.rerun()
                        else:
                            col2.error("失败")
    except Exception as e:
        st.warning(f"获取文件列表失败: {e}")

    st.divider()
    st.header("🗑️ 管理")
    if st.button("清空对话历史"):
        resp = requests.delete(f"{BACKEND}/history", timeout=10)
        if resp.status_code == 200:
            st.success("已清空")
            st.rerun()
        else:
            st.error(f"清空失败: {resp.text}")
    if st.button("清空知识库"):
        resp = requests.delete(f"{BACKEND}/knowledge", timeout=30)
        if resp.status_code == 200:
            st.success("知识库已清空")
            st.rerun()
        else:
            st.error(f"清空失败: {resp.text}")

# ==================== 主区域：历史对话 + 提问 ====================
st.header("💬 提问")

# 展示历史对话
with st.expander("📜 历史对话（最近50条）", expanded=False):
    try:
        resp = requests.get(f"{BACKEND}/history", timeout=10)
        if resp.status_code == 200:
            msgs = resp.json()["messages"]
            if not msgs:
                st.info("暂无历史对话")
            else:
                for msg in msgs:
                    if msg["role"] == "user":
                        st.markdown(f"🧑 **你**: {msg['content']}")
                    else:
                        source = msg.get("source", "")
                        tag = f" `📎 {source}`" if source else ""
                        st.markdown(f"🤖 **助手**{tag}: {msg['content']}")
    except Exception as e:
        st.warning(f"获取历史失败: {e}")

st.divider()


def _clear_input():
    """回调函数：保存问题后清空输入框（在 widget 重新渲染前执行）"""
    if "question_input" in st.session_state and st.session_state.question_input:
        st.session_state.saved_q = st.session_state.question_input
        st.session_state.question_input = ""


q = st.text_input("输入你的问题：", key="question_input")
send = st.button("发送", type="primary", on_click=_clear_input)

if send and st.session_state.get("saved_q"):
    q = st.session_state.saved_q
    print(f"[前端] 发送提问: {q}")
    placeholder = st.empty()
    answer = ""
    try:
        with requests.post(f"{BACKEND}/chat", json={"question": q}, stream=True, timeout=300) as resp:
            print(f"[前端] 收到后端响应: {resp.status_code}")
            for raw_line in resp.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    placeholder.markdown(answer)
                    print(f"[前端] 回答完成，共收到 {len(answer)} 字符")
                elif data.startswith("[ERROR]"):
                    st.error(data)
                    print(f"[前端] 收到错误: {data}")
                else:
                    answer += data
                    placeholder.markdown(answer + "▌")
    except Exception as e:
        print(f"[前端] 异常: {e}")
        if answer:
            placeholder.markdown(answer)
        else:
            st.error(f"连接中断：{e}")
    st.session_state.pop("saved_q", None)
