"""Supervisor 多 Agent 编排的离线测试。

不需要 API Key，也不联网 —— Supervisor 和专家分别注入假模型。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from app.agent.agents import EXPERT_SPECS
from app.agent.supervisor import build_supervisor

from test_agent import ScriptedChatModel

# 文件工具的沙箱根目录就是项目根目录（app/agent/tools.py 里的 PROJECT_ROOT）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def tool_call(name: str, args: dict[str, Any], call_id: str = "t1") -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": call_id, "type": "tool_call"},
    ])


def make_supervisor(supervisor_responses: list[AIMessage], expert_responses: list[AIMessage]) -> Any:
    supervisor_model = ScriptedChatModel(responses=list(supervisor_responses))
    expert_model = ScriptedChatModel(responses=list(expert_responses))
    return build_supervisor(model=supervisor_model, expert_model=expert_model)


def tool_messages(result: Any) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


# ---------------------------------------------------------------------------
# 路由：Supervisor 把任务交给正确的专家，专家结果回灌汇总
# ---------------------------------------------------------------------------


def test_路由到计算专家() -> None:
    agent = make_supervisor(
        supervisor_responses=[
            tool_call("ask_math_expert", {"task": "算 (128+72)*3/8"}),
            AIMessage(content="结果是 75"),
        ],
        expert_responses=[AIMessage(content="(128+72)*3/8 = 75")],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "算 (128+72)*3/8"}]})

    executed = tool_messages(result)
    assert [m.name for m in executed] == ["ask_math_expert"]
    assert "75" in str(executed[0].content), "专家结果应当回灌给 Supervisor"
    assert result["messages"][-1].content == "结果是 75"


def test_路由到知识库专家() -> None:
    """RAG 合并进 Agent 后，文档类问题应当路由到知识库专家。"""
    agent = make_supervisor(
        supervisor_responses=[
            tool_call("ask_knowledge_expert", {"task": "文档里模型地址怎么配置"}),
            AIMessage(content="文档里说要改 LLM_BASE_URL"),
        ],
        expert_responses=[AIMessage(content="根据片段1，改 .env 里的 LLM_BASE_URL")],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "文档里模型地址怎么配？"}]})

    executed = tool_messages(result)
    assert [m.name for m in executed] == ["ask_knowledge_expert"]
    assert "LLM_BASE_URL" in str(executed[0].content), "专家结果应当回灌给 Supervisor"
    assert result["messages"][-1].content == "文档里说要改 LLM_BASE_URL"


def test_路由到文件专家并真的写文件() -> None:
    path = ".test_tmp/supervisor_note.txt"
    (PROJECT_ROOT / ".test_tmp").mkdir(exist_ok=True)
    agent = make_supervisor(
        supervisor_responses=[
            tool_call("ask_file_expert", {"task": f"把 '你好' 写入 {path}"}),
            AIMessage(content="已写入"),
        ],
        expert_responses=[
            tool_call("write_file", {"path": path, "content": "你好"}, call_id="e1"),
            AIMessage(content="已写入 2 个字符"),
        ],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "把 '你好' 写进文件"}]})

    executed = tool_messages(result)
    assert executed[0].name == "ask_file_expert"
    # 专家在子 agent 里自己跑 write_file，外层只看到专家的最终回复
    assert "已写入" in str(executed[0].content)
    assert result["messages"][-1].content == "已写入"

    target = PROJECT_ROOT / path
    assert target.read_text(encoding="utf-8") == "你好", "文件应当真的被写入"


def test_无需专家时直接回答() -> None:
    agent = make_supervisor(
        supervisor_responses=[AIMessage(content="你好！有什么可以帮你？")],
        expert_responses=[],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "你好"}]})
    assert result["messages"][-1].content == "你好！有什么可以帮你？"
    assert tool_messages(result) == []


def test_复合任务依次调用两个专家() -> None:
    path = ".test_tmp/supervisor_calc.txt"
    (PROJECT_ROOT / ".test_tmp").mkdir(exist_ok=True)
    agent = make_supervisor(
        supervisor_responses=[
            tool_call("ask_math_expert", {"task": "算 6*7"}, call_id="t1"),
            tool_call(
                "ask_file_expert",
                {"task": "把 '6*7=42' 写入 " + path},
                call_id="t2",
            ),
            AIMessage(content="算好了也写好了"),
        ],
        expert_responses=[
            AIMessage(content="6*7 = 42"),
            tool_call("write_file", {"path": path, "content": "6*7=42"}, call_id="e1"),
            AIMessage(content="已写入"),
        ],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "算 6*7 并写入文件"}]})

    names = [m.name for m in tool_messages(result)]
    assert names == ["ask_math_expert", "ask_file_expert"]

    target = PROJECT_ROOT / path
    assert target.read_text(encoding="utf-8") == "6*7=42", "文件专家应当真的把结果写进文件"


# ---------------------------------------------------------------------------
# 多轮记忆：checkpointer + 固定 thread_id
# ---------------------------------------------------------------------------


def test_多轮记忆() -> None:
    agent = make_supervisor(
        supervisor_responses=[
            AIMessage(content="你好，小明！"),
            AIMessage(content="你刚才做了自我介绍。"),
        ],
        expert_responses=[],
    )
    config = {"configurable": {"thread_id": "u1"}}
    first = agent.invoke({"messages": [{"role": "user", "content": "我叫小明"}]}, config=config)
    second = agent.invoke({"messages": [{"role": "user", "content": "我叫什么？"}]}, config=config)

    assert first["messages"][-1].content == "你好，小明！"
    assert second["messages"][-1].content == "你刚才做了自我介绍。"


# ---------------------------------------------------------------------------
# 结构：三个专家、工具名、说明齐全
# ---------------------------------------------------------------------------


def test_专家清单完整() -> None:
    names = {spec.tool_name for spec in EXPERT_SPECS}
    assert names == {
        "ask_knowledge_expert",
        "ask_math_expert",
        "ask_file_expert",
        "ask_general_expert",
    }
    for spec in EXPERT_SPECS:
        assert spec.title and spec.description and spec.system_prompt
        assert spec.tools, f"{spec.tool_name} 至少要有一个工具"
