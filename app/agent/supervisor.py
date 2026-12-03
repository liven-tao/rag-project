"""Supervisor 编排：LLM 路由的多 Agent 架构。

思路（"agent 即工具"模式）：

    Supervisor 也是一个 create_agent，但它的"工具"不是 calculator 这类
    原子工具，而是三个专家 agent。Supervisor 的 LLM 读用户请求后，
    决定调用哪个专家（= 路由），把任务完整转述过去；专家跑完把结果
    作为工具结果回灌，Supervisor 汇总后回答用户。

直接运行本文件可看演示::

    python -m app.agent.supervisor "帮我算 (128+72)*3/8，再把算式和结果写进 result.txt"
"""

from __future__ import annotations

import sys
from typing import Annotated, Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from pydantic import Field

from .agent import message_text
from .agents import EXPERT_SPECS, build_expert, expert_reply

SUPERVISOR_PROMPT = """你是专家团队的主管，负责把用户请求交给合适的专家完成：

1. 问上传文档/资料/文件里的内容 → ask_knowledge_expert
2. 数学计算（求值、多步运算、数值比较）→ ask_math_expert
3. 读取/写入/追加项目内文件 → ask_file_expert
4. 时间查询、闲聊、解释说明 → ask_general_expert
5. 复合任务依次调用多个专家。例如"算出结果并写进 result.txt"：
   先问计算专家拿到结果，再把算式和结果连同文件路径一起交给文件专家。
6. 转述任务时必须完整，包含所有数字、路径和格式要求，不要省略。
7. 拿到专家结果后用中文简洁汇总回答；专家失败时如实说明原因。
8. 简单寒暄可以不调专家，直接回答。
"""


def _make_expert_tool(spec: Any, agent: Any) -> Any:
    """把一个专家 agent 包装成 Supervisor 可调用的工具。"""

    @tool(spec.tool_name, description=spec.description)
    def _run(
        task: Annotated[str, Field(description="交给该专家的完整任务描述，包含全部数字、路径和要求")],
    ) -> str:
        result = expert_reply(agent, task)
        if not result.strip():
            raise ValueError(f"{spec.title} 返回了空结果")
        return result

    return _run


def build_supervisor(
    model: str | BaseChatModel | None = None,
    *,
    expert_model: str | BaseChatModel | None = None,
    temperature: float = 0.0,
    checkpointer: Any | None = None,
) -> Any:
    """创建 Supervisor 编排的多 Agent 系统。

    Args:
        model: Supervisor 用的模型名或实例（默认读 .env 配置）。
        expert_model: 专家们用的模型名或实例；不传与 Supervisor 相同。
            测试时可以分别注入两个不同的假模型。
        temperature: 采样温度，默认 0。
        checkpointer: 传 ``InMemorySaver()`` 即可支持多轮记忆（配合固定
            ``thread_id`` 使用）。

    Returns:
        编译好的 agent，``agent.invoke({"messages": [...]})`` 调用，
        流式用 ``agent.astream(..., stream_mode=["updates", "messages"])``。
    """
    # 每个专家各建一个实例；传假模型时同一个实例可以共用
    expert_instances = {
        spec.tool_name: build_expert(spec, expert_model, temperature=temperature)
        for spec in EXPERT_SPECS
    }
    expert_tools = [
        _make_expert_tool(spec, expert_instances[spec.tool_name])
        for spec in EXPERT_SPECS
    ]

    if isinstance(model, BaseChatModel):
        chat_model: BaseChatModel = model
    else:
        from .agent import _chat_model

        chat_model = _chat_model(model, temperature)

    return create_agent(
        model=chat_model,
        tools=expert_tools,
        system_prompt=SUPERVISOR_PROMPT,
        middleware=[ToolRetryMiddleware(max_retries=1, on_failure="continue")],
        checkpointer=checkpointer,
        name="supervisor",
    )


def main() -> int:
    """命令行演示。"""
    question = " ".join(sys.argv[1:]).strip() or "帮我算 (128+72)*3/8，再把算式和结果写进 result.txt"
    try:
        supervisor = build_supervisor()
    except Exception as exc:  # noqa: BLE001 —— 模型工厂抛的是带说明的异常
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(f"问：{question}\n")
    result = supervisor.invoke({"messages": [{"role": "user", "content": question}]})
    print(message_text(result["messages"][-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
