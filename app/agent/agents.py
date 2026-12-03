"""四个专家子 Agent：每个只带自己的工具和系统提示词。

为什么不做成一个"全家桶"单 agent：所有工具塞给同一个提示词，
模型在"该算数还是该写文件"之间容易犹豫，工具说明互相干扰。
拆成专家后，每个 agent 的提示词只讲自己那一摊，路由由 Supervisor 负责。

其中「知识库专家」就是原来的 RAG 链路：它调用 search_knowledge_base
去 Milvus 里检索，这样 RAG 和 Agent 就合并成了同一个入口。

模型实例复用 ``agent.py`` 的模型工厂，``model`` 参数留出
注入假模型的口子（离线测试用，不用 API Key）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from .agent import _chat_model, message_text
from .knowledge_tools import search_knowledge_base
from .tools import calculator, get_current_time, read_file, write_file


@dataclass(frozen=True)
class ExpertSpec:
    """一个专家的静态定义：工具名、给 Supervisor 看的说明、工具集、提示词。"""

    tool_name: str          # Supervisor 看到的工具名
    title: str              # 前端徽标显示的中文名
    description: str        # Supervisor 选人时读的"招聘启事"
    tools: list[Any] = field(default_factory=list)
    system_prompt: str = ""


KNOWLEDGE_PROMPT = """你是知识库专家，负责根据用户上传的文档回答问题：
1. 必须先调用 search_knowledge_base 检索，不要凭记忆或想象回答。
2. 只根据检索到的片段回答；片段里没有的内容，明确说"知识库里没有相关内容"，不要编造。
3. 回答里注明信息来自哪个文件。
4. 检索结果不理想时，可以换个更具体的关键词再检索一次。
"""

MATH_PROMPT = """你是计算专家，只做数学计算：
1. 任何数值计算必须调用 calculator 工具，不要心算。
2. 复合运算拆成多步，逐步调用工具核对。
3. 结果保留必要的精度，并用一句话说明。
"""

FILE_PROMPT = """你是文件专家，负责项目目录内的文件读写：
1. 读写前先想清楚路径（相对项目根目录），越界路径会被沙箱拒绝。
2. 写文件前不要覆盖已有内容，除非用户明确要求覆盖。
3. 操作完成后用一句话报告改了哪个文件、写了什么。
"""

GENERAL_PROMPT = """你是通用问答助手：
1. 涉及"现在几点/今天几号"必须调用 get_current_time 工具。
2. 闲聊、解释、总结等直接回答，用中文，简洁明了。
"""


#: 专家清单（顺序即 Supervisor 工具列表顺序）
EXPERT_SPECS: list[ExpertSpec] = [
    ExpertSpec(
        tool_name="ask_knowledge_expert",
        title="知识库专家",
        description=(
            "知识库问答专家（RAG）。凡是问用户上传的文档、资料、说明书、笔记里的内容，"
            "都交给他。输入应为用户的原问题，不要自己改写答案。"
        ),
        tools=[search_knowledge_base],
        system_prompt=KNOWLEDGE_PROMPT,
    ),
    ExpertSpec(
        tool_name="ask_math_expert",
        title="计算专家",
        description=(
            "数学计算专家。凡是需要精确计算的场景都交给他："
            "表达式求值、多步运算、数值比较。输入应为完整的算式或计算任务。"
        ),
        tools=[calculator],
        system_prompt=MATH_PROMPT,
    ),
    ExpertSpec(
        tool_name="ask_file_expert",
        title="文件专家",
        description=(
            "文件操作专家。读取项目内文件、写入或追加文本文件都交给他。"
            "输入应包含明确的文件路径和内容要求。"
        ),
        tools=[read_file, write_file],
        system_prompt=FILE_PROMPT,
    ),
    ExpertSpec(
        tool_name="ask_general_expert",
        title="通用问答",
        description=(
            "通用问答助手。时间查询、闲聊、概念解释、总结归纳等"
            "不需要计算和文件操作的任务交给他。"
        ),
        tools=[get_current_time],
        system_prompt=GENERAL_PROMPT,
    ),
]

#: 工具名 -> 中文标题（前端徽标用）
EXPERT_TITLES: dict[str, str] = {spec.tool_name: spec.title for spec in EXPERT_SPECS}


def build_expert(spec: ExpertSpec, model: str | BaseChatModel | None = None, *, temperature: float = 0.0) -> Any:
    """构造一个专家 agent。

    Args:
        spec: 专家定义。
        model: 模型名或现成的 ``BaseChatModel``（测试注入假模型用）。
            不传则所有专家共用 ``agent.py`` 的默认模型配置。
        temperature: 采样温度，默认 0。
    """
    if isinstance(model, BaseChatModel):
        chat_model: BaseChatModel = model
    else:
        chat_model = _chat_model(model, temperature)

    return create_agent(
        model=chat_model,
        tools=list(spec.tools),
        system_prompt=spec.system_prompt,
        middleware=[],  # 工具自身的 ToolException 已能回灌，专家层不再叠加重试
        name=spec.tool_name.removeprefix("ask_").removesuffix("_expert") + "_expert",
    )


def expert_reply(agent: Any, task: str) -> str:
    """把任务交给专家并取回最终文本回复。"""
    result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    return message_text(result["messages"][-1])
