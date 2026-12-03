"""Agent 包：对外暴露常用的构造函数。

    from app.agent import build_agent, build_supervisor

    agent = build_agent()
    print(ask(agent, "帮我算 (128+72)*3/8"))
"""

from .agent import MissingApiKeyError, ask, build_agent
from .supervisor import build_supervisor
from .tools import TOOLS

__version__ = "2.0.0"

__all__ = ["MissingApiKeyError", "TOOLS", "__version__", "ask", "build_agent", "build_supervisor"]
