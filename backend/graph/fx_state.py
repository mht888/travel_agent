"""FX Rate Agent 的 LangGraph 状态。

汇率 Agent 的最终产物已经落盘（latest.json），state 只保留循环所需的消息，
运维摘要直接由 run_fx_agent 从最后一条 AI 消息提取后返回。

messages 必须挂 add_messages reducer：
    Agent 与 ToolNode 之间是循环，工具结果要追加而不是覆盖历史。
"""

from backend.graph.nodes import ToolCallingState


class FXAgentState(ToolCallingState, total=False):
    """汇率 Agent 的循环状态。"""
