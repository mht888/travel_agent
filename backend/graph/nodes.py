"""Tool Calling 工作流共用的模型调用节点。"""

from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from backend.services.conversation.context_compact import CHILD_CONTEXT_BUDGET, CompactState, ContextCompactor
from backend.services.conversation.conversation_store import active_child_task, active_run_archive


class ToolCallingState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    compact_state: CompactState


def _archive_child_messages(messages: list[BaseMessage], compact: CompactState) -> None:
    archive, task = active_run_archive.get(), active_child_task.get()
    if archive is None or task is None:
        return
    agent, request_id = task
    for message in messages:
        if message.id is None:
            message.id = uuid4().hex
        archive.append_message(message, agent=agent, request_id=request_id, context_id=compact.context_id)
        compact.archived_messages += 1


def create_agent_node(agent: Runnable):
    """将模型调用包装为 LangGraph 节点，返回待追加的消息。"""
    compactor = ContextCompactor(agent, CHILD_CONTEXT_BUDGET)

    async def agent_node(state: ToolCallingState) -> dict[str, Any]:
        compact = state.get("compact_state") or CompactState()
        messages = state["messages"]
        _archive_child_messages(messages[compact.archived_messages:], compact)
        response = await compactor.ainvoke(messages, compact)
        _archive_child_messages([response], compact)
        return {"messages": [response], "compact_state": compact}

    return agent_node


def create_tool_node(tools: list[BaseTool]):
    node = ToolNode(tools)

    async def tool_node(state: ToolCallingState, config: RunnableConfig) -> dict[str, Any]:
        result = await node.ainvoke(state, config)
        compact = state["compact_state"]
        _archive_child_messages(result["messages"], compact)
        return {**result, "compact_state": compact}

    return tool_node
