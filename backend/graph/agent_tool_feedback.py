"""从子图消息保留工具错误及其重试标记。"""

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from backend.schemas.agent_protocol import AgentIssue


def tool_payload(message: ToolMessage) -> dict[str, Any] | None:
    for value in (message.artifact, message.content):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                continue
        if isinstance(value, dict):
            return value
    return None


def successful_tool_payloads(
    messages: Sequence[BaseMessage], tool: str, **expected: str
) -> list[dict[str, Any]]:
    results = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != tool:
            continue
        payload = tool_payload(message)
        if payload and payload.get("ok") is True and all(
            payload.get(key) == value for key, value in expected.items()
        ):
            results.append(payload)
    return results


def confirmed_empty_search(results: Sequence[dict[str, Any]]) -> bool:
    return bool(results) and all(result.get("items") == [] for result in results)


def tool_issues(messages: Sequence[BaseMessage]) -> list[AgentIssue]:
    """相同工具和参数再次调用成功时，移除该调用先前的错误。"""
    calls: dict[str, tuple[str, str]] = {}
    issues: dict[tuple[str, str], AgentIssue] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call_id := call.get("id"):
                    calls[call_id] = (
                        call["name"], json.dumps(call["args"], sort_keys=True, default=str)
                    )
        if not isinstance(message, ToolMessage):
            continue
        tool = message.name or "tool"
        key = calls.get(message.tool_call_id, (tool, message.tool_call_id))
        payload = tool_payload(message)
        if payload is not None and payload.get("ok") is True:
            issues.pop(key, None)
        elif payload is not None and payload.get("ok") is False:
            issues[key] = AgentIssue(
                code=str(payload.get("error_code") or "").strip() or "tool_failed",
                message=str(payload.get("message") or payload.get("error") or "工具调用失败").strip()
                or "工具调用失败",
                retryable=payload.get("retryable") is True,
                tool=tool,
            )
        elif message.status == "error":
            issues[key] = AgentIssue(code="tool_failed", message="工具调用失败", tool=tool)
    return list(issues.values())
