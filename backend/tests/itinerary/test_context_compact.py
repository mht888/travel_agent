import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_from_dict
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from openai import BadRequestError

from backend.graph import nodes
from backend.schemas.trip import TripRequirements
from backend.services.conversation import conversation_store
from backend.services.conversation.context_compact import CompactState, ContextBudget, ContextCompactor
from backend.services.conversation.conversation_store import ConversationStore, ItineraryRunArchive


def _group(prefix, *contents):
    ids = [f"{prefix}-{index}" for index, _ in enumerate(contents)]
    return [
        AIMessage(content="", tool_calls=[{"id": item, "name": "search", "args": {}} for item in ids]),
        *(ToolMessage(content=content, tool_call_id=item) for item, content in zip(ids, contents, strict=True)),
    ]


def _assert_paired(messages):
    pending = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            pending.remove(message.tool_call_id)
        else:
            assert not pending
            if isinstance(message, AIMessage):
                pending = {call["id"] for call in message.tool_calls}
    assert not pending


def test_cheap_layers_protect_parallel_group_and_original_data():
    original = [
        SystemMessage(content="system"),
        HumanMessage(content="trip"),
        *_group("removed", "old", "parallel"),
        *_group("shortened", "景点详情" * 200),
        *_group("latest", "a" * 9000, "b" * 9000, "small", "small"),
    ]
    model = AsyncMock(return_value=AIMessage(content="done"))
    summary = SimpleNamespace(ainvoke=AsyncMock())
    compact = ContextCompactor(
        SimpleNamespace(ainvoke=model),
        ContextBudget(input_tokens=5000, tool_result_tokens=700, max_messages=9),
        summarizer=summary,
    )

    asyncio.run(compact.ainvoke(original, CompactState(), progress='{"matrix_id":"matrix-1"}'))

    view = model.await_args.args[0]
    _assert_paired(view)
    assert all("removed" not in str(message) for message in view)
    assert any("matrix-1" in message.content for message in view)
    tools = {message.tool_call_id: message.content for message in view if isinstance(message, ToolMessage)}
    assert "shortened-0" in tools["shortened-0"] and "景点详情" not in tools["shortened-0"]
    assert 20 < len(tools["latest-0"]) < 300
    assert tools["latest-2"] == tools["latest-3"] == "small"
    assert len(original[-4].content) == 9000
    summary.ainvoke.assert_not_awaited()


def test_model_summary_reuses_previous_summary_and_keeps_recent_groups():
    original = [SystemMessage(content="system"), HumanMessage(content="trip")]
    for index in range(4):
        original.extend(_group(str(index), "路线信息" * 100))
    model = AsyncMock(return_value=AIMessage(content="done"))
    summary = AsyncMock(side_effect=[AIMessage(content="已完成景点查找"), AIMessage(content="路线已生成")])
    compact = ContextCompactor(
        SimpleNamespace(ainvoke=model, kwargs={"tools": [{"description": "a" * 900}]}),
        ContextBudget(input_tokens=250, tool_result_tokens=2000), summarizer=SimpleNamespace(ainvoke=summary),
    )
    state = CompactState()
    asyncio.run(compact.ainvoke(original, state))
    first_view = model.await_args.args[0]
    _assert_paired(first_view)
    assert any("已完成景点查找" in message.content for message in first_view)
    assert [item.tool_call_id for item in first_view if isinstance(item, ToolMessage)] == ["2-0", "3-0"]

    original.extend(_group("4", "新的工具结果"))
    asyncio.run(compact.ainvoke(original, state))
    assert json.loads(summary.await_args.args[0][-1].content)["previous_summary"] == "已完成景点查找"
    second_view = model.await_args.args[0]
    _assert_paired(second_view)
    assert [item.tool_call_id for item in second_view if isinstance(item, ToolMessage)] == ["3-0", "4-0"]
    assert len(original) == 12


def test_overflow_retries_once_and_summary_failure_circuit_opens():
    original = [HumanMessage(content="trip"), *_group("first", "one"), *_group("last", "two")]
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    overflow = BadRequestError("maximum context length exceeded", response=response, body={})
    model = AsyncMock(side_effect=[overflow, AIMessage(content="done"), overflow])
    summary = AsyncMock(side_effect=RuntimeError("summary failed"))
    compactor = ContextCompactor(
        SimpleNamespace(ainvoke=model), ContextBudget(input_tokens=1, tool_result_tokens=2000),
        summarizer=SimpleNamespace(ainvoke=summary),
    )
    state = CompactState(summary_failures=1)
    asyncio.run(compactor.ainvoke(original, state))
    with pytest.raises(BadRequestError):
        asyncio.run(compactor.ainvoke(original, state))
    assert model.await_count == 3 and summary.await_count == 2
    assert state.summary_failures == 3
    _assert_paired(model.await_args.args[0])


def test_child_graph_archives_full_tool_result_before_compacting(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    monkeypatch.setattr(nodes, "CHILD_CONTEXT_BUDGET", ContextBudget(input_tokens=5000, tool_result_tokens=300))
    store = ConversationStore(uuid4())
    archive = ItineraryRunArchive(store, "turn", "run", TripRequirements(destination="成都", origin="深圳", duration_days=1))
    content = "完整景点工具结果" * 2000

    @tool
    def search() -> str:
        """Search for attractions."""
        return content

    async def model(messages):
        if isinstance(messages[-1], ToolMessage):
            records = [json.loads(line) for line in (store.directory / "context.jsonl").read_text(encoding="utf-8").splitlines()]
            assert records[-1]["payload"]["data"]["content"] == content
            assert len(messages[-1].content) < 500
            return AIMessage(content="finished")
        return _group("search", "")[0]

    graph = StateGraph(nodes.ToolCallingState)
    graph.add_node("agent", nodes.create_agent_node(RunnableLambda(model)))
    graph.add_node("tools", nodes.create_tool_node([search]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda state: "tools" if state["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "agent")

    async def run():
        run_token = conversation_store.active_run_archive.set(archive)
        child_token = conversation_store.active_child_task.set(("attraction", "request"))
        try:
            return await graph.compile().ainvoke({"messages": [HumanMessage(content="trip")]})
        finally:
            conversation_store.active_child_task.reset(child_token)
            conversation_store.active_run_archive.reset(run_token)

    result = asyncio.run(run())
    records = [json.loads(line) for line in (store.directory / "context.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 4
    assert {event["request_id"] for event in records} == {"request"}
    assert len({event["context_id"] for event in records}) == 1
    assert messages_from_dict([event["payload"] for event in records]) == result["messages"]
