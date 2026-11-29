import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from backend.agents.requirement_agent import RuleBasedRequirementExtractor
from backend.agents.trip_chat_agent import TripChatAgent, get_trip_chat_agent
from backend.api import trip
from backend.config import get_settings
from backend.graph.itinerary import itinerary_workflow
from backend.main import create_app
from backend.schemas.itinerary import Itinerary
from backend.services.conversation import conversation_store
from backend.services.planning.requirement_service import RequirementService, get_requirement_service


@pytest.fixture
def chat_client(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    app = create_app()
    app.dependency_overrides[get_trip_chat_agent] = lambda: TripChatAgent()
    app.dependency_overrides[get_requirement_service] = lambda: RequirementService(RuleBasedRequirementExtractor())

    planner = AsyncMock(side_effect=lambda requirements, **_: Itinerary(trip=requirements))
    monkeypatch.setattr(trip, "run_itinerary", planner)
    with TestClient(app) as client:
        yield client, planner, app


def _post(client, **body):
    response = client.post(f"{get_settings().api_prefix}/trips/chat", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_chat_greeting_and_thanks_do_not_start_planning(chat_client):
    client, planner, _ = chat_client
    greeting = _post(client, message="你好！")
    assert greeting["intent"] == "small_talk"
    assert greeting["reply"].startswith("你好")
    assert greeting["draft"] is None and greeting["itinerary"] is None
    assert UUID(greeting["session_id"]).version == 4

    thanks = _post(client, message="谢谢", previous_draft={"destination": "成都", "duration_days": 3})
    assert thanks["intent"] == "small_talk"
    assert thanks["draft"]["duration_days"] == 3 and thanks["itinerary"] is None
    assert thanks["session_id"] != greeting["session_id"]
    planner.assert_not_awaited()


def test_chat_short_duration_follows_previous_question(chat_client):
    client, planner, _ = chat_client
    ambiguous = _post(client, message="三天")
    assert ambiguous["intent"] == "clarify"
    assert ambiguous["last_question"] == ambiguous["reply"]

    first = _post(client, message="我想从深圳出发去成都玩")
    assert first["intent"] == "plan"
    assert first["last_question"] == "计划玩几天？"
    assert first["itinerary"] is None

    session_id = first["session_id"]
    thanks = _post(
        client, message="谢谢", session_id=session_id,
        previous_draft=first["draft"], last_question=first["last_question"],
    )
    assert thanks["session_id"] == session_id
    assert thanks["last_question"] == first["last_question"]
    planner.assert_not_awaited()

    result = _post(
        client, message="三天", session_id=session_id,
        previous_draft=thanks["draft"], last_question=thanks["last_question"],
    )
    assert result["session_id"] == session_id
    assert result["intent"] == "plan"
    assert result["last_question"] is None
    assert result["itinerary"]["trip"]["destination"] == "成都"
    assert result["itinerary"]["trip"]["duration_days"] == 3
    planner.assert_awaited_once()
    assert str(planner.await_args.kwargs["conversation"].session_id) == session_id
    path = conversation_store.CONVERSATIONS_ROOT / session_id / "context.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["type"] for event in events] == ["user_message", "chat_response"] * 3
    assert [event["payload"]["message"] for event in events[::2]] == ["我想从深圳出发去成都玩", "谢谢", "三天"]
    assert events[-1]["turn_id"] == events[-2]["turn_id"] == planner.await_args.kwargs["turn_id"]
    assert all(datetime.fromisoformat(event["timestamp"]).utcoffset() == timedelta(0) for event in events)
    assert not path.with_name("state.json").exists()


def test_chat_reports_context_write_failure_before_planning(chat_client):
    client, planner, _ = chat_client
    session_id = str(uuid4())
    directory = conversation_store.CONVERSATIONS_ROOT / session_id
    (directory / "context.jsonl").mkdir(parents=True)

    response = client.post(f"{get_settings().api_prefix}/trips/chat", json={
        "message": "帮我规划成都三日游", "session_id": session_id,
    })

    assert response.status_code == 500
    assert response.json() == {"detail": "会话上下文保存失败"}
    planner.assert_not_awaited()


def test_session_events_share_request_trace_and_log_failed_planning(
    chat_client, monkeypatch, tmp_path,
):
    client, _, _ = chat_client
    original_planner = itinerary_workflow.run_itinerary
    monkeypatch.setattr(trip, "run_itinerary", original_planner)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: SimpleNamespace(openai_api_key=None))

    async def fail_planning(requirements, *, run_id):
        raise ValueError("sensitive-user-content")

    monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", fail_planning)
    url = f"{get_settings().api_prefix}/trips/chat"
    first_message = "我想从深圳出发去成都玩"
    first = client.post(url, json={"message": first_message})
    first_turn = first.json()
    session_id = first_turn["session_id"]
    with TestClient(client.app, raise_server_exceptions=False) as error_client:
        failed = error_client.post(url, json={
            "message": "三天", "session_id": session_id,
            "previous_draft": first_turn["draft"], "last_question": first_turn["last_question"],
        })
    assert failed.status_code == 500
    trace_id = failed.headers["X-Request-ID"]
    assert trace_id != first.headers["X-Request-ID"]
    path = tmp_path / "logs" / "sessions" / session_id / "events.jsonl"
    raw = path.read_text(encoding="utf-8")
    assert "sensitive-user-content" not in raw
    assert first_message not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert all(event["session_id"] == session_id for event in events)
    assert {event["trace_id"] for event in events} == {first.headers["X-Request-ID"], trace_id}
    completed, = [event for event in events if event["event"] == "itinerary.completed"]
    assert completed["trace_id"] == trace_id
    assert completed["status"] == "failed"
    assert completed["error_code"] == "ValueError"
    assert completed["usage"]["model_calls"] == 0
    assert events[-1]["status_code"] == 500


def test_chat_explicit_revision_takes_priority_over_thanks(chat_client):
    client, planner, _ = chat_client
    result = _post(client, message="谢谢，预算改成 4000 元",
                   previous_draft={"destination": "成都", "origin": "深圳", "duration_days": 3})

    assert result["intent"] == "plan"
    assert result["draft"]["budget"]["amount"] == "4000"
    planner.assert_awaited_once()


def test_chat_keeps_and_updates_origin_across_turns(chat_client):
    client, planner, _ = chat_client
    first = _post(client, message="帮我规划成都 3 日游")
    assert first["draft"]["destination"] == "成都"
    assert first["draft"]["origin"] is None
    assert first["last_question"] == "你从哪个城市出发？"
    planner.assert_not_awaited()

    second = _post(
        client, message="深圳北站", session_id=first["session_id"],
        previous_draft=first["draft"], last_question=first["last_question"],
    )
    assert second["itinerary"]["trip"]["origin"] == "深圳"

    revised = _post(
        client, message="出发地改成广州", session_id=first["session_id"], previous_draft=second["draft"],
    )
    assert revised["itinerary"]["trip"]["destination"] == "成都"
    assert planner.await_args.args[0].origin == "广州"


def test_structured_plan_requires_origin(chat_client):
    client, planner, _ = chat_client
    response = client.post(f"{get_settings().api_prefix}/trips/plan", json={"destination": "成都", "duration_days": 3})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "origin"]
    planner.assert_not_awaited()


@pytest.mark.parametrize(("message", "intent", "reply"), [
    ("Python 是什么？", "small_talk", "Python 是编程语言。你也可以问我旅行相关的问题。"),
    ("成都适合带孩子去哪玩？", "travel_qa", "可以考虑成都大熊猫繁育研究基地。"),
])
def test_chat_model_routes_and_replies_without_planning(chat_client, message, intent, reply):
    client, planner, app = chat_client
    classify = AsyncMock(return_value=SimpleNamespace(intent=intent))
    respond = AsyncMock(return_value=SimpleNamespace(content=reply))
    model = Mock(ainvoke=respond)
    model.with_structured_output.return_value.ainvoke = classify
    app.dependency_overrides[get_trip_chat_agent] = lambda: TripChatAgent(model)

    result = _post(
        client, message=message, session_id=str(uuid4()),
        previous_draft={"destination": "成都"}, last_question="计划玩几天？",
    )

    assert result["intent"] == intent and result["reply"] == reply
    classify.assert_awaited_once()
    respond.assert_awaited_once()
    context = json.loads(classify.await_args.args[0][-1][1])
    assert "session_id" not in context
    assert "session_id" not in json.loads(respond.await_args.args[0][-1][1])
    assert context["last_question"] == "计划玩几天？" and context["previous_draft"]["destination"] == "成都"
    assert result["last_question"] == "计划玩几天？" and result["itinerary"] is None
    planner.assert_not_awaited()
