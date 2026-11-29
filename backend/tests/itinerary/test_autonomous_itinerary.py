import asyncio
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage, messages_from_dict
from langchain_core.tools import ToolException

from backend.config import Settings
from backend.graph.itinerary import autonomous_itinerary, itinerary_workflow
from backend.graph.selection_workflow import SelectionOutcome
from backend.schemas.agent_protocol import AssignmentInputs
from backend.schemas.attraction import Attraction
from backend.schemas.common import GeoPoint, Provenance, TransportMode
from backend.schemas.itinerary import Itinerary, ItineraryDay, ItineraryItem
from backend.schemas.route import RouteMatrix
from backend.schemas.trip import TripRequirements
from backend.services.conversation import conversation_store, travel_memory
from backend.services.conversation.conversation_store import ContextStorageError, ConversationStore, ItineraryRunArchive
from backend.tools.itinerary_lead_tools import build_itinerary_lead_tools
from backend.tools.transport import flight_web_tools, train_web_tools


def test_restaurant_dispatch_accepts_structured_requirements_only():
    async def exercise():
        requests = []

        def enqueue(request):
            requests.append(request)
            return asyncio.get_running_loop().create_future()

        team = SimpleNamespace(
            run_id="test-run",
            start_assignment=lambda request: ("restaurant-1", enqueue(request)),
            enqueue_assignment=enqueue,
        )
        trip = TripRequirements(destination="成都", origin="深圳", duration_days=1, notes="不吃辣")
        session = autonomous_itinerary.ItinerarySession(trip, data=None, team=team)
        tools = {tool.name: tool for tool in build_itinerary_lead_tools(session)}
        instruction = "以武侯祠为中心查询周边餐厅"

        error = await tools["spawn_teammate"].ainvoke({"role": "restaurant", "instruction": instruction})
        assert json.loads(error)["error_code"] == "action_unavailable"
        assert requests == []

        result = await tools["spawn_teammate"].ainvoke({"role": "restaurant"})
        assert requests[0].city == "成都"
        assert requests[0].notes == "不吃辣"
        assert requests[0].follow_up is None

        teammate = {"teammate_id": result["teammate_id"]}
        error = await tools["send_message"].ainvoke({**teammate, "instruction": instruction})
        assert json.loads(error)["error_code"] == "action_unavailable"
        assert len(requests) == 1

        await tools["send_message"].ainvoke({
            **teammate,
            "inputs": {"restaurant": {"meals": ["早餐"], "candidate_count": 2}},
        })
        assert requests[1].notes == "不吃辣"
        assert requests[1].follow_up == "需要覆盖的餐别：早餐\n候选门店目标：2 家"

    asyncio.run(exercise())


@pytest.mark.parametrize("memory_fails", [False, True])
def test_primary_agent_dispatches_freely_and_submits_without_workflow(monkeypatch, tmp_path, memory_fails):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    conversation = ConversationStore(uuid4())
    state_path = conversation.directory / "state.json"
    context_path = conversation.directory / "context.jsonl"
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1, notes="自行安排餐食和住宿")
    attraction = Attraction(
        id="poi-1", name="武侯祠", city="成都", location=GeoPoint(lat=30.65, lng=104.05),
        estimated_duration_minutes=60, provenance=Provenance(source="test"),
    )
    memory_path = tmp_path / "profile" / "preferences.json"
    memory_path.parent.mkdir()
    memory_path.write_text(json.dumps({"travel_style": "轻松"}), encoding="utf-8")
    monkeypatch.setenv("TRAVEL_MEMORY_ENABLED", "true")
    monkeypatch.setenv("TRAVEL_MEMORY_PATH", str(memory_path))
    settings = Settings(openai_api_key="test-key", openai_model="test-model", _env_file=None)
    conversation.append("user_message", {"message": "以后带父母出游，每天最多排两个景点"}, turn_id="earlier")
    conversation.append("user_message", {"message": "这次去成都玩一天"}, turn_id="turn-1")
    compiled_workflow = AsyncMock()
    monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", compiled_workflow)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: settings)
    monkeypatch.setattr(autonomous_itinerary, "MAX_SECONDS", 5)
    monkeypatch.setattr(
        autonomous_itinerary, "_teammate_roles",
        lambda: itinerary_workflow._teammate_roles(allow_model_planner=False),
    )
    attraction_tasks = []
    allow_first_result = asyncio.Event()

    async def select(*args, notes, **kwargs):
        attraction_tasks.append(asyncio.current_task())
        if len(attraction_tasks) == 1:
            await allow_first_result.wait()
        if len(attraction_tasks) == 2:
            assert "室内备选" in notes and "武侯祠" in notes
        return SelectionOutcome(ranking=None, summary="找到景点", source="agent", attractions=[attraction])

    monkeypatch.setattr(itinerary_workflow, "run_attraction_selection", select)
    train_query = {"destination": "成都", "departure": "2026-12-10"}
    train_search = AsyncMock(return_value={
        "status": "ok", "source_url": "https://touch.train.qunar.com/results",
        "visible_text": "07:55\n深圳北\nG100\n16:27\n成都东\n¥ 600 起",
    })
    flight_search = AsyncMock(return_value=flight_web_tools.FlightSearchResult(
        status="ok", source_url="https://www.kayak.com.hk/flights/test", excerpts=["国泰 CX123 08:00–11:00 HK$800"],
    ))
    monkeypatch.setattr(train_web_tools, "search_trains_web", SimpleNamespace(ainvoke=train_search))
    monkeypatch.setattr(flight_web_tools, "run_flight_search", flight_search)
    data = AsyncMock()
    data.matrix.return_value = RouteMatrix(city="成都", mode=TransportMode.WALK, attraction_ids=[attraction.id])
    monkeypatch.setattr(itinerary_workflow, "_trip_data", lambda _: data)
    monkeypatch.setattr(
        itinerary_workflow, "BudgetService",
        lambda: SimpleNamespace(estimate=lambda *args: SimpleNamespace(breakdown=None, warnings=[])),
    )
    selections = []

    def call(tool, **args):
        return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": f"call-{len(selections)}-{tool}"}])

    async def respond(messages):
        events = [json.loads(line) for line in context_path.read_text(encoding="utf-8").splitlines()]
        originals = messages_from_dict([
            event["payload"] for event in events if event["type"] == "agent_message" and "agent" not in event
        ])
        assert messages[:2] == originals[:2]
        visible_tools = [message for message in messages if isinstance(message, ToolMessage)]
        original_tools = [message for message in originals if isinstance(message, ToolMessage)]
        assert [message.tool_call_id for message in visible_tools] == [
            message.tool_call_id for message in original_tools
        ]
        assert visible_tools[-3:] == original_tools[-3:]
        outputs = [json.loads(message.content) for message in original_tools]
        if not outputs:
            assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "running"
            # 接口只检查这一项所需的数据，并把可修正错误交回模型。
            return call("spawn_teammate", role="planner")
        if len(outputs) == 1:
            assert outputs[0]["error_code"] == "action_unavailable"
            return call("spawn_teammate", role="attraction")
        if len(outputs) == 2:
            selections.append(outputs[1]["request_id"])
            assert outputs[1]["status"] == "pending"
            allow_first_result.set()
            return call("wait_for_results", request_ids=selections[:])
        if len(outputs) == 3:
            assert outputs[-1]["results"][0]["status"] == "success"
            return call("send_message", teammate_id=outputs[1]["teammate_id"], instruction="补查室内备选")
        if len(outputs) == 4:
            assert outputs[-1]["teammate_id"] == outputs[1]["teammate_id"]
            selections.append(outputs[-1]["request_id"])
            return call("wait_for_results", request_ids=[selections[-1]])
        if len(outputs) == 5:
            return call("build_route_matrix", selection_request_id=selections[-1])
        if len(outputs) == 6:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            assert state["routes"][outputs[-1]["matrix_id"]]["matrix"]["attraction_ids"] == [attraction.id]
            assert state["jobs"][selections[-1]]["receipt"]["data"]["attractions"][0]["location"] == {
                "lat": 30.65, "lng": 104.05,
            }
            return call("spawn_teammate", role="planner", inputs={"matrix_id": outputs[-1]["matrix_id"]})
        if len(outputs) == 7:
            return call("wait_for_results", request_ids=[outputs[-1]["request_id"]])
        if len(outputs) == 8:
            return call("assemble_itinerary", planner_request_id=outputs[6]["request_id"], include_meals=False)
        if len(outputs) == 9:
            return AIMessage(content="", tool_calls=[
                {"name": "spawn_teammate", "id": "call-train", "args": {
                    "role": "train_ticket", "inputs": {"train_query": train_query},
                }},
                {"name": "spawn_teammate", "id": "call-flight", "args": {
                    "role": "flight_ticket", "inputs": {"flight_query": {
                        "origin": "SZX", "destination": "TFU", "departure": "2026-12-10", "adults": 2,
                    }},
                }},
            ])
        if len(outputs) == 11:
            return call("wait_for_results", request_ids=[outputs[9]["request_id"], outputs[10]["request_id"]])
        assert [row["quote"]["mode"] for row in outputs[-1]["results"]] == ["train", "flight"]
        if len(outputs) < 21:
            return AIMessage(content="", tool_calls=[{
                "name": "wait_for_results",
                "args": {"request_ids": [outputs[9]["request_id"], outputs[10]["request_id"]]},
                "id": f"poll-{len(outputs)}",
            }])
        return call("submit_itinerary", draft_id=outputs[8]["draft_id"])

    def bind(tools):
        assert {tool.name for tool in tools} >= {"spawn_teammate", "send_message", "wait_for_results", "submit_itinerary"}
        return SimpleNamespace(ainvoke=respond)

    async def extract_preferences(messages):
        assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "completed"
        payload = json.loads(messages[-1][1])
        assert payload["existing_preferences"] == {"travel_style": "轻松"}
        assert [turn["message"] for turn in payload["user_turns"]] == [
            "以后带父母出游，每天最多排两个景点", "这次去成都玩一天",
        ]
        if memory_fails:
            raise TimeoutError
        return travel_memory._MemoryChanges.model_validate({"changes": [
            {"op": "upsert", "key": "family_pace", "value": "带父母出游，每天最多两个景点",
             "evidence": "以后带父母出游，每天最多排两个景点"},
            {"op": "upsert", "key": "unsupported", "value": "每天参观博物馆", "evidence": "我喜欢博物馆"},
        ]})

    extract = AsyncMock(side_effect=extract_preferences)
    model = SimpleNamespace(bind_tools=bind, with_structured_output=lambda *args, **kwargs: SimpleNamespace(ainvoke=extract))
    monkeypatch.setattr(autonomous_itinerary, "ChatOpenAI", lambda **kwargs: model)
    itinerary = asyncio.run(itinerary_workflow.run_itinerary(trip, conversation=conversation, turn_id="turn-1"))

    compiled_workflow.assert_not_awaited()
    extract.assert_awaited_once()
    memory = json.loads(memory_path.read_text(encoding="utf-8"))
    expected_preferences = {"travel_style": "轻松"}
    if not memory_fails:
        expected_preferences["family_pace"] = "带父母出游，每天最多两个景点"
    assert memory["preferences"] == expected_preferences
    run_id = json.loads(state_path.read_text(encoding="utf-8"))["run_id"]
    saved = conversation_store.ITINERARIES_ROOT / str(conversation.session_id) / f"{run_id}.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == itinerary.model_dump(mode="json")
    assert memory["planned_trips"] == {run_id: {"city": "成都", "attractions": ["武侯祠"]}}
    assert len(attraction_tasks) == 2 and attraction_tasks[0] is attraction_tasks[1] and attraction_tasks[0].done()
    assert itinerary.days[0].items[0].attraction_id == attraction.id
    assert itinerary.hotels == []
    train_search.assert_awaited_once_with({"query": {**train_query, "origin": "深圳"}})
    flight_search.assert_awaited_once_with(flight_web_tools.FlightQuery(
        origin="SZX", destination="TFU", departure=date(2026, 12, 10), adults=2,
    ), headless=True)
    train_quote, flight_quote = itinerary.transport_quotes
    assert train_quote.options[0].amount == Decimal("600")
    assert train_quote.options[0].price_type == "from"
    assert flight_quote.options[0].amount == Decimal("800")
    assert flight_quote.options[0].currency == "HKD"
    assert "visible_text" not in train_quote.model_dump()
    assert "excerpts" not in flight_quote.model_dump()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["trip"]["origin"] == "深圳"
    assert state["submitted"] == itinerary.model_dump(mode="json")
    [draft] = state["drafts"].values()
    assert draft["itinerary"]["days"][0]["items"][0]["attraction_id"] == attraction.id
    events = [
        event for line in context_path.read_text(encoding="utf-8").splitlines()
        if (event := json.loads(line))["type"] == "agent_message"
    ]
    assert all(event["run_id"] == state["run_id"] and event["turn_id"] == "turn-1" for event in events)
    messages = messages_from_dict([event["payload"] for event in events])
    assert json.loads(messages[1].content)["destination"] == "成都"
    assert messages[-1].tool_call_id == messages[-2].tool_calls[0]["id"]
    assert json.loads(messages[-1].content)["status"] == "submitted"


def test_flight_assignment_uses_trip_origin_or_explicit_airport():
    trip = TripRequirements(destination="大阪", origin="香港", duration_days=3)
    session = autonomous_itinerary.ItinerarySession(trip, None, SimpleNamespace(run_id="run-1"))
    route = {"destination": "KIX", "departure": "2026-12-10"}

    request, _ = session._assignment("flight_ticket", AssignmentInputs(flight_query=route))
    assert request.query.origin == "香港"
    request, _ = session._assignment("flight_ticket", AssignmentInputs(flight_query={**route, "origin": "SZX"}))
    assert request.query.origin == "SZX"

    session.trip = trip.model_copy(update={"origin": "成都"})
    with pytest.raises(ToolException, match="出发机场"):
        session._assignment("flight_ticket", AssignmentInputs(flight_query=route))


def test_old_run_updates_cannot_replace_latest_run(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    conversation = ConversationStore(uuid4())
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
    first = ItineraryRunArchive(conversation, "turn-1", "run-1", trip)
    second = ItineraryRunArchive(conversation, "turn-2", "run-2", trip)

    first.update(status="cancelled")
    path = conversation.directory / "state.json"
    assert json.loads(path.read_text(encoding="utf-8"))["run_id"] == "run-2"

    second.update(status="completed")
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "completed"


def test_context_write_error_does_not_run_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    conversation = ConversationStore(uuid4())
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: Settings(openai_api_key="test-key", openai_model="test-model", _env_file=None))
    monkeypatch.setattr(itinerary_workflow, "_trip_data", lambda _: None)
    monkeypatch.setattr(autonomous_itinerary, "ChatOpenAI", lambda **_: SimpleNamespace(bind_tools=lambda _: None))
    fallback = AsyncMock()
    monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", fallback)
    (conversation.directory / "context.jsonl").mkdir(parents=True)

    with pytest.raises(ContextStorageError):
        asyncio.run(itinerary_workflow.run_itinerary(trip, conversation=conversation))

    fallback.assert_not_awaited()
    state = json.loads((conversation.directory / "state.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed" and state["error"] == "ContextStorageError"


@pytest.mark.parametrize("case", ["no_model", "no_model_success", "not_submitted", "timeout"])
def test_unavailable_primary_runs_workflow_fallback(monkeypatch, tmp_path, case):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    conversation = ConversationStore(uuid4())
    state_path = conversation.directory / "state.json"
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
    no_model = case.startswith("no_model")
    memory_path = tmp_path / "memory.json"
    settings = Settings(
        openai_api_key=None if no_model else "test-key",
        travel_memory_enabled=True, travel_memory_path=memory_path, _env_file=None,
    )
    primary = AsyncMock(return_value=None, side_effect=TimeoutError if case == "timeout" else None)
    async def fallback_result(requirements, *, run_id):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state["status"] == "fallback_running" and state["run_id"] == run_id
        days = []
        if case == "no_model_success":
            days = [ItineraryDay(day_index=1, items=[
                ItineraryItem(seq=1, type="attraction", name="武侯祠", start_time="09:00", end_time="10:00"),
                ItineraryItem(seq=2, type="restaurant", name="午饭", start_time="11:00", end_time="12:00"),
                ItineraryItem(seq=3, type="attraction", name="武侯祠", start_time="13:00", end_time="14:00"),
            ])]
        return Itinerary(trip=requirements, days=days, warnings=["兜底结果"])

    fallback = AsyncMock(side_effect=fallback_result)
    monkeypatch.setattr(autonomous_itinerary, "run_autonomous_itinerary", primary)
    monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", fallback)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: settings)

    result = asyncio.run(itinerary_workflow.run_itinerary(trip, conversation=conversation, turn_id="turn-1"))

    assert result.warnings == ["兜底结果"]
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if case == "no_model_success":
        assert state["status"] == "completed"
        assert json.loads(memory_path.read_text(encoding="utf-8"))["planned_trips"] == {
            state["run_id"]: {"city": "成都", "attractions": ["武侯祠"]},
        }
    else:
        assert state["status"] == "failed"
        assert not memory_path.exists()
    assert fallback.await_args.args == (trip,)
    if case == "no_model_success":
        output_dir = conversation_store.ITINERARIES_ROOT / str(conversation.session_id)
        first_file = output_dir / f"{state['run_id']}.json"
        assert json.loads(first_file.read_text(encoding="utf-8")) == result.model_dump(mode="json")
        asyncio.run(itinerary_workflow.run_itinerary(trip, conversation=conversation, turn_id="turn-2"))
        assert len(list(output_dir.glob("*.json"))) == 2
        assert first_file.exists()
    if no_model:
        primary.assert_not_awaited()
    else:
        assert primary.await_args.args[2] == fallback.await_args.kwargs["run_id"]


def test_real_primary_timeout_closes_teammates_and_keeps_manual_link(monkeypatch):
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
    settings = Settings(openai_api_key="test-key", openai_model="test-model", _env_file=None)
    started = asyncio.Event()
    stopped = asyncio.Event()
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: settings)
    monkeypatch.setattr(autonomous_itinerary, "MAX_SECONDS", 0.5)

    train_query = {"origin": "深圳", "destination": "成都", "departure": "2026-12-10"}

    async def search_train(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    async def respond(messages):
        if len(messages) == 2:
            return AIMessage(content="", tool_calls=[{
                "name": "spawn_teammate", "id": "call-train", "args": {
                    "role": "train_ticket", "inputs": {"train_query": train_query},
                },
            }])
        await started.wait()
        await asyncio.Future()

    async def fallback(requirements, *, run_id):
        assert stopped.is_set()
        return Itinerary(trip=requirements, warnings=["兜底接管"])

    monkeypatch.setattr(train_web_tools, "search_trains_web", SimpleNamespace(ainvoke=search_train))
    monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", fallback)
    monkeypatch.setattr(autonomous_itinerary, "ChatOpenAI", lambda **kwargs: SimpleNamespace(
        bind_tools=lambda _: SimpleNamespace(ainvoke=respond),
    ))

    itinerary = asyncio.run(itinerary_workflow.run_itinerary(trip))
    assert itinerary.warnings == ["兜底接管"]
    [manual] = itinerary.transport_quotes
    assert manual.manual_lookup and manual.attempts == 1
    assert manual.source_url == train_web_tools.build_train_search_url(train_web_tools.TrainQuery(**train_query))
