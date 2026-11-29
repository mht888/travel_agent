import asyncio
import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import ToolMessage

from backend.graph.itinerary import itinerary_coordinator, itinerary_workflow
from backend.graph.itinerary.agent_dispatch import dispatch_agent
from backend.graph.agent_tool_feedback import tool_issues
from backend.graph.hotel_workflow import HotelSearchOutcome
from backend.graph.restaurant_workflow import RestaurantSearchOutcome
from backend.graph.selection_workflow import SelectionOutcome
from backend.graph.itinerary.teammate_runtime import TeammateRole, TeammateRuntime
from backend.schemas.agent_protocol import AgentReceipt, HotelRequest, HotelResult
from backend.schemas.attraction import Attraction
from backend.schemas.common import DataStatus, GeoPoint, Money, Provenance, TransportMode
from backend.schemas.ranking import AttractionRanking, RankingItem
from backend.schemas.restaurant import Restaurant
from backend.schemas.route import RouteMatrix
from backend.schemas.ticket import AttractionTicket
from backend.schemas.trip import TripRequirements


@pytest.mark.parametrize(
    "changes",
    [
        {"request_id": "other-request"},
        {"agent": "restaurant"},
        {"data": {"restaurants": []}},
    ],
)
def test_dispatch_rejects_mismatched_hotel_receipt(changes):
    request = HotelRequest(run_id="trip-1", city="成都", anchors=[])
    invoke = AsyncMock(return_value={
        "run_id": request.run_id,
        "request_id": request.request_id,
        "agent": request.agent,
        "attempt": request.attempt,
        "status": "empty",
        "data": {"hotels": []},
    } | changes)

    receipt = asyncio.run(dispatch_agent(request, AgentReceipt[HotelResult], invoke))

    assert receipt.status == "failed"
    assert receipt.data is None
    assert receipt.request_id == request.request_id
    assert receipt.issues[0].code == "invalid_receipt"
    invoke.assert_awaited_once_with(request)


@pytest.mark.parametrize("request_times_out", [False, True])
def test_workflow_keeps_partial_selection_and_retries_only_restaurants(
    monkeypatch, tmp_path, request_times_out
):
    ranking = AttractionRanking(items=[RankingItem(id="poi-1", name="武侯祠", score=0.9)])
    attraction_runner = AsyncMock(return_value=SelectionOutcome(
        ranking=ranking, summary="只有排名", source="agent",
    ))
    empty_search = RestaurantSearchOutcome(
        restaurants=[], summary="未查到餐厅", source="agent", confirmed_empty=True,
    )
    restaurant = Restaurant(
        id="food-1", name="成都餐馆", city="成都",
        location=GeoPoint(lat=30.65, lng=104.07),
        provenance=Provenance(source="test", status=DataStatus.MOCK),
    )
    successful_search = RestaurantSearchOutcome(
        restaurants=[restaurant], summary="找到餐厅", source="agent",
    )
    issues = tool_issues([ToolMessage(
        content='{"ok":false,"error_code":"mcp_unavailable","message":"连接超时","retryable":true}',
        name="gaode_mcp",
        tool_call_id="tool-1",
    )])
    temporary_failure = RestaurantSearchOutcome(
        restaurants=[], summary="餐厅工具超时", source="agent", issues=issues,
    )
    restaurant_runner = AsyncMock(
        side_effect=[temporary_failure, successful_search] if request_times_out else [empty_search]
    )
    hotel_runner = AsyncMock()
    monkeypatch.setattr(itinerary_workflow, "run_attraction_selection", attraction_runner)
    monkeypatch.setattr(itinerary_workflow, "run_restaurant_search", restaurant_runner)
    monkeypatch.setattr(itinerary_workflow, "run_hotel_search", hotel_runner)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    data = AsyncMock()
    data.forecast.return_value = None
    graph = itinerary_workflow.build_itinerary_workflow(data)

    result = asyncio.run(graph.ainvoke({
        "run_id": "trip-1",
        "requirements": TripRequirements(
            destination="成都", origin="深圳", duration_days=1, start_date=date(2026, 12, 1),
        ),
    }))

    attraction_runner.assert_awaited_once()
    data.forecast.assert_awaited_once()
    data.matrix.assert_not_awaited()
    hotel_runner.assert_not_awaited()
    assert result["selection"].status == "partial"
    assert result["selection"].data.ranking == ranking
    assert result["hotels"].status == "skipped"
    assert any("无法排程" in warning for warning in result["itinerary"].warnings)
    receipt = result["restaurants"]
    assert receipt.status == ("success" if request_times_out else "empty")
    assert receipt.data.restaurants == ([restaurant] if request_times_out else [])
    assert receipt.attempt == (2 if request_times_out else 1)
    assert restaurant_runner.await_count == receipt.attempt
    raw = (tmp_path / "logs" / "service" / "events.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in raw.splitlines()]
    attempts = [
        event["attempt"] for event in events
        if event["event"] == "agent.dispatch.started"
        and event["agent"] == "restaurant" and event["agent_request_id"] == receipt.request_id
    ]
    assert attempts == list(range(1, receipt.attempt + 1))


def test_workflow_keeps_itinerary_when_hotel_receipt_has_wrong_id(monkeypatch):
    attraction = Attraction(
        id="poi-1", name="武侯祠", city="成都",
        location=GeoPoint(lat=30.65, lng=104.05),
        estimated_duration_minutes=60,
        provenance=Provenance(source="test", status=DataStatus.MOCK),
    )
    monkeypatch.setattr(itinerary_workflow, "run_attraction_selection", AsyncMock(
        return_value=SelectionOutcome(
            ranking=None, summary="找到景点", source="agent", attractions=[attraction],
        )
    ))
    monkeypatch.setattr(itinerary_workflow, "run_restaurant_search", AsyncMock(
        return_value=RestaurantSearchOutcome(
            restaurants=[], summary="未查到餐厅", source="agent", confirmed_empty=True,
        )
    ))

    async def mismatched_hotel(request, runner):
        assert request.anchors[0].attraction_id == attraction.id
        return AgentReceipt[HotelResult](
            run_id=request.run_id, request_id="other-request", attempt=request.attempt,
            agent=request.agent, status="empty", data=HotelResult(hotels=[]),
        )

    monkeypatch.setattr(itinerary_workflow, "request_hotels", mismatched_hotel)
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    monkeypatch.setattr(itinerary_workflow, "add_breakfast_and_dinner", AsyncMock())
    monkeypatch.setattr(itinerary_workflow, "lookup_itinerary_tickets", AsyncMock(return_value={}))
    monkeypatch.setattr(
        itinerary_workflow, "BudgetService",
        lambda: SimpleNamespace(estimate=lambda *_: SimpleNamespace(breakdown=None, warnings=[])),
    )
    data = AsyncMock()
    data.matrix.return_value = RouteMatrix(
        city="成都", mode=TransportMode.WALK, attraction_ids=[attraction.id],
    )
    graph = itinerary_workflow.build_itinerary_workflow(data)

    result = asyncio.run(graph.ainvoke({
        "run_id": "trip-1",
        "requirements": TripRequirements(destination="成都", origin="深圳", duration_days=1),
    }))

    assert result["hotels"].status == "failed"
    assert result["hotels"].issues[0].code == "invalid_receipt"
    itinerary = result["itinerary"]
    assert itinerary.days[0].items[0].attraction_id == attraction.id
    assert itinerary.hotels == []
    assert any("回执与发出的请求不匹配" in warning for warning in itinerary.warnings)


def test_workflow_dispatches_five_roles_and_reuses_teammate_for_follow_up(monkeypatch, tmp_path):
    attraction = Attraction(
        id="poi-1", name="武侯祠", city="成都", location=GeoPoint(lat=30.65, lng=104.05),
        estimated_duration_minutes=60, provenance=Provenance(source="test", status=DataStatus.MOCK),
    )
    attraction_tasks = []

    async def select(*args, notes, **kwargs):
        attraction_tasks.append(asyncio.current_task())
        if len(attraction_tasks) == 2:
            assert "补查亲子景点" in notes and "武侯祠" in notes
        return SelectionOutcome(ranking=None, summary="找到景点", source="agent", attractions=[attraction])

    async def review(messages):
        role = json.loads(messages[-1][1])["role"]
        if role == "attraction":
            return itinerary_coordinator._Review(action="send_message", instruction="补查亲子景点")
        return itinerary_coordinator._Review(action="accept")

    def structured_output(schema, **kwargs):
        if schema is itinerary_coordinator._DispatchPlan:
            return SimpleNamespace(ainvoke=AsyncMock(return_value=schema()))
        return SimpleNamespace(ainvoke=review)

    monkeypatch.setattr(itinerary_coordinator, "ChatOpenAI", lambda **kwargs: SimpleNamespace(
        with_structured_output=structured_output,
    ))
    init_coordinator = itinerary_coordinator.ItineraryCoordinator.__init__
    settings = SimpleNamespace(openai_api_key="mock", openai_base_url=None, model_for=lambda _: "mock", openai_timeout_seconds=1)
    monkeypatch.setattr(itinerary_coordinator.ItineraryCoordinator, "__init__", lambda self, team, _: init_coordinator(self, team, settings))
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    monkeypatch.setattr(itinerary_workflow, "run_attraction_selection", select)
    monkeypatch.setattr(itinerary_workflow, "run_restaurant_search", AsyncMock(return_value=RestaurantSearchOutcome(
        restaurants=[], summary="未查到餐厅", source="agent", confirmed_empty=True,
    )))
    monkeypatch.setattr(itinerary_workflow, "run_hotel_search", AsyncMock(return_value=HotelSearchOutcome(
        hotels=[], summary="未查到酒店", source="agent", confirmed_empty=True,
    )))
    monkeypatch.setattr(itinerary_workflow, "add_breakfast_and_dinner", AsyncMock())

    async def lookup(visits, **kwargs):
        assert len(visits) == 1 and visits[0].name == attraction.name
        return {visits[0].visit_id: AttractionTicket(adult_price=Money(amount=50, currency="CNY"))}

    def estimate(_trip, itinerary):
        assert itinerary.days[0].items[0].cost.amount == 50
        return SimpleNamespace(breakdown=None, warnings=[])

    monkeypatch.setattr(itinerary_workflow, "lookup_itinerary_tickets", lookup)
    monkeypatch.setattr(itinerary_workflow, "BudgetService", lambda: SimpleNamespace(estimate=estimate))
    data = AsyncMock()
    data.matrix.return_value = RouteMatrix(city="成都", mode=TransportMode.WALK, attraction_ids=[attraction.id])
    graph = itinerary_workflow.build_itinerary_workflow(data)

    async def run():
        state = {"run_id": "trip-team", "requirements": TripRequirements(destination="成都", origin="深圳", duration_days=1, notes="亲子游")}
        return [update async for update in graph.astream(state, stream_mode="values")][-1]

    result = asyncio.run(run())
    assert len(attraction_tasks) == 2 and attraction_tasks[0] is attraction_tasks[1]
    assert attraction_tasks[0].done()
    assert result["planner_receipt"].status == "success"
    assert result["ticket_receipt"].status == "success"
    raw = (tmp_path / "logs" / "service" / "events.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line)["event"] for line in raw.splitlines()]
    assert events.count("agent.spawned") == events.count("agent.shutdown.completed") == 5
    assert events.count("agent.follow_up.started") == 1


def test_cancelling_itinerary_stops_in_flight_teammate():
    async def run():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def handle(request):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async def itinerary():
            roles = {"hotel": TeammateRole(AgentReceipt[HotelResult], handle)}
            async with TeammateRuntime("trip-cancel", roles) as team:
                await team.spawn_teammate(HotelRequest(run_id="trip-cancel", city="成都", anchors=[]))

        task = asyncio.create_task(itinerary())
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    asyncio.run(run())
