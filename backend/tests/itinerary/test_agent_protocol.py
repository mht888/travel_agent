import asyncio
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import ToolMessage

from backend.graph import itinerary_workflow
from backend.graph.agent_dispatch import dispatch_agent
from backend.graph.agent_tool_feedback import tool_issues
from backend.graph.restaurant_workflow import RestaurantSearchOutcome
from backend.graph.selection_workflow import SelectionOutcome
from backend.schemas.agent_protocol import AgentReceipt, HotelRequest, HotelResult
from backend.schemas.attraction import Attraction
from backend.schemas.common import DataStatus, GeoPoint, Provenance, TransportMode
from backend.schemas.ranking import AttractionRanking, RankingItem
from backend.schemas.restaurant import Restaurant
from backend.schemas.route import RouteMatrix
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
    monkeypatch, caplog, request_times_out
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
    caplog.set_level("INFO", logger=itinerary_workflow.logger.name)
    data = AsyncMock()
    data.forecast.return_value = None
    graph = itinerary_workflow.build_itinerary_workflow(data)

    result = asyncio.run(graph.ainvoke({
        "run_id": "trip-1",
        "requirements": TripRequirements(
            destination="成都", duration_days=1, start_date=date(2026, 12, 1),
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
    assert f"request_id={receipt.request_id} attempt=1 agent=restaurant" in caplog.text
    if request_times_out:
        assert f"request_id={receipt.request_id} attempt=2 agent=restaurant" in caplog.text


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
    monkeypatch.setattr(itinerary_workflow, "enrich_itinerary_tickets", AsyncMock())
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
        "requirements": TripRequirements(destination="成都", duration_days=1),
    }))

    assert result["hotels"].status == "failed"
    assert result["hotels"].issues[0].code == "invalid_receipt"
    itinerary = result["itinerary"]
    assert itinerary.days[0].items[0].attraction_id == attraction.id
    assert itinerary.hotels == []
    assert any("回执与发出的请求不匹配" in warning for warning in itinerary.warnings)
