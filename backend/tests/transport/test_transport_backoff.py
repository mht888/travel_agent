import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from backend.agents import transport_quote_agent
from backend.graph.itinerary.autonomous_itinerary import ItinerarySession
from backend.graph.itinerary.itinerary_workflow import _teammate_roles
from backend.graph.itinerary.teammate_runtime import TeammateRuntime
from backend.schemas.agent_protocol import AssignmentInputs, FlightTicketRequest
from backend.schemas.transport_quote import FlightQuery, TrainQuery
from backend.schemas.trip import TripRequirements
from backend.services.conversation import conversation_store
from backend.services.conversation.conversation_store import ConversationStore, ItineraryRunArchive
from backend.tools.transport import flight_web_tools, train_web_tools


def test_train_backoff_notifies_lead_and_keeps_original_link_after_three_visits(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, "CONVERSATIONS_ROOT", tmp_path)
    store = ConversationStore(uuid4())
    trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
    archive = ItineraryRunArchive(store, "turn-1", "transport-1", trip)
    state_path = store.directory / "state.json"
    train = TrainQuery(origin="深圳", destination="成都", departure="2026-12-10")
    search = AsyncMock(side_effect=[
        {"status": "blocked", "http_status": 429, "retry_after": "17", "source_url": "https://example.test/retry"},
        {"status": "load_error", "http_status": 503, "source_url": "https://example.test/error"},
        {"status": "load_error", "http_status": 503, "source_url": "https://example.test/error"},
    ])
    monkeypatch.setattr(train_web_tools, "search_trains_web", SimpleNamespace(ainvoke=search))
    delays = []

    async def run():
        proceed = asyncio.Event()
        retry_started = asyncio.Event()

        async def sleep(delay):
            delays.append(delay)
            retry_started.set()
            await proceed.wait()

        monkeypatch.setattr(transport_quote_agent, "asyncio", SimpleNamespace(sleep=sleep))
        async with TeammateRuntime("transport-1", _teammate_roles()) as team:
            session = ItinerarySession(trip, None, team, archive)
            job = session.dispatch("train_ticket", AssignmentInputs(train_query=train), "")
            request_id = job["request_id"]
            assert json.loads(state_path.read_text(encoding="utf-8"))["jobs"][request_id]["status"] == "pending"
            await asyncio.wait_for(retry_started.wait(), timeout=2)
            saved_job = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][request_id]
            assert saved_job["status"] == "retry_scheduled" and saved_job["retry_at"]
            [progress] = (await session.wait([request_id], 2))["results"]
            assert progress["status"] == "retry_scheduled"
            assert progress["attempt"] == 1 and progress["reason"] == "http_429"
            assert progress["retry_at"]
            reused = session.dispatch(None, None, "再查一次", teammate_id=job["teammate_id"])
            assert reused["request_id"] == request_id and reused["status"] == "existing"
            proceed.set()
            await asyncio.wait_for(session.jobs[request_id].reply, timeout=2)
            [finished] = (await session.wait([request_id], 0))["results"]
            [manual] = session.transport_quotes([])
            assert finished["status"] == "failed"
            assert finished["quote"]["manual_lookup"]
            assert manual.attempts == 3 and manual.manual_lookup
            assert manual.source_url == train_web_tools.build_train_search_url(train)
            saved_job = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][request_id]
            assert saved_job["status"] == "failed" and saved_job["receipt"]["transport_quote"]["attempts"] == 3

    asyncio.run(run())
    assert search.await_count == 3
    assert delays == [17, 10]


def test_flight_backoff_recovers_from_temporary_error(monkeypatch):
    query = FlightQuery(origin="SZX", destination="TFU", departure="2026-12-10")
    search = AsyncMock(side_effect=[
        flight_web_tools.FlightSearchResult(status="unavailable", page_http_status=503),
        flight_web_tools.FlightSearchResult(status="ok", excerpts=["国泰 CX123 08:00–11:00 HK$800"]),
    ])
    sleep = AsyncMock()
    monkeypatch.setattr(flight_web_tools, "run_flight_search", search)
    monkeypatch.setattr(transport_quote_agent, "asyncio", SimpleNamespace(sleep=sleep))

    receipt = asyncio.run(transport_quote_agent.request_flight_ticket(
        FlightTicketRequest(run_id="transport-2", city="成都", query=query),
    ))

    sleep.assert_awaited_once_with(5)
    assert search.await_count == 2
    assert receipt.data.quote.attempts == 2 and receipt.data.quote.options[0].amount == 800


def test_flight_bot_notice_returns_original_link_without_retry(monkeypatch):
    query = FlightQuery(origin="SZX", destination="TFU", departure="2026-12-10")
    search = AsyncMock(return_value=flight_web_tools.FlightSearchResult(
        status="blocked", page_http_status=200, error_code="access_restricted",
        source_url="https://www.kayak.com.hk/help/bots.html",
    ))
    sleep = AsyncMock()
    monkeypatch.setattr(flight_web_tools, "run_flight_search", search)
    monkeypatch.setattr(transport_quote_agent, "asyncio", SimpleNamespace(sleep=sleep))

    receipt = asyncio.run(transport_quote_agent.request_flight_ticket(
        FlightTicketRequest(run_id="transport-3", city="成都", query=query),
    ))

    sleep.assert_not_awaited()
    search.assert_awaited_once_with(query, headless=True)
    assert receipt.transport_quote.attempts == 1
    assert receipt.transport_quote.manual_lookup
    assert receipt.transport_quote.source_url == flight_web_tools.build_search_url(query)
