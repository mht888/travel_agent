import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal

import httpx
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from backend.config import ModelPrices, Settings
from backend.graph.itinerary import autonomous_itinerary, itinerary_workflow
from backend.graph.itinerary.agent_dispatch import make_receipt
from backend.graph.itinerary.teammate_runtime import TeammateRole, TeammateRuntime
from backend.schemas.agent_protocol import AgentIssue, AgentReceipt, AttractionResult
from backend.schemas.itinerary import Itinerary, ItineraryDay
from backend.schemas.trip import TripRequirements
from backend.services.observability import usage
from backend.services.observability.model_usage import model_usage_options
from backend.services.observability.usage import UsageCollector, active_usage, count_external_request, usage_scope


def test_usage_prices_deepseek_cache_and_beijing_holidays() -> None:
    prices = ModelPrices.model_validate({
        "peak_windows": [["09:00", "12:00"], ["14:00", "18:00"]],
        "peak_weekdays_only": True,
        "exclude_china_holidays": True,
        "peak": {"input": "2", "cached_input": "0.04", "output": "8"},
        "off_peak": {"input": "1", "cached_input": "0.02", "output": "4"},
    })
    collector = UsageCollector("run", {"deepseek-v4-flash": prices})
    common = {
        "stage": "Planner",
        "model": "deepseek-v4-flash",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_cache_hit_tokens": 100},
    }
    peak = collector.record(
        call_id="1", started_at=datetime(2026, 11, 19, 2, tzinfo=timezone.utc), **common,
    )
    holiday = collector.record(
        call_id="2", started_at=datetime(2026, 10, 1, 2, tzinfo=timezone.utc), **common,
    )
    assert (peak.price_band, peak.estimated_cost_cny) == ("peak", Decimal("0.002604"))
    assert (holiday.price_band, holiday.estimated_cost_cny) == ("off_peak", Decimal("0.001302"))
    assert collector.summary()["total_tokens"] == 2200


def test_usage_deduplicates_calls_and_flags_missing_billing_information() -> None:
    collector = UsageCollector("run", {})
    args = {
        "call_id": "1", "stage": "PoiMatching", "model": "deepseek-flash",
        "started_at": datetime(2026, 11, 21, 2, tzinfo=timezone.utc),
        "usage": None, "fallback_usage": {"input_tokens": 10, "output_tokens": 4},
    }
    collector.record(**args)
    collector.record(**args)
    collector.record(**{**args, "call_id": "2", "fallback_usage": None})
    token = active_usage.set(collector)
    try:
        count_external_request("gaode_mcp")
        count_external_request("gaode_mcp")
        count_external_request("bocha_mcp")
    finally:
        active_usage.reset(token)

    summary = collector.summary()
    assert summary["model_calls"] == 2
    assert summary["total_tokens"] == 14
    assert summary["calls_missing_usage"] == 1
    assert summary["calls_missing_cost"] == 2
    assert summary["external_requests"] == {"gaode_mcp": 2, "bocha_mcp": 1}


def test_agent_models_and_model_prices_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "shared-model")
    monkeypatch.setenv("AGENT_MODELS", '{"lead":"lead-model","hotel":"hotel-model"}')
    monkeypatch.setenv("LLM_MODEL_PRICES", """
        {"lead-model":{
            "timezone":"UTC",
            "peak_windows":[["22:00","02:00"]],
            "peak":{"input":"6","output":"10"},
            "off_peak":{"input":"2","output":"4"}
        },"hotel-model":{"off_peak":{"input":"4","output":"8"}}}
    """)
    settings = Settings(_env_file=None)
    assert settings.model_for("lead") == "lead-model"
    assert settings.model_for("hotel") == "hotel-model"
    assert settings.model_for("restaurant") == "shared-model"
    collector = UsageCollector("test", settings.llm_model_prices)
    for call_id, role, hour, band, cost in (
        ("1", "lead", 1, "peak", "0.0011"),
        ("2", "lead", 2, "off_peak", "0.0004"),
        ("3", "hotel", 1, "off_peak", "0.0008"),
        ("4", "restaurant", 1, None, None),
    ):
        record = collector.record(
            call_id=call_id, stage="Agent", model=settings.model_for(role),
            started_at=datetime(2026, 11, 19, hour, tzinfo=timezone.utc),
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        )
        assert record.price_band == band
        assert record.estimated_cost_cny == (Decimal(cost) if cost is not None else None)


def test_parallel_agent_calls_and_fallback_share_usage(monkeypatch, tmp_path) -> None:
    class Result(BaseModel):
        answer: str

    async def mock_completion(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return httpx.Response(200, json={
            "id": "completion-id",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-v4-flash",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": '{"answer":"ok"}'},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 100, "completion_tokens": 10,
                "prompt_cache_hit_tokens": 25,
            },
        })

    settings = Settings(
        openai_api_key="test-key", _env_file=None,
        llm_model_prices={"deepseek-v4-flash": ModelPrices.model_validate({
            "off_peak": {"input": "1", "cached_input": "0.02", "output": "4"},
        })},
    )
    monkeypatch.setattr(itinerary_workflow, "get_settings", lambda: settings)
    monkeypatch.setattr(itinerary_workflow, "_trip_data", lambda _: None)
    monkeypatch.setattr(usage, "get_settings", lambda: settings)

    async def scenario():
        receipt_type = AgentReceipt[AttractionResult]
        base_url = "https://api.deepseek.com"
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_completion)) as client:
            model = ChatOpenAI(
                api_key="test-key", base_url=base_url, model="deepseek-v4-flash",
                http_async_client=client, max_retries=0,
                **model_usage_options(base_url, "TestModel"),
            ).with_structured_output(Result, method="json_mode")

            async def autonomous(trip, data, run_id, settings, **kwargs):
                request = itinerary_workflow.attraction_request(trip, run_id)

                async def handle(current):
                    assert await model.ainvoke("attraction") == Result(answer="ok")
                    if current.attempt == 1:
                        raise TimeoutError
                    return make_receipt(receipt_type, current, "skipped", issues=[
                        AgentIssue(code="test_skip", message="skip"),
                    ])

                roles = {"attraction": TeammateRole(receipt_type, handle)}
                async with TeammateRuntime(run_id, roles) as team:
                    _, reply = team.start_assignment(request)
                    receipt, _ = await asyncio.gather(reply, model.ainvoke("lead"))
                assert receipt.attempt == 2
                assert receipt.status == "skipped"
                return None

            async def fallback(trip, *, run_id):
                await model.ainvoke("fallback")
                return Itinerary(trip=trip, days=[ItineraryDay(day_index=1)])

            monkeypatch.setattr(autonomous_itinerary, "run_autonomous_itinerary", autonomous)
            monkeypatch.setattr(itinerary_workflow, "run_itinerary_workflow", fallback)
            with usage_scope("request-id") as collector:
                trip = TripRequirements(destination="成都", origin="深圳", duration_days=1)
                await itinerary_workflow.run_itinerary(trip)
                return collector.summary()

    summary = asyncio.run(scenario())
    assert summary["trace_id"] == "request-id"
    assert summary["model_calls"] == 4
    assert summary["total_tokens"] == 440
    assert summary["cached_input_tokens"] == 100
    assert summary["known_estimated_cost_cny"] == Decimal("0.000462")
    assert summary["calls_missing_cost"] == 0
    assert summary["by_agent"]["attraction"]["model_calls"] == 2
    assert summary["by_agent"]["lead"]["model_calls"] == 1
    assert summary["by_execution_path"]["fallback"]["model_calls"] == 1
    details = summary["model_calls_detail"]
    assert len({row["run_id"] for row in details}) == 1
    assignments = [row for row in details if row["agent"] == "attraction"]
    assert {row["attempt"] for row in assignments} == {1, 2}
    assert len({row["agent_request_id"] for row in assignments}) == 1

    path = tmp_path / "logs" / "service" / "events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(event["trace_id"] == "request-id" for event in events)
    assert len({event["run_id"] for event in events}) == 1
    assert [event["attempt"] for event in events if event["event"] == "agent.dispatch.completed"] == [1, 2]
    completed = [event for event in events if event["event"] == "itinerary.completed"]
    assert len(completed) == 1
    assert completed[0]["execution_path"] == "fallback"
    assert completed[0]["status"] == "ok"
    assert Decimal(completed[0]["usage"]["known_estimated_cost_cny"]) == Decimal("0.000462")
