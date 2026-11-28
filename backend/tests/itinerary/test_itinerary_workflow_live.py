"""用真实配置验收完整行程。

在项目根目录运行：
    .venv/Scripts/python.exe -m pytest -q -s backend/tests/itinerary/test_itinerary_workflow_live.py
"""

from contextvars import ContextVar
from datetime import datetime, time, timedelta, timezone
from functools import wraps
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackHandler

from backend.config import get_settings
from backend.graph import itinerary_workflow
from backend.main import create_app
from backend.schemas.common import DataStatus
from backend.schemas.itinerary import Itinerary, ItineraryItemType
from backend.schemas.requirement import RequirementExtraction
from backend.services.requirement_service import RequirementService


class _ToolProgress(AsyncCallbackHandler):
    """在工具节点开始时显示名称。"""

    run_inline = True

    def __init__(self, agent: ContextVar[str]) -> None:
        self.agent = agent

    async def on_tool_start(self, serialized, _input_str, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "unknown"
        print(f"[工具] {self.agent.get()} / {name}", flush=True)


def _trace_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    current_agent = ContextVar("live_test_agent", default="主流程")
    tool_progress = _ToolProgress(current_agent)
    build_workflow = itinerary_workflow.build_itinerary_workflow
    receipt_fields = {
        "select": "selection",
        "search_restaurants": "restaurants",
        "search_hotels": "hotels",
    }

    def trace_agent(owner, attribute: str, name: str) -> None:
        original = getattr(owner, attribute)

        @wraps(original)
        async def invoke_agent(*args, **kwargs):
            token = current_agent.set(name)
            print(f"[Agent] {name}", flush=True)
            try:
                return await original(*args, **kwargs)
            finally:
                current_agent.reset(token)

        monkeypatch.setattr(owner, attribute, invoke_agent)

    trace_agent(RequirementService, "extract", "Requirement")
    trace_agent(itinerary_workflow, "run_attraction_selection", "AttractionSelection")
    trace_agent(itinerary_workflow, "run_restaurant_search", "Restaurant")
    trace_agent(itinerary_workflow, "run_hotel_search", "Hotel")
    trace_agent(itinerary_workflow.LlmItineraryPlanner, "plan", "Planner")
    trace_agent(itinerary_workflow.RuleBasedItineraryPlanner, "plan", "RuleBasedPlanner")

    def build_with_trace(data):
        graph = build_workflow(data)

        async def invoke(state):
            result = {}
            async for update in graph.astream(
                state, config={"callbacks": [tool_progress]}, stream_mode="updates"
            ):
                for node, output in update.items():
                    if field := receipt_fields.get(node):
                        receipt = output[field]
                        print(
                            f"[子 Agent 回执] {receipt.agent} → 主 Agent  {receipt.status}",
                            flush=True,
                        )
                    result.update(output)
            return result

        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(itinerary_workflow, "build_itinerary_workflow", build_with_trace)


def _check(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message, pytrace=False)


def test_complete_text_generates_live_itinerary(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    assert settings.openai_api_key, "请在 .env 配置 OPENAI_API_KEY"
    assert settings.bocha_mcp_enabled and settings.bocha_apikey, "请启用博查并配置 BOCHA_APIKEY"
    assert settings.gaode_maps_enabled and settings.gaode_maps_ak, "请启用高德并配置 GAODE_MAPS_AK"
    _trace_workflow(monkeypatch)

    tomorrow = datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=1)
    message = (
        f"帮我规划从 {tomorrow.isoformat()} 出发的成都 3 日游，2 人同行，"
        "总预算 3000 元人民币，喜欢历史、自然和本地美食，"
        "行程尽量轻松，并推荐出行方便的酒店。"
    )
    with TestClient(create_app()) as client:
        response = client.post(
            f"{settings.api_prefix.rstrip('/')}/trips/plan-from-text",
            json={"message": message},
        )

    _check(response.status_code == 200, f"行程接口返回 HTTP {response.status_code}")
    try:
        payload = response.json()
        extraction = RequirementExtraction.model_validate(payload["extraction"])
        _check(extraction.is_ready, "需求提取未完成")
        _check(payload["itinerary"] is not None, "未生成行程")
        itinerary = Itinerary.model_validate(payload["itinerary"])
    except (KeyError, TypeError, ValueError):
        pytest.fail("行程接口响应结构校验失败", pytrace=False)

    trip = itinerary.trip
    _check(trip.destination == "成都", "目的地不符合预期")
    _check(trip.start_date == tomorrow, "出发日期不符合预期")
    _check(trip.travelers == 2, "出行人数不符合预期")
    _check(trip.duration_days == 3, "行程天数不符合预期")
    _check(
        trip.budget is not None and trip.budget.amount == 3000 and trip.budget.currency == "CNY",
        "需求预算不符合预期",
    )
    _check([day.day_index for day in itinerary.days] == [1, 2, 3], "行程排程天数不符合预期")
    _check(1 <= len(itinerary.hotels) <= 5, "酒店推荐数量不符合预期")
    _check(itinerary.budget is not None, "未生成预算明细")

    restaurant_ids = set()
    for day in itinerary.days:
        _check(any(item.type == ItineraryItemType.ATTRACTION for item in day.items), "当日缺少景点")
        for item in day.items:
            if item.type == ItineraryItemType.ATTRACTION and "中山路" in item.name:
                _check(item.start_time >= time(18), "夜间景点安排过早")
        meals = [item for item in day.items if item.type == ItineraryItemType.RESTAURANT]
        _check([item.meal for item in meals] == ["breakfast", "dinner"], "当日餐次不符合预期")
        for item in meals:
            _check(
                bool(item.restaurant_id) and item.restaurant_id not in restaurant_ids,
                "餐厅缺少 ID 或重复",
            )
            restaurant_ids.add(item.restaurant_id)
        _check(day.items[0].meal == "breakfast", "当日行程未从早餐开始")
        _check(day.items[-1].meal == "dinner", "当日行程未以晚餐结束")
        for previous, current in zip(day.items, day.items[1:]):
            leg = current.transport_from_previous
            _check(leg is not None, "相邻行程项缺少交通路段")
            _check(leg.provenance.source == "amap_mcp", "交通路段来源不符合预期")
            _check(leg.provenance.status == DataStatus.REAL, "交通路段缺少真实数据")
            elapsed = (
                current.start_time.hour * 60 + current.start_time.minute
                - previous.end_time.hour * 60 - previous.end_time.minute
            )
            _check(elapsed >= leg.duration_minutes, "相邻行程项预留的交通时间不足")
