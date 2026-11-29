"""用真实配置验收完整行程。

在项目根目录运行：
    .venv/Scripts/python.exe -m pytest -q -s backend/tests/itinerary/test_itinerary_workflow_live.py
"""

import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from functools import wraps
from time import perf_counter
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackHandler

from backend.config import get_settings
from backend.graph.itinerary import autonomous_itinerary, itinerary_workflow
from backend.main import create_app
from backend.schemas.common import DataStatus
from backend.schemas.itinerary import Itinerary, ItineraryItemType
from backend.schemas.requirement import RequirementExtraction
from backend.schemas.transport_quote import TrainQuote
from backend.services.planning.requirement_service import RequirementService


@dataclass
class _RunTrace:
    paths: list[str] = field(default_factory=list)
    completed_roles: set[str] = field(default_factory=set)


class _ToolProgress(AsyncCallbackHandler):
    """在工具节点开始时显示名称。"""

    run_inline = True

    def __init__(self, agent: ContextVar[str]) -> None:
        self.agent = agent

    async def on_tool_start(self, serialized, _input_str, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "unknown"
        print(f"[工具] {self.agent.get()} / {name}", flush=True)


def _trace_workflow(monkeypatch: pytest.MonkeyPatch) -> _RunTrace:
    trace = _RunTrace()
    current_agent = ContextVar("live_test_agent", default="主流程")
    tool_progress = _ToolProgress(current_agent)
    build_workflow = itinerary_workflow.build_itinerary_workflow
    run_autonomous = autonomous_itinerary.run_autonomous_itinerary
    session_type = autonomous_itinerary.ItinerarySession
    dispatch = session_type.dispatch
    wait = session_type.wait
    reported_requests: set[str] = set()
    reported_retries: set[tuple[str, int]] = set()
    spawned_teammates: set[str] = set()
    receipt_fields = ("selection", "restaurants", "hotels", "planner_receipt", "ticket_receipt")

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

    def trace_dispatch(session, *args, **kwargs):
        job = dispatch(session, *args, **kwargs)
        teammate_id = job["teammate_id"]
        if job["status"] == "existing":
            action = "复用任务"
        else:
            action = "追加任务" if teammate_id in spawned_teammates else "创建队友"
        spawned_teammates.add(teammate_id)
        print(f"[{action}] {job['role']} 队友={teammate_id[:8]} 任务={job['request_id'][:8]}", flush=True)
        return job

    async def trace_wait(session, *args, **kwargs):
        payload = await wait(session, *args, **kwargs)
        for row in payload["results"]:
            if row["status"] == "retry_scheduled":
                retry = (row["request_id"], row["attempt"])
                if retry not in reported_retries:
                    reported_retries.add(retry)
                    retry_at = datetime.fromisoformat(row["retry_at"]).astimezone(timezone(timedelta(hours=8)))
                    print(f"[退避] {row['role']} 第 {row['attempt']} 次访问，"
                          f"{row['reason']}，预计北京时间 {retry_at:%m-%d %H:%M:%S} 重试", flush=True)
                continue
            if row["status"] in {"pending", "running"} or row["request_id"] in reported_requests:
                continue
            reported_requests.add(row["request_id"])
            trace.completed_roles.add(row["role"])
            detail = row.get("summary") or "、".join(row.get("issues", []))
            if quote := row.get("quote"):
                detail = f"{quote['origin']} → {quote['destination']}，{quote['departure']}，{quote['status']}"
            print(f"[回执] {row['role']} 队友={row['teammate_id'][:8]} 任务={row['request_id'][:8]} "
                  f"{row['status']} {detail[:240]}", flush=True)
        return payload

    async def trace_autonomous(*args, **kwargs):
        trace.paths.append("自主主 Agent")
        print("\n=== 自主主 Agent ===", flush=True)
        return await run_autonomous(*args, **kwargs)

    monkeypatch.setattr(session_type, "dispatch", trace_dispatch)
    monkeypatch.setattr(session_type, "wait", trace_wait)
    monkeypatch.setattr(autonomous_itinerary, "run_autonomous_itinerary", trace_autonomous)

    def build_with_trace(data, **kwargs):
        trace.paths.append("LangGraph Workflow 兜底")
        print("\n=== LangGraph Workflow 兜底 ===", flush=True)
        graph = build_workflow(data, **kwargs)

        async def invoke(state):
            result = {}
            async for update in graph.astream(
                state, config={"callbacks": [tool_progress]}, stream_mode="updates"
            ):
                for output in update.values():
                    for field in receipt_fields:
                        if receipt := output.get(field):
                            print(f"[回执] {receipt.agent} 任务={receipt.request_id[:8]} "
                                  f"{receipt.status} {receipt.summary[:240]}", flush=True)
                    result.update(output)
            return result

        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(itinerary_workflow, "build_itinerary_workflow", build_with_trace)
    return trace


def _print_itinerary(itinerary: Itinerary, trace: _RunTrace, elapsed: float) -> None:
    print("\n=== 最终行程 ===", flush=True)
    path = " → ".join(trace.paths) or "未记录"
    print(f"运行路径 {path} | 用时 {elapsed:.1f} 秒")
    print(f"{itinerary.trip.destination} | {len(itinerary.days)} 天 | {itinerary.trip.travelers} 人")
    item_labels = {"breakfast": "早餐", "dinner": "晚餐", ItineraryItemType.ATTRACTION: "景点",
                   ItineraryItemType.RESTAURANT: "餐厅", ItineraryItemType.TRANSIT: "交通", ItineraryItemType.BREAK: "休息"}
    for day in itinerary.days:
        print(f"\n第 {day.day_index} 天" + (f" {day.date}" if day.date else "") + (f" · {day.theme}" if day.theme else ""))
        for item in day.items:
            leg = item.transport_from_previous
            travel = f"（从上一站交通 {leg.duration_minutes} 分钟）" if leg else ""
            cost = f" · {item.cost.amount} {item.cost.currency}" if item.cost is not None else ""
            print(f"  {item.start_time:%H:%M}–{item.end_time:%H:%M}  "
                  f"{item_labels[item.meal or item.type]} {item.name}{travel}{cost}")

    print(f"\n酒店推荐 · {len(itinerary.hotels)} 家")
    for hotel in itinerary.hotels:
        rating = f" · 评分 {hotel.rating:g}" if hotel.rating is not None else ""
        print(f"  {hotel.name}{rating}")

    print(f"\n城际报价 · {len(itinerary.transport_quotes)} 组")
    for quote in itinerary.transport_quotes:
        label = "火车票" if isinstance(quote, TrainQuote) else "机票"
        print(f"  {label} {quote.origin} → {quote.destination} {quote.departure} · {quote.status}")
        link_label = "手动查询" if quote.manual_lookup else "报价来源"
        print(f"  {link_label}（已访问 {quote.attempts} 次） {quote.source_url}")
        price_labels = {"listed": "", "from": "起", "seat_change": "（换座）"}
        for index, option in enumerate(quote.options):
            rank = "最低价" if index == 0 else f"备选 {index}"
            print(f"    {rank} · {option.label} · {option.amount} {option.currency}{price_labels[option.price_type]}")

    total = itinerary.budget.total if itinerary.budget else None
    print(f"\n预算合计 · {total.amount:,.2f} {total.currency}" if total else "\n预算合计 · 暂无")
    notes = list(dict.fromkeys([*itinerary.warnings, *itinerary.unresolved_issues]))
    if notes:
        print("\n提醒")
        for note in notes:
            print(f"  - {note}")
    print(flush=True)


def _check(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message, pytrace=False)


def test_complete_text_generates_live_itinerary(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    assert settings.openai_api_key, "请在 .env 配置 OPENAI_API_KEY"
    assert settings.bocha_mcp_enabled and settings.bocha_apikey, "请启用博查并配置 BOCHA_APIKEY"
    assert settings.gaode_maps_enabled and settings.gaode_maps_ak, "请启用高德并配置 GAODE_MAPS_AK"
    trace = _trace_workflow(monkeypatch)
    check_transport = os.getenv("RUN_ITINERARY_TRANSPORT_LIVE_TESTS") == "1"

    tomorrow = datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=1)
    message = (
        f"帮我规划从深圳出发、于 {tomorrow.isoformat()} 开始的成都 3 日游，2 人同行，"
        "总预算 3000 元人民币，喜欢历史、自然和本地美食，"
        "行程尽量轻松，并推荐出行方便的酒店。"
    )
    if check_transport:
        message += (
            f"请同时查询 {tomorrow.isoformat()} 从深圳到成都的火车票，"
            "以及深圳宝安 SZX 到成都天府 TFU 的两人经济舱单程机票，供我比较。"
        )
    print("\n=== 用户输入 ===", flush=True)
    print(message, flush=True)
    started = perf_counter()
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

    _print_itinerary(itinerary, trace, perf_counter() - started)
    if check_transport:
        returned_roles = {f"{quote.mode}_ticket" for quote in itinerary.transport_quotes}
        missing_roles = {"train_ticket", "flight_ticket"} - trace.completed_roles - returned_roles
        _check(not missing_roles, f"主流程未收到交通队友回执：{', '.join(sorted(missing_roles))}")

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
