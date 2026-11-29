"""用行程主图编排行程，并在本次请求内复用专业队友。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TypeVar, TypedDict
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from backend.agents.attraction_ticket_agent import (
    apply_ticket_results,
    collect_ticket_visits,
    lookup_itinerary_tickets,
)
from backend.agents.planner_agent import (
    DAILY_LIMITS,
    LlmItineraryPlanner,
    PlannerOutcome,
    RuleBasedItineraryPlanner,
    create_planner_runnable,
)
from backend.agents.transport_quote_agent import request_flight_ticket, request_train_ticket
from backend.cache.pool_cache import SelectedAttraction
from backend.config import Settings, get_settings
from backend.graph.itinerary.agent_dispatch import (
    make_receipt,
    request_attractions,
    request_hotels,
    request_restaurants,
)
from backend.graph.hotel_workflow import compact_anchors, run_hotel_search
from backend.graph.itinerary.itinerary_coordinator import ItineraryCoordinator
from backend.graph.restaurant_workflow import run_restaurant_search
from backend.graph.selection_workflow import run_attraction_selection
from backend.graph.itinerary.teammate_runtime import TeammateRole, TeammateRuntime
from backend.schemas.agent_protocol import (
    AgentIssue,
    AgentName,
    AgentReceipt,
    AgentRequest,
    AttractionRequest,
    AttractionResult,
    AttractionTicketRequest,
    AttractionTicketResult,
    HotelRequest,
    HotelResult,
    PlannerRequest,
    PlannerResult,
    RestaurantRequest,
    RestaurantResult,
    TransportTicketResult,
)
from backend.schemas.attraction import Attraction
from backend.schemas.itinerary import Itinerary
from backend.schemas.route import RouteMatrix
from backend.schemas.trip import TripRequirements
from backend.schemas.transport_quote import TransportQuote
from backend.schemas.weather import WeatherForecast
from backend.services.finance.budget_service import BudgetService
from backend.services.conversation.conversation_store import ContextStorageError, ConversationStore, ItineraryRunArchive, active_run_archive
from backend.services.finance.fx_service import FXRateUnavailableError
from backend.services.places.hotel_assembly import select_top_hotels
from backend.services.planning.itinerary_builder import build_itinerary
from backend.services.observability.event_logging import bind_log_context, current_trace_id, log_event
from backend.services.planning.meal_planning import add_breakfasts, add_restaurant_suggestions
from backend.services.transport.route_service import RouteService
from backend.services.planning.trip_data import GaodeTripData
from backend.services.conversation.travel_memory import remember_planned_trip
from backend.services.observability.usage import usage_attribution, usage_scope
from backend.tools.mcp.gaode_mcp_tools import create_gaode_mcp_tool

logger = logging.getLogger("backend.graph.itinerary_workflow")
T = TypeVar("T")


class ItineraryWorkflowState(TypedDict, total=False):
    requirements: TripRequirements
    run_id: str
    skip_roles: list[AgentName]
    selection: AgentReceipt[AttractionResult]
    restaurants: AgentReceipt[RestaurantResult]
    hotels: AgentReceipt[HotelResult]
    matrix: RouteMatrix | None
    weather: WeatherForecast | None
    draft: PlannerOutcome | None
    planner_receipt: AgentReceipt[PlannerResult]
    ticket_receipt: AgentReceipt[AttractionTicketResult]
    hotel_warnings: list[str]
    route_warnings: list[str]
    weather_warnings: list[str]
    itinerary: Itinerary


async def _optional(label: str, operation: Awaitable[T]) -> tuple[T | None, list[str]]:
    try:
        return await operation, []
    except Exception as exc:
        logger.warning("%s失败：%s", label, type(exc).__name__)
        return None, [f"{label}失败（{type(exc).__name__}）"]


def _log_node(
    name: str, node: Callable[[ItineraryWorkflowState, Runtime[ItineraryCoordinator]], Awaitable[dict]]
) -> Callable[[ItineraryWorkflowState, Runtime[ItineraryCoordinator]], Awaitable[dict]]:
    async def run(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        run_id = state.get("run_id", "-")
        started = perf_counter()
        try:
            output = await node(state, runtime)
        except Exception as exc:
            log_event(logger, logging.ERROR, "itinerary.node.completed", "行程节点执行失败",
                      run_id=run_id, node=name, status="failed", error_code=type(exc).__name__,
                      duration_ms=round((perf_counter() - started) * 1000, 2))
            raise
        log_event(logger, logging.INFO, "itinerary.node.completed", "行程节点执行结束",
                  run_id=run_id, node=name, status="ok",
                  duration_ms=round((perf_counter() - started) * 1000, 2))
        return output

    return run


async def _request_plan(request: PlannerRequest, *, allow_model: bool = True) -> AgentReceipt[PlannerResult]:
    settings = get_settings()
    fallback = RuleBasedItineraryPlanner()
    planner = (
        LlmItineraryPlanner(create_planner_runnable(settings), fallback)
        if allow_model and settings.openai_api_key else fallback
    )
    trip = request.requirements
    if request.follow_up:
        trip = trip.model_copy(update={"notes": "\n".join(filter(None, (trip.notes, request.follow_up)))})
    outcome = await planner.plan(
        requirements=trip, candidates=request.candidates, matrix=request.matrix, weather=request.weather,
    )
    return make_receipt(
        AgentReceipt[PlannerResult], request, "success",
        data=PlannerResult(draft=outcome.draft, source=outcome.source), warnings=outcome.warnings,
    )


async def _request_tickets(request: AttractionTicketRequest) -> AgentReceipt[AttractionTicketResult]:
    tickets = await lookup_itinerary_tickets(request.visits, follow_up=request.follow_up)
    return make_receipt(
        AgentReceipt[AttractionTicketResult], request, "success" if tickets else "empty",
        data=AttractionTicketResult(tickets=tickets),
    )


def _teammate_roles(*, allow_model_planner: bool = True) -> dict[AgentName, TeammateRole]:
    return {
        "attraction": TeammateRole(
            AgentReceipt[AttractionResult], lambda request: request_attractions(request, run_attraction_selection),
        ),
        "restaurant": TeammateRole(
            AgentReceipt[RestaurantResult], lambda request: request_restaurants(request, run_restaurant_search),
        ),
        "hotel": TeammateRole(
            AgentReceipt[HotelResult], lambda request: request_hotels(request, run_hotel_search),
        ),
        "planner": TeammateRole(AgentReceipt[PlannerResult], partial(_request_plan, allow_model=allow_model_planner)),
        "attraction_ticket": TeammateRole(AgentReceipt[AttractionTicketResult], _request_tickets),
        "train_ticket": TeammateRole(AgentReceipt[TransportTicketResult], request_train_ticket, reports_transport_progress=True),
        "flight_ticket": TeammateRole(AgentReceipt[TransportTicketResult], request_flight_ticket, reports_transport_progress=True),
    }


def _skip_requested(receipt_type: type[AgentReceipt], request: AgentRequest) -> AgentReceipt:
    return make_receipt(
        receipt_type, request, "skipped",
        issues=[AgentIssue(code="not_requested", message="按用户要求跳过")],
    )


def attraction_request(trip: TripRequirements, run_id: str) -> AttractionRequest:
    return AttractionRequest(
        run_id=run_id, city=trip.destination, interests=trip.interests or ["经典景点"],
        notes=trip.notes, start_date=trip.start_date,
        top_k=min(RouteService.MAX_ATTRACTIONS, trip.duration_days * DAILY_LIMITS[trip.travel_style]),
    )


def hotel_request(
    trip: TripRequirements, run_id: str, selection: AttractionResult | None,
) -> tuple[HotelRequest, list[str]]:
    ranked = {item.id: item for item in selection.ranking.items} if selection and selection.ranking else {}
    entries = [
        SelectedAttraction(
            attraction=item.model_dump(mode="json"),
            score=ranked[item.id].score if item.id in ranked else 0.0,
            reason=ranked[item.id].reason if item.id in ranked else "",
        )
        for item in (selection.attractions if selection else [])
    ]
    anchors, warnings = compact_anchors(entries)
    return HotelRequest(run_id=run_id, city=trip.destination, anchors=anchors), warnings


async def query_routes(
    data: GaodeTripData, city: str, attractions: list[Attraction],
) -> tuple[RouteMatrix | None, list[str]]:
    matrix, warnings = await _optional("交通矩阵查询", data.matrix(city, attractions))
    if matrix is not None:
        missing = len(attractions) * (len(attractions) - 1) - len(matrix.entries)
        if missing:
            warnings.append(f"{missing} 条景点间路线未查到")
    return matrix, warnings


async def query_weather(data: GaodeTripData, trip: TripRequirements) -> tuple[WeatherForecast | None, list[str]]:
    if trip.start_date is None or trip.end_date is None:
        return None, []
    forecast, warnings = await _optional("天气查询", data.forecast(trip.destination, trip.start_date, trip.end_date))
    if forecast is not None and len(forecast.days) < trip.duration_days:
        warnings.append(f"天气预报仅覆盖行程中的 {len(forecast.days)} 天")
    return forecast, warnings


def attach_budget(itinerary: Itinerary) -> None:
    try:
        budget = BudgetService().estimate(itinerary.trip, itinerary)
    except FXRateUnavailableError as exc:
        itinerary.warnings.append(f"预算计算失败：{exc}")
    except Exception as exc:
        logger.warning("预算计算失败：%s", type(exc).__name__)
        itinerary.warnings.append(f"预算计算失败（{type(exc).__name__}）")
    else:
        itinerary.budget = budget.breakdown
        itinerary.warnings.extend(budget.warnings)


def attach_hotels(itinerary: Itinerary, candidates: list[Attraction], hotels: HotelResult) -> None:
    scheduled_ids = {item.attraction_id for day in itinerary.days for item in day.items if item.attraction_id}
    points = [item.location for item in candidates if item.id in scheduled_ids and item.location is not None]
    itinerary.hotels = select_top_hotels(hotels.hotels, points)
    criteria = "用户评分和到行程景点的距离" if points else "用户评分"
    itinerary.hotel_summary = (
        f"按{criteria}推荐 {len(itinerary.hotels)} 家酒店。" if itinerary.hotels else "未找到可推荐的酒店。"
    )


@dataclass(frozen=True)
class _ItineraryWorkflow:
    graph: CompiledStateGraph
    model_coordination: bool

    async def ainvoke(self, state: ItineraryWorkflowState, **kwargs):
        async with TeammateRuntime(state["run_id"], _teammate_roles(allow_model_planner=self.model_coordination)) as team:
            coordinator = ItineraryCoordinator(team, get_settings() if self.model_coordination else None)
            return await self.graph.ainvoke(state, context=coordinator, **kwargs)

    async def astream(self, state: ItineraryWorkflowState, **kwargs):
        async with TeammateRuntime(state["run_id"], _teammate_roles(allow_model_planner=self.model_coordination)) as team:
            coordinator = ItineraryCoordinator(team, get_settings() if self.model_coordination else None)
            async with aclosing(self.graph.astream(state, context=coordinator, **kwargs)) as stream:
                async for event in stream:
                    yield event


def build_itinerary_workflow(data: GaodeTripData, *, model_coordination: bool = True):
    async def coordinate(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        plan = await runtime.context.plan_delegation(state["requirements"])
        return {"skip_roles": plan.skip_roles}

    async def select(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        trip = state["requirements"]
        request = attraction_request(trip, state["run_id"])
        receipt = await runtime.context.delegate(request, trip)
        return {"selection": receipt}

    async def restaurants(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        trip = state["requirements"]
        request = RestaurantRequest(
            run_id=state["run_id"], city=trip.destination, notes=trip.notes,
        )
        receipt = (
            _skip_requested(AgentReceipt[RestaurantResult], request) if "restaurant" in state["skip_roles"]
            else await runtime.context.delegate(request, trip)
        )
        return {"restaurants": receipt}

    async def hotels(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        request, warnings = hotel_request(state["requirements"], state["run_id"], state["selection"].data)
        receipt = (
            _skip_requested(AgentReceipt[HotelResult], request) if "hotel" in state["skip_roles"]
            else await runtime.context.delegate(request, state["requirements"])
        )
        return {"hotels": receipt, "hotel_warnings": warnings}

    async def routes(state: ItineraryWorkflowState, _runtime: Runtime[ItineraryCoordinator]) -> dict:
        selection = state["selection"].data
        if selection is None or not selection.attractions:
            return {"matrix": None}
        matrix, warnings = await query_routes(data, state["requirements"].destination, selection.attractions)
        return {"matrix": matrix, "route_warnings": warnings}

    async def weather(state: ItineraryWorkflowState, _runtime: Runtime[ItineraryCoordinator]) -> dict:
        forecast, warnings = await query_weather(data, state["requirements"])
        return {"weather": forecast, "weather_warnings": warnings}

    async def plan(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        matrix = state["matrix"]
        selection = state["selection"].data
        if matrix is None or selection is None:
            return {"draft": None}
        trip = state["requirements"]
        request = PlannerRequest(
            run_id=state["run_id"], city=trip.destination, requirements=trip,
            candidates=selection.attractions,
            matrix=matrix,
            weather=state["weather"],
        )
        receipt = await runtime.context.delegate(request, trip)
        outcome = (
            PlannerOutcome(receipt.data.draft, receipt.data.source, receipt.warnings)
            if receipt.data else None
        )
        return {"draft": outcome, "planner_receipt": receipt}

    async def assemble(state: ItineraryWorkflowState, runtime: Runtime[ItineraryCoordinator]) -> dict:
        trip = state["requirements"]
        warnings = [
            warning
            for key in (
                "hotel_warnings", "route_warnings", "weather_warnings",
            )
            for warning in state.get(key, [])
        ]
        for label, receipt in (
            ("景点初选", state["selection"]),
            ("餐厅搜索", state["restaurants"]),
            ("酒店搜索", state["hotels"]),
        ):
            warnings.extend(receipt.warnings)
            warnings.extend(
                f"{issue.tool} 调用失败：{issue.message}" if issue.tool else f"{label}：{issue.message}"
                for issue in receipt.issues
            )
        warnings = list(dict.fromkeys(warnings))
        outcome, matrix = state["draft"], state["matrix"]
        selection = state["selection"].data
        candidates = selection.attractions if selection else []
        output = {}
        if outcome is None or matrix is None or selection is None:
            if selection and not candidates:
                reason = "没有可定位的入选景点，无法排程"
            else:
                reason = state["selection"].summary if selection is None else ""
                if planner_receipt := state.get("planner_receipt"):
                    reason = "；".join(issue.message for issue in planner_receipt.issues) or reason
                reason = reason or "景点或路线查询没有产出可用数据"
            itinerary = Itinerary(trip=trip, warnings=[*warnings, reason])
        else:
            itinerary = build_itinerary(trip, outcome.draft, candidates, matrix, require_routes=True, reserve_dinner=True)
            await add_breakfasts(itinerary, candidates, data)
            if restaurants := state["restaurants"].data:
                await add_restaurant_suggestions(itinerary, candidates, restaurants.restaurants, data)
            itinerary.warnings[:0] = [*warnings, *outcome.warnings]
            if "attraction_ticket" not in state["skip_roles"]:
                visits, items = collect_ticket_visits(itinerary, candidates)
                if visits:
                    request = AttractionTicketRequest(run_id=state["run_id"], city=trip.destination, visits=visits)
                    receipt = await runtime.context.delegate(request, trip)
                    output["ticket_receipt"] = receipt
                    if receipt.data is not None:
                        apply_ticket_results(items, receipt.data.tickets)
                    itinerary.warnings.extend(f"景点门票查询：{issue.message}" for issue in receipt.issues)
            attach_budget(itinerary)
        hotels = state["hotels"].data
        if hotels is not None:
            attach_hotels(itinerary, candidates, hotels)
        return {**output, "itinerary": itinerary}

    graph = StateGraph(ItineraryWorkflowState, context_schema=ItineraryCoordinator)
    for name, node in {
        "coordinate": coordinate,
        "select": select,
        "search_restaurants": restaurants,
        "fetch_weather": weather,
        "search_hotels": hotels,
        "routes": routes,
        "plan": plan,
        "assemble": assemble,
    }.items():
        graph.add_node(name, _log_node(name, node))
    graph.add_edge(START, "coordinate")
    graph.add_edge(START, "fetch_weather")
    graph.add_edge("coordinate", "select")
    graph.add_edge("coordinate", "search_restaurants")
    graph.add_edge("select", "search_hotels")
    graph.add_edge("select", "routes")
    graph.add_edge(["routes", "fetch_weather"], "plan")
    graph.add_edge(["plan", "search_hotels", "search_restaurants"], "assemble")
    graph.add_edge("assemble", END)
    return _ItineraryWorkflow(graph.compile(), model_coordination)


def _trip_data(settings: Settings) -> GaodeTripData:
    tool = (
        create_gaode_mcp_tool()
        if settings.gaode_maps_enabled and (settings.gaode_maps_ak or "").strip()
        else None
    )
    return GaodeTripData(tool, concurrency=settings.gaode_mcp_max_concurrency)


async def run_itinerary_workflow(requirements: TripRequirements, *, run_id: str | None = None) -> Itinerary:
    """固定 LangGraph 兜底，使用规则排程并重新读取业务数据。"""
    run_id = run_id or uuid4().hex
    graph = build_itinerary_workflow(_trip_data(get_settings()), model_coordination=False)
    result = await graph.ainvoke({"requirements": requirements, "run_id": run_id})
    return result["itinerary"]


async def run_itinerary(
    requirements: TripRequirements, *, conversation: ConversationStore | None = None, turn_id: str | None = None,
) -> Itinerary:
    """优先让主 Agent 自由派工，未能提交时转入固定工作流。"""
    from backend.graph.itinerary.autonomous_itinerary import run_autonomous_itinerary

    run_id = uuid4().hex
    log_context = {"run_id": run_id}
    if conversation is not None:
        turn_id = turn_id or uuid4().hex
        log_context.update(session_id=str(conversation.session_id), turn_id=turn_id)
    reason = "model_unavailable"
    fallback_quotes: list[TransportQuote] = []
    started = perf_counter()
    status = "failed"
    error_code = None
    execution_path = "autonomous"
    with usage_scope(current_trace_id() or run_id) as collector, usage_attribution(run_id=run_id):
        with bind_log_context(trace_id=current_trace_id() or collector.trace_id, **log_context):
            log_event(logger, logging.INFO, "itinerary.started", "开始排程")
            archive = None
            archive_token = None
            try:
                if conversation is not None:
                    archive = ItineraryRunArchive(conversation, turn_id, run_id, requirements)
                archive_token = active_run_archive.set(archive)
                settings = get_settings()
                itinerary = None
                if settings.openai_api_key:
                    try:
                        with usage_attribution(agent="lead", execution_path="autonomous"):
                            itinerary = await run_autonomous_itinerary(
                                requirements, _trip_data(settings), run_id, settings,
                                fallback_quotes=fallback_quotes, archive=archive,
                            )
                        if itinerary is None:
                            reason = "not_submitted"
                    except ContextStorageError:
                        raise
                    except Exception as exc:
                        reason = type(exc).__name__
                if itinerary is None:
                    execution_path = "fallback"
                    log_event(logger, logging.WARNING, "itinerary.fallback", "启动固定排程流程",
                              execution_path=execution_path, reason_code=reason)
                    if archive is not None:
                        archive.update(status="fallback_running", fallback_reason=reason, submitted=None)
                    with usage_attribution(agent="workflow", execution_path="fallback"):
                        itinerary = await run_itinerary_workflow(requirements, run_id=run_id)
                    itinerary.transport_quotes.extend(fallback_quotes)
                    if archive is not None:
                        if itinerary.days:
                            archive.update(status="completed", submitted=itinerary.model_dump(mode="json"))
                        else:
                            archive.update(status="failed", error="empty_itinerary", warnings=itinerary.warnings)
                if settings.travel_memory_enabled and itinerary.days:
                    await remember_planned_trip(settings.travel_memory_path, run_id, itinerary)
                if itinerary.days:
                    output_store = conversation or ConversationStore(UUID(hex=run_id))
                    await asyncio.to_thread(output_store.write_itinerary, run_id, itinerary)
                status = "ok" if itinerary.days else "empty"
                return itinerary
            except asyncio.CancelledError:
                status = "cancelled"
                if archive is not None:
                    archive.update(status="cancelled")
                raise
            except Exception as exc:
                error_code = type(exc).__name__
                if archive is not None:
                    archive.update(status="failed", error=type(exc).__name__)
                raise
            finally:
                if archive_token is not None:
                    active_run_archive.reset(archive_token)
                usage = collector.summary(include_details=False)
                usage.pop("trace_id")
                log_event(
                    logger, logging.ERROR if status == "failed" else logging.INFO,
                    "itinerary.completed", "排程结束",
                    status=status, execution_path=execution_path, error_code=error_code,
                    duration_ms=round((perf_counter() - started) * 1000, 2), usage=usage,
                )
