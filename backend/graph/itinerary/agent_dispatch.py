"""子图协议适配与主图的回执校验、补跑决策。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import TypeVar

from httpx import TimeoutException
from openai import APITimeoutError, RateLimitError
from pydantic import BaseModel, ValidationError

from backend.graph.hotel_workflow import HotelSearchOutcome
from backend.graph.restaurant_workflow import RestaurantSearchOutcome
from backend.graph.selection_workflow import SelectionOutcome
from backend.schemas.agent_protocol import (
    AgentIssue,
    AgentReceipt,
    AgentRequest,
    AgentStatus,
    AttractionRequest,
    AttractionResult,
    HotelRequest,
    HotelResult,
    RestaurantRequest,
    RestaurantResult,
    ResultT,
)
from backend.schemas.transport_quote import TransportQuote
from backend.services.conversation.conversation_store import ContextStorageError
from backend.services.observability.event_logging import bind_log_context, log_event
from backend.services.observability.usage import usage_attribution

logger = logging.getLogger("backend.graph.itinerary_workflow")
RequestT = TypeVar("RequestT", bound=AgentRequest)
AGENT_TASK_TIMEOUT_SECONDS = 420
_RETRYABLE_CODES = {"timeout", "rate_limit", "mcp_unavailable", "upstream_bad_response"}


def _identity(request: AgentRequest | AgentReceipt) -> tuple[str, str, int, str]:
    return request.run_id, request.request_id, request.attempt, request.agent


def make_receipt(
    receipt_type: type[AgentReceipt[ResultT]],
    request: AgentRequest,
    status: AgentStatus,
    *,
    data: ResultT | None = None,
    summary: str = "",
    warnings: list[str] | None = None,
    issues: list[AgentIssue] | None = None,
    transport_quote: TransportQuote | None = None,
) -> AgentReceipt[ResultT]:
    return receipt_type(
        run_id=request.run_id,
        request_id=request.request_id,
        attempt=request.attempt,
        agent=request.agent,
        status=status,
        data=data,
        summary=summary,
        warnings=warnings or [],
        issues=issues or [],
        transport_quote=transport_quote,
    )


def _outcome_receipt(
    receipt_type: type[AgentReceipt[ResultT]],
    request: AgentRequest,
    *,
    data: ResultT,
    confirmed_empty: bool,
    incomplete: bool,
    outcome: SelectionOutcome | RestaurantSearchOutcome | HotelSearchOutcome,
    warnings: list[str] | None = None,
) -> AgentReceipt[ResultT]:
    issues = outcome.issues
    status: AgentStatus
    if outcome.source == "unavailable":
        status = "failed"
        issues = [AgentIssue(code="agent_unavailable", message="Agent 或所需工具不可用")]
    elif data.has_results():
        status = "partial" if incomplete or issues else "success"
    elif confirmed_empty and not issues:
        status = "empty"
    else:
        status = "failed"
        issues = issues or [AgentIssue(code="no_verified_result", message="未获得可核验的查询结果")]
    return make_receipt(
        receipt_type,
        request,
        status,
        data=data if status != "failed" else None,
        summary=outcome.summary,
        warnings=[*outcome.warnings, *(warnings or [])],
        issues=issues,
    )


async def request_attractions(
    request: AttractionRequest, runner: Callable[..., Awaitable[SelectionOutcome]]
) -> AgentReceipt[AttractionResult]:
    outcome = await runner(
        request.city,
        request.interests,
        notes="\n".join(filter(None, (request.notes, request.follow_up))) or None,
        start_date=request.start_date,
        top_k=request.top_k,
    )
    located = {item.id: item for item in outcome.attractions if item.location is not None}
    missing = sum(item.location is None for item in outcome.attractions)
    ranked = outcome.ranking is not None and bool(outcome.ranking.items)
    return _outcome_receipt(
        AgentReceipt[AttractionResult],
        request,
        data=AttractionResult(
            ranking=outcome.ranking,
            attractions=list(located.values()),
            selection_id=outcome.selection_id,
            reclassified_restaurants=outcome.restaurants,
        ),
        confirmed_empty=outcome.ranking is not None and not ranked,
        incomplete=bool(missing or not located),
        outcome=outcome,
        warnings=[f"{missing} 个景点缺少坐标，未进入排程"] if missing else [],
    )


async def request_restaurants(
    request: RestaurantRequest, runner: Callable[..., Awaitable[RestaurantSearchOutcome]]
) -> AgentReceipt[RestaurantResult]:
    outcome = await runner(
        request.city, area=request.area, cuisines=request.cuisines,
        budget=request.budget, notes="\n".join(filter(None, (request.notes, request.follow_up))) or None,
    )
    return _outcome_receipt(
        AgentReceipt[RestaurantResult],
        request,
        data=RestaurantResult(restaurants=outcome.restaurants),
        confirmed_empty=outcome.confirmed_empty,
        incomplete=False,
        outcome=outcome,
    )


async def request_hotels(
    request: HotelRequest, runner: Callable[..., Awaitable[HotelSearchOutcome]]
) -> AgentReceipt[HotelResult]:
    if not request.anchors:
        return make_receipt(
            AgentReceipt[HotelResult],
            request,
            "skipped",
            issues=[AgentIssue(code="missing_anchors", message="没有可定位的入选景点")],
        )
    outcome = await runner(
        request.city,
        [anchor.model_dump(mode="json") for anchor in request.anchors],
        radius_meters=request.radius_meters,
        **({"follow_up": request.follow_up} if request.follow_up else {}),
    )
    return _outcome_receipt(
        AgentReceipt[HotelResult],
        request,
        data=HotelResult(hotels=outcome.hotels),
        confirmed_empty=outcome.confirmed_empty,
        incomplete=False,
        outcome=outcome,
    )


async def dispatch_agent(
    request: RequestT,
    receipt_type: type[AgentReceipt[ResultT]],
    invoke: Callable[[RequestT], Awaitable[AgentReceipt[ResultT]]],
    *,
    allow_retry: bool = True,
) -> AgentReceipt[ResultT]:
    """校验回执，明确的暂时性失败最多补跑一次。"""
    started = perf_counter()

    async def attempt(current: RequestT, timeout: float) -> AgentReceipt[ResultT]:
        attempt_started = perf_counter()
        fields = {"run_id": current.run_id, "agent_request_id": current.request_id, "agent": current.agent}
        log_event(logger, logging.INFO, "agent.dispatch.started", "开始执行 Agent 任务",
                  attempt=current.attempt, **fields)
        try:
            async with asyncio.timeout(timeout):
                with (
                    usage_attribution(**fields, attempt=current.attempt),
                    bind_log_context(**fields, attempt=current.attempt),
                ):
                    reply = await invoke(current)
            payload = reply.model_dump() if isinstance(reply, BaseModel) else reply
            receipt = receipt_type.model_validate(payload)
            if _identity(receipt) != _identity(current):
                receipt = make_receipt(
                    receipt_type, current, "failed",
                    issues=[AgentIssue(code="invalid_receipt", message="回执与发出的请求不匹配")],
                )
        except (ContextStorageError, asyncio.CancelledError) as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            log_event(
                logger, logging.INFO if cancelled else logging.ERROR,
                "agent.dispatch.completed", "Agent 任务中断",
                attempt=current.attempt, status="cancelled" if cancelled else "failed",
                error_code=type(exc).__name__, duration_ms=round((perf_counter() - attempt_started) * 1000, 2),
                **fields,
            )
            raise
        except Exception as exc:
            if isinstance(exc, (TimeoutError, TimeoutException, APITimeoutError)):
                issue = AgentIssue(code="timeout", message="子任务调用超时", retryable=True)
            elif isinstance(exc, RateLimitError):
                issue = AgentIssue(code="rate_limit", message="模型服务限流", retryable=True)
            elif isinstance(exc, ValidationError):
                issue = AgentIssue(code="invalid_receipt", message="子任务数据未通过协议校验")
            else:
                issue = AgentIssue(code="agent_failed", message=f"子任务异常（{type(exc).__name__}）")
                log_event(logger, logging.ERROR, "agent.dispatch.error", "Agent 任务发生异常",
                          attempt=current.attempt, error_code=type(exc).__name__, exc_info=True, **fields)
            receipt = make_receipt(receipt_type, current, "failed", issues=[issue])
        log_event(
            logger, logging.WARNING if receipt.status == "failed" else logging.INFO,
            "agent.dispatch.completed", "Agent 任务结束",
            attempt=current.attempt, status=receipt.status, issue_codes=[issue.code for issue in receipt.issues],
            duration_ms=round((perf_counter() - attempt_started) * 1000, 2), **fields,
        )
        return receipt

    receipt = await attempt(request, timeout=AGENT_TASK_TIMEOUT_SECONDS)
    remaining = AGENT_TASK_TIMEOUT_SECONDS - (perf_counter() - started)
    if allow_retry and receipt.status == "failed" and request.attempt == 1 and remaining > 0 and any(
        issue.retryable and issue.code in _RETRYABLE_CODES for issue in receipt.issues
    ):
        return await attempt(request.model_copy(update={"attempt": 2}), timeout=remaining)
    return receipt
