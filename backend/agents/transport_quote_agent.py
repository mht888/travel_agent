"""两个交通队友复用现有报价查询。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from time import monotonic

from backend.graph.itinerary.agent_dispatch import AGENT_TASK_TIMEOUT_SECONDS, make_receipt
from backend.schemas.agent_protocol import (
    AgentIssue,
    AgentReceipt,
    FlightTicketRequest,
    TrainTicketRequest,
    TransportTicketResult,
)
from backend.schemas.transport_quote import FlightQuote, TrainQuote, TransportProgress, TransportQuote
from backend.services.observability.event_logging import log_event
from backend.services.transport.transport_quote_options import flight_options, train_options
from backend.tools.transport import flight_web_tools, train_web_tools


logger = logging.getLogger(__name__)
MAX_VISITS = 3
_RETRY_HTTP = {429, 500, 502, 503, 504}
_FINISHED = {"ok", "no_results", "not_on_sale"}


def manual_lookup_quote(
    request: TrainTicketRequest | FlightTicketRequest, *, attempts: int = 0, error_code: str = "query_unfinished",
) -> TransportQuote:
    fields = {**request.query.model_dump(), "status": "unavailable", "attempts": attempts,
              "manual_lookup": True, "error_code": error_code}
    if isinstance(request, TrainTicketRequest):
        return TrainQuote(**fields, source_url=train_web_tools.build_train_search_url(request.query))
    return FlightQuote(**fields, source_url=flight_web_tools.build_search_url(request.query) or flight_web_tools.ENTRY)


def _failed(request: TrainTicketRequest | FlightTicketRequest, result: TransportQuote) -> AgentReceipt:
    label = "火车票" if request.agent == "train_ticket" else "机票"
    reason = result.error_code or result.status
    manual = manual_lookup_quote(request, attempts=result.attempts, error_code=reason)
    return make_receipt(
        AgentReceipt[TransportTicketResult], request, "failed",
        summary=f"{label}查询失败，请打开查询链接手动查看（{reason}）",
        issues=[AgentIssue(code=reason, message=f"{label}查询失败，请使用查询链接手动查看（{reason}）")],
        transport_quote=manual.model_copy(update={"status": result.status, "http_status": result.http_status}),
    )


def _with_quote(request: TrainTicketRequest | FlightTicketRequest, quote: TransportQuote) -> AgentReceipt:
    return make_receipt(
        AgentReceipt[TransportTicketResult], request, "success" if quote.status == "ok" else "empty",
        data=TransportTicketResult(quote=quote),
    )


def _retry_delay(retry_after: str | None, now: datetime, attempt: int) -> float:
    default = 5 * 2 ** (attempt - 1)
    if not retry_after:
        return default
    value = retry_after.strip()
    if value.isascii() and value.isdecimal():
        return max(default, int(value)) if len(value) <= 9 else AGENT_TASK_TIMEOUT_SECONDS + 1
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(default, (when - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return default


async def _visit_with_backoff(
    request: TrainTicketRequest | FlightTicketRequest,
    visit: Callable[[], Awaitable[tuple[TransportQuote, str | None]]],
    report: Callable[[TransportProgress], None] | None,
) -> AgentReceipt[TransportTicketResult]:
    deadline = monotonic() + AGENT_TASK_TIMEOUT_SECONDS
    for attempt in range(1, MAX_VISITS + 1):
        if report:
            report(TransportProgress(status="running", attempt=attempt))
        started = monotonic()
        result, retry_after = await visit()
        log_event(
            logger, logging.INFO if result.status in _FINISHED else logging.WARNING,
            "provider.call.completed", "交通查询结束",
            provider="qunar" if request.agent == "train_ticket" else "kayak", tool=request.agent,
            status=result.status, http_status=result.http_status, error_code=result.error_code,
            provider_attempt=attempt, duration_ms=round((monotonic() - started) * 1000, 2),
        )
        result = result.model_copy(update={"attempts": attempt})
        if result.status in _FINISHED:
            return _with_quote(request, result)
        if (result.error_code in {"access_restricted", "captcha_required"}
                or (result.http_status not in _RETRY_HTTP and result.status != "timeout")
                or attempt == MAX_VISITS):
            return _failed(request, result)

        now = datetime.now(timezone.utc)
        delay = _retry_delay(retry_after, now, attempt)
        if monotonic() + delay >= deadline:
            return _failed(request, result.model_copy(update={"error_code": "retry_after_too_long"}))
        if report:
            reason = f"http_{result.http_status}" if result.http_status in _RETRY_HTTP else result.status
            report(TransportProgress(status="retry_scheduled", attempt=attempt, reason=reason,
                                     retry_at=now + timedelta(seconds=delay)))
        await asyncio.sleep(delay)
    raise AssertionError("交通查询尝试次数无效")


async def request_train_ticket(
    request: TrainTicketRequest, *, report: Callable[[TransportProgress], None] | None = None,
) -> AgentReceipt[TransportTicketResult]:
    async def visit():
        payload = await train_web_tools.search_trains_web.ainvoke({"query": request.query.model_dump(mode="json")})
        status = payload["status"]
        options = train_options(payload.get("visible_text", "")) if status == "ok" else []
        error = payload.get("error_code")
        if status == "ok" and not options:
            status, error = "unavailable", "no_rankable_fare"
        quote = TrainQuote(
            **request.query.model_dump(), status=status, source_url=payload["source_url"],
            options=options, http_status=payload.get("http_status"), error_code=error,
        )
        return quote, payload.get("retry_after")

    return await _visit_with_backoff(request, visit, report)


async def request_flight_ticket(
    request: FlightTicketRequest, *, report: Callable[[TransportProgress], None] | None = None,
) -> AgentReceipt[TransportTicketResult]:
    async def visit():
        result = await flight_web_tools.run_flight_search(request.query, headless=True)
        status, error = result.status, result.error_code
        options = flight_options(result.excerpts) if status == "ok" else []
        if status == "ok" and not options:
            status, error = "unavailable", "no_rankable_fare"
        quote = FlightQuote(
            **request.query.model_dump(), status=status, source_url=result.source_url,
            options=options, http_status=result.page_http_status, error_code=error,
        )
        return quote, result.retry_after

    if not flight_web_tools.build_search_url(request.query):
        return _failed(request, manual_lookup_quote(request, error_code="airport_code_required"))
    return await _visit_with_backoff(request, visit, report)
