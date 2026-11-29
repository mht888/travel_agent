"""按一次行程记录模型用量和外部请求数。"""

import logging
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

from backend.config import ModelPrices, get_settings
from backend.services.observability.event_logging import log_event

_BEIJING = ZoneInfo("Asia/Shanghai")
_MILLION = Decimal(1_000_000)
logger = logging.getLogger(__name__)


def _price_band(started_at: datetime, prices: ModelPrices) -> str | None:
    local = started_at.astimezone(ZoneInfo(prices.timezone))
    clock = local.time()
    if not any(
        start <= clock < end if start < end else clock >= start or clock < end
        for start, end in prices.peak_windows
    ):
        return "off_peak"
    if prices.peak_weekdays_only and local.weekday() >= 5:
        return "off_peak"
    if not prices.exclude_china_holidays:
        return "peak"
    try:
        from chinese_calendar import is_holiday

        return "off_peak" if is_holiday(local.date()) else "peak"
    except (ImportError, NotImplementedError):
        # 节假日日历尚未覆盖该年份，避免把法定假日按高峰计费。
        return None


@dataclass(frozen=True)
class UsageAttribution:
    agent: str = "request"
    execution_path: str = "request"
    run_id: str | None = None
    agent_request_id: str | None = None
    attempt: int | None = None
    stage: str | None = None


_attribution = ContextVar("usage_attribution", default=UsageAttribution())


def model_usage_provider(base_url: str | None) -> str:
    host = urlsplit(base_url).hostname if base_url else "api.openai.com"
    if host == "api.deepseek.com":
        return "deepseek"
    if host == "api.openai.com":
        return "openai"
    return "openai_compatible"


@contextmanager
def usage_attribution(**changes: str | int | None) -> Iterator[None]:
    token = _attribution.set(replace(_attribution.get(), **changes))
    try:
        yield
    finally:
        _attribution.reset(token)


@dataclass(frozen=True)
class ModelUsageRecord:
    call_id: str
    stage: str
    model: str
    started_at: str
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    price_band: str | None
    estimated_cost_cny: Decimal | None
    provider: str | None = None
    status: str = "ok"
    attribution: UsageAttribution = field(default_factory=UsageAttribution)


class UsageCollector:
    def __init__(self, trace_id: str, model_prices: Mapping[str, ModelPrices] | None = None) -> None:
        self.trace_id = trace_id
        configured_prices = get_settings().llm_model_prices if model_prices is None else model_prices
        self._model_prices = {name.casefold(): prices for name, prices in configured_prices.items()}
        self._records: dict[str, ModelUsageRecord] = {}
        self._pending: dict[str, tuple[str, str, str | None, datetime, float, UsageAttribution]] = {}
        self._requests: Counter[str] = Counter()
        self._lock = Lock()

    def record(
        self, *, call_id: str, stage: str, model: str, started_at: datetime,
        usage: Mapping | None, fallback_usage: Mapping | None = None,
        provider: str | None = None, status: str = "ok", attribution: UsageAttribution | None = None,
        duration_ms: float | None = None,
    ) -> ModelUsageRecord:
        raw = usage or {}
        normalized = fallback_usage or {}
        input_tokens = raw.get("prompt_tokens", normalized.get("input_tokens"))
        output_tokens = raw.get("completion_tokens", normalized.get("output_tokens"))
        total_tokens = raw.get("total_tokens", normalized.get("total_tokens"))
        cached = raw.get("prompt_cache_hit_tokens")
        if cached is None:
            cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is None:
            cached = (normalized.get("input_token_details") or {}).get("cache_read")
        if cached is None and input_tokens is not None:
            misses = raw.get("prompt_cache_miss_tokens")
            if isinstance(misses, int) and 0 <= misses <= input_tokens:
                cached = input_tokens - misses
        if input_tokens is not None and output_tokens is not None and total_tokens is None:
            total_tokens = input_tokens + output_tokens

        prices = self._model_prices.get(model.casefold())
        band = _price_band(started_at, prices) if prices is not None else None
        rates = None if prices is None or band is None else (prices.peak if band == "peak" else prices.off_peak)
        cost = None
        if (
            rates is not None
            and isinstance(input_tokens, int) and input_tokens >= 0
            and isinstance(output_tokens, int) and output_tokens >= 0
        ):
            if not input_tokens or rates.cached_input is None or rates.cached_input == rates.input:
                cost = (input_tokens * rates.input + output_tokens * rates.output) / _MILLION
            elif isinstance(cached, int) and 0 <= cached <= input_tokens:
                cost = (cached * rates.cached_input + (input_tokens - cached) * rates.input
                        + output_tokens * rates.output) / _MILLION
        record = ModelUsageRecord(
            call_id, stage, model, started_at.astimezone(_BEIJING).isoformat(),
            input_tokens, cached, output_tokens, total_tokens, band, cost,
            provider, status, attribution or _attribution.get(),
        )
        with self._lock:
            self._pending.pop(call_id, None)
            if existing := self._records.get(call_id):
                return existing
            self._records[call_id] = record
        if duration_ms is not None:
            log_event(
                logger, logging.WARNING if status == "error" else logging.INFO,
                "provider.call.completed", "模型调用结束",
                trace_id=self.trace_id, provider=provider, model=model, stage=stage, call_id=call_id,
                agent=record.attribution.agent, status=status, duration_ms=duration_ms,
            )
        return record

    def start_model_call(self, call_id: str, stage: str, model: str, provider: str | None) -> None:
        attribution = _attribution.get()
        started_at = datetime.now(timezone.utc)
        with self._lock:
            if call_id not in self._records:
                self._pending.setdefault(
                    call_id, (attribution.stage or stage, model, provider, started_at, perf_counter(), attribution),
                )

    def finish_model_call(
        self, call_id: str, *, model: str | None = None, usage: Mapping | None = None,
        fallback_usage: Mapping | None = None, status: str = "ok",
    ) -> None:
        with self._lock:
            pending = self._pending.get(call_id)
        if pending is None:
            return
        stage, requested_model, provider, started_at, started, attribution = pending
        self.record(
            call_id=call_id, stage=stage, model=model or requested_model, started_at=started_at,
            usage=usage, fallback_usage=fallback_usage, provider=provider, status=status, attribution=attribution,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )

    def count_request(self, provider: str) -> None:
        with self._lock:
            self._requests[provider] += 1

    def summary(self, *, include_details: bool = True) -> dict:
        with self._lock:
            records = list(self._records.values())
            requests = {provider: self._requests[provider] for provider in ("bocha_mcp", "gaode_mcp")}
            requests.update(self._requests)
            for call_id, (stage, model, provider, started_at, _, attribution) in self._pending.items():
                records.append(ModelUsageRecord(
                    call_id, stage, model, started_at.astimezone(_BEIJING).isoformat(),
                    None, None, None, None, None, None, provider, "incomplete", attribution,
                ))

        def totals(rows: list[ModelUsageRecord]) -> dict:
            return {
                "model_calls": len(rows),
                "input_tokens": sum(row.input_tokens or 0 for row in rows),
                "cached_input_tokens": sum(row.cached_input_tokens or 0 for row in rows),
                "output_tokens": sum(row.output_tokens or 0 for row in rows),
                "total_tokens": sum(row.total_tokens or 0 for row in rows),
                "known_estimated_cost_cny": sum(
                    (row.estimated_cost_cny for row in rows if row.estimated_cost_cny is not None),
                    Decimal(0),
                ),
                "calls_missing_usage": sum(row.input_tokens is None or row.output_tokens is None for row in rows),
                "calls_missing_cost": sum(row.estimated_cost_cny is None for row in rows),
            }

        def grouped(key: Callable[[ModelUsageRecord], str]) -> dict:
            groups: dict[str, list[ModelUsageRecord]] = {}
            for record in records:
                groups.setdefault(key(record), []).append(record)
            return {name: totals(rows) for name, rows in groups.items()}

        summary = {
            "trace_id": self.trace_id,
            **totals(records),
            "by_stage": grouped(lambda record: record.stage),
            "by_agent": grouped(lambda record: record.attribution.agent),
            "by_execution_path": grouped(lambda record: record.attribution.execution_path),
            "external_requests": requests,
        }
        if include_details:
            details = []
            for record in records:
                detail = asdict(record)
                attribution = detail.pop("attribution")
                attribution.pop("stage")
                detail.update(attribution)
                details.append(detail)
            summary["model_calls_detail"] = details
        return summary


active_usage: ContextVar[UsageCollector | None] = ContextVar("active_usage", default=None)


@contextmanager
def usage_scope(trace_id: str | None = None) -> Iterator[UsageCollector]:
    if collector := active_usage.get():
        yield collector
        return
    collector = UsageCollector(trace_id or uuid4().hex)
    token = active_usage.set(collector)
    try:
        yield collector
    finally:
        active_usage.reset(token)


def count_external_request(provider: str) -> None:
    if collector := active_usage.get():
        collector.count_request(provider)
