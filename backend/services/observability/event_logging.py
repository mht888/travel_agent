"""Structured operational events stored locally as JSON Lines."""

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from traceback import extract_tb
from uuid import UUID, uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOG_ROOT = Path(__file__).resolve().parents[3] / "logs"
_RANKING_EVENT_PREFIX = "attraction_ranking."
_context: ContextVar[dict[str, str | int]] = ContextVar("event_log_context", default={})
_event_logger = logging.getLogger("backend.events")
_minimum_level = logging.INFO


class _JsonLinesHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            fields = record.event_fields
            session_id = fields.get("session_id")
            directory = LOG_ROOT / "sessions" / str(UUID(session_id)) if session_id else LOG_ROOT / "service"
            filename = "attraction_ranking.jsonl" if record.event_name.startswith(_RANKING_EVENT_PREFIX) else "events.jsonl"
            path = directory / filename
            event = {
                "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "level": record.levelname,
                "logger": record.event_source,
                "event": record.event_name,
                "message": record.getMessage(),
                **fields,
            }
            if record.exc_info:
                event["stack"] = [
                    {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                    for frame in extract_tb(record.exc_info[2])
                ]
            line = json.dumps(event, ensure_ascii=False, allow_nan=False, default=str)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("ab", buffering=0) as stream:
                stream.write((line + "\n").encode("utf-8"))
        except (OSError, TypeError, ValueError):
            self.handleError(record)


_event_logger.addHandler(_JsonLinesHandler())
_event_logger.propagate = False
_event_logger.setLevel(logging.DEBUG)


def configure_event_logging(level: str) -> None:
    global _minimum_level
    _minimum_level = logging.getLevelName(level)


def current_trace_id() -> str | None:
    trace_id = _context.get().get("trace_id")
    return trace_id if isinstance(trace_id, str) else None


@contextmanager
def bind_log_context(**fields: str | int) -> Iterator[None]:
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def log_event(
    logger: logging.Logger, level: int, event: str, message: str, *, exc_info: bool = False, **fields,
) -> None:
    if level < _minimum_level and event != "itinerary.completed" and not event.startswith(_RANKING_EVENT_PREFIX):
        return
    _event_logger.log(
        level, message, exc_info=exc_info,
        extra={"event_name": event, "event_source": logger.name, "event_fields": {**_context.get(), **fields}},
    )


@contextmanager
def observe_provider_call(logger: logging.Logger, provider: str, tool: str) -> Iterator[None]:
    started = perf_counter()
    status = "ok"
    error_code = None
    try:
        yield
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as exc:
        status = "failed"
        error_code = type(exc).__name__
        raise
    finally:
        log_event(
            logger, logging.WARNING if status == "failed" else logging.INFO,
            "provider.call.completed", "外部工具调用结束", provider=provider, tool=tool,
            status=status, error_code=error_code, duration_ms=round((perf_counter() - started) * 1000, 2),
        )


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        trace_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["trace_id"] = trace_id
        started = perf_counter()
        status_code = None
        error_code = None

        async def send_response(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = trace_id
            await send(message)

        with bind_log_context(trace_id=trace_id):
            try:
                await self.app(scope, receive, send_response)
            except asyncio.CancelledError:
                error_code = "cancelled"
                raise
            except Exception as exc:
                error_code = type(exc).__name__
                fields = {key: state[key] for key in ("session_id", "turn_id") if key in state}
                log_event(_event_logger, logging.ERROR, "http.unhandled_error", "请求发生未处理异常",
                          error_code=error_code, exc_info=True, **fields)
                raise
            finally:
                fields = {key: state[key] for key in ("session_id", "turn_id") if key in state}
                route = getattr(scope.get("route"), "path", None)
                if status_code is None and error_code not in (None, "cancelled"):
                    status_code = 500
                level = logging.ERROR if status_code is not None and status_code >= 500 else logging.INFO
                log_event(
                    _event_logger, level,
                    "http.request.completed", "HTTP 请求结束",
                    method=scope["method"], route=route, status_code=status_code,
                    duration_ms=round((perf_counter() - started) * 1000, 2), error_code=error_code, **fields,
                )
