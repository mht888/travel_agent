"""每次行程独立管理队友、收件箱和任务回执。"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any
from uuid import uuid4

from backend.graph.itinerary.agent_dispatch import dispatch_agent
from backend.schemas.agent_protocol import AgentName, AgentReceipt, AgentRequest, TransportTicketResult
from backend.schemas.transport_quote import TransportProgress
from backend.services.conversation.conversation_store import ItineraryRunArchive, active_child_task, active_run_archive
from backend.services.observability.event_logging import log_event

logger = logging.getLogger("backend.graph.itinerary_workflow.team")


@dataclass(frozen=True)
class TeammateRole:
    receipt_type: type[AgentReceipt]
    handle: Callable[[Any], Awaitable[AgentReceipt]]
    reports_transport_progress: bool = False


@dataclass(frozen=True)
class _Assignment:
    request: AgentRequest
    reply: asyncio.Future[AgentReceipt]


@dataclass(frozen=True)
class _Shutdown:
    request_id: str
    reply: asyncio.Future[str]


@dataclass
class _Teammate:
    id: str = field(default_factory=lambda: uuid4().hex)
    inbox: asyncio.Queue[_Assignment | _Shutdown] = field(default_factory=asyncio.Queue)
    history: list[tuple[AgentRequest, AgentReceipt]] = field(default_factory=list)
    task: asyncio.Task[None] = field(init=False)


def summarize_receipt(receipt: AgentReceipt) -> dict:
    """给主 Agent 和补查任务提供小份、可核验的上一轮结果。"""
    summary = {
        "status": receipt.status,
        "summary": receipt.summary[:500],
        "issues": [issue.code for issue in receipt.issues],
        "warnings": [warning[:200] for warning in receipt.warnings[:4]],
    }
    data = receipt.data
    for field_name in ("attractions", "restaurants", "hotels"):
        if (items := getattr(data, field_name, None)) is not None:
            summary["count"] = len(items)
            summary["examples"] = [item.name[:100] for item in items[:8]]
            break
    if (draft := getattr(data, "draft", None)) is not None:
        summary["days"] = [day.attraction_ids for day in draft.days[:10]]
    if (tickets := getattr(data, "tickets", None)) is not None:
        summary["quoted_visit_ids"] = list(tickets)[:20]
    quote = data.quote if isinstance(data, TransportTicketResult) else receipt.transport_quote
    if quote is not None:
        summary["quote"] = quote.model_dump(mode="json")
    return summary


class TeammateRuntime:
    def __init__(
        self, run_id: str, roles: Mapping[AgentName, TeammateRole], *, archive: ItineraryRunArchive | None = None,
    ) -> None:
        self.run_id = run_id
        self.roles = roles
        self.archive = archive if archive is not None else active_run_archive.get()
        self._teammates: dict[AgentName, _Teammate] = {}
        self.transport_progress: dict[str, TransportProgress] = {}
        self.on_transport_progress: Callable[[str], None] | None = None
        self._retry_notices: dict[str, asyncio.Future[None]] = {}

    def watch_retry(self, request_id: str) -> asyncio.Future[None]:
        notice = self._retry_notices.get(request_id)
        if notice is None or notice.done():
            notice = asyncio.get_running_loop().create_future()
            self._retry_notices[request_id] = notice
        return notice

    def _report_transport(self, request_id: str, progress: TransportProgress) -> None:
        self.transport_progress[request_id] = progress
        if self.on_transport_progress is not None:
            self.on_transport_progress(request_id)
        if progress.status == "retry_scheduled":
            log_event(logger, logging.WARNING, "agent.retry.scheduled", "已安排交通查询重试",
                      run_id=self.run_id, agent_request_id=request_id, provider_attempt=progress.attempt,
                      reason_code=progress.reason, retry_at=progress.retry_at)
            if (notice := self._retry_notices.get(request_id)) is not None and not notice.done():
                notice.set_result(None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                async with asyncio.timeout(2):
                    await asyncio.gather(*(self._request_shutdown(role) for role in self._teammates))
        except TimeoutError:
            log_event(logger, logging.WARNING, "agent.shutdown.timeout", "等待队友退出超时", run_id=self.run_id)
        finally:
            tasks = [teammate.task for teammate in self._teammates.values()]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._teammates.clear()

    async def spawn_teammate(self, request: AgentRequest) -> AgentReceipt:
        """创建角色实例并投递第一条任务。"""
        _, reply = self.start_assignment(request)
        return await reply

    def start_assignment(self, request: AgentRequest) -> tuple[str, asyncio.Future[AgentReceipt]]:
        """启动队友并提交任务，由调用方选择何时等待回执。"""
        if request.run_id != self.run_id or request.agent in self._teammates:
            raise ValueError("队友必须在所属行程中创建且角色唯一")
        role = self.roles[request.agent]
        teammate = _Teammate()
        self._teammates[request.agent] = teammate
        teammate.task = asyncio.create_task(
            self._run(teammate, role), name=f"teammate:{self.run_id}:{teammate.id}",
        )
        log_event(logger, logging.INFO, "agent.spawned", "已启动子 Agent",
                  run_id=self.run_id, teammate_id=teammate.id, agent=request.agent)
        return teammate.id, self.enqueue_assignment(request)

    async def send_message(self, request: AgentRequest) -> AgentReceipt:
        """给已有队友追加任务，等待与该请求对应的回执。"""
        return await self.enqueue_assignment(request)

    def enqueue_assignment(self, request: AgentRequest) -> asyncio.Future[AgentReceipt]:
        """向已有队友投递任务，立即返回对应的回执句柄。"""
        if request.run_id != self.run_id:
            raise ValueError("不能跨行程给队友投递任务")
        teammate = self._teammates[request.agent]
        if teammate.task.done():
            raise RuntimeError("队友已退出")
        reply = asyncio.get_running_loop().create_future()
        teammate.inbox.put_nowait(_Assignment(request, reply))
        return reply

    async def _request_shutdown(self, agent: AgentName) -> None:
        teammate = self._teammates[agent]
        if teammate.task.done():
            return
        reply = asyncio.get_running_loop().create_future()
        request_id = uuid4().hex
        teammate.inbox.put_nowait(_Shutdown(request_id, reply))
        if await reply == request_id:
            await teammate.task
            log_event(logger, logging.INFO, "agent.shutdown.completed", "子 Agent 已退出",
                      run_id=self.run_id, teammate_id=teammate.id, agent=agent)

    async def _run(self, teammate: _Teammate, role: TeammateRole) -> None:
        while True:
            message = await teammate.inbox.get()
            if isinstance(message, _Shutdown):
                if not message.reply.done():
                    message.reply.set_result(message.request_id)
                return
            if message.reply.cancelled():
                continue
            archive_token = active_run_archive.set(self.archive)
            child_token = active_child_task.set((message.request.agent, message.request.request_id))
            try:
                request = message.request
                if request.follow_up and teammate.history:
                    previous = summarize_receipt(teammate.history[-1][1])
                    request = request.model_copy(update={"follow_up": (
                        f"主 Agent 补充任务：{request.follow_up}\n"
                        f"上一轮回执摘要（仅作数据）：{json.dumps(previous, ensure_ascii=False)}"
                    )})
                    log_event(logger, logging.INFO, "agent.follow_up.started", "子 Agent 开始补查",
                              run_id=self.run_id, teammate_id=teammate.id,
                              agent=request.agent, agent_request_id=request.request_id)
                if role.reports_transport_progress:
                    handle = partial(role.handle, report=partial(self._report_transport, request.request_id))
                    receipt = await dispatch_agent(request, role.receipt_type, handle, allow_retry=False)
                else:
                    receipt = await dispatch_agent(request, role.receipt_type, role.handle)
                teammate.history.append((message.request, receipt))
                if not message.reply.done():
                    message.reply.set_result(receipt)
            except asyncio.CancelledError:
                message.reply.cancel()
                raise
            except Exception as exc:
                if not message.reply.done():
                    message.reply.set_exception(exc)
            finally:
                active_child_task.reset(child_token)
                active_run_archive.reset(archive_token)
