"""旅行 Agent 的终端和 FastAPI 入口。

终端（在 travel_agent/ 目录下）：
    uv run python -m backend.main
HTTP 服务：
    uv run uvicorn backend.main:app --reload
文档：
    http://127.0.0.1:8000/docs
"""

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.errors import ServerErrorMiddleware

from backend.api.fx import router as fx_router
from backend.api.health import router as health_router
from backend.api.trip import plan_router
from backend.api.trip import requirements_router
from backend.api.trip import restaurant_router
from backend.api.trip import router as trip_router
from backend.config import get_settings
from backend.errors import TravelAgentError
from backend.services.observability.event_logging import RequestLoggingMiddleware, configure_event_logging, log_event
from backend.scheduler import build_scheduler, run_startup_catch_up
from backend.tools.mcp.bocha_mcp_tools import close_bocha_mcp_client
from backend.tools.mcp.gaode_mcp_tools import close_gaode_mcp_client

logger = logging.getLogger(__name__)


async def _close_mcp_clients() -> None:
    try:
        await close_bocha_mcp_client()
    finally:
        await close_gaode_mcp_client()


def create_app() -> FastAPI:
    """应用工厂。测试里可以创建独立实例，避免状态串味。"""
    settings = get_settings()
    configure_event_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """启动汇率定时任务和启动补偿，退出时关闭调度器。"""
        scheduler = None
        catch_up_task: asyncio.Task | None = None

        if settings.fx_schedule_enabled:
            scheduler = build_scheduler()
            scheduler.start()
            app.state.fx_scheduler = scheduler
            # 不阻塞启动：服务 6 点没运行时靠这次补偿把数据补齐
            catch_up_task = asyncio.create_task(run_startup_catch_up())
            logger.info(
                "汇率定时任务已启动：每天 %02d:%02d %s",
                settings.fx_refresh_hour,
                settings.fx_refresh_minute,
                settings.fx_timezone,
            )

        try:
            yield
        finally:
            if catch_up_task is not None and not catch_up_task.done():
                catch_up_task.cancel()
                with suppress(asyncio.CancelledError):
                    await catch_up_task
            if scheduler is not None:
                scheduler.shutdown(wait=False)
                app.state.fx_scheduler = None
            await _close_mcp_clients()

    app = FastAPI(
        title=settings.app_name,
        description="智能旅行规划 Agent（第一阶段：Mock 数据 + 基础接口）",
        version="0.1.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    app.include_router(health_router, prefix=settings.api_prefix)
    app.include_router(fx_router, prefix=settings.api_prefix)
    app.include_router(trip_router, prefix=settings.api_prefix)
    app.include_router(restaurant_router, prefix=settings.api_prefix)
    app.include_router(requirements_router, prefix=settings.api_prefix)
    app.include_router(plan_router, prefix=settings.api_prefix)

    @app.exception_handler(TravelAgentError)
    async def handle_travel_agent_error(
        request: Request, exc: TravelAgentError
    ) -> JSONResponse:
        """业务异常统一成 {"error": {"code", "message"}}，前端只依赖这一种形状。"""
        log_event(logger, logging.WARNING, "http.business_error", "请求触发业务异常", error_code=exc.code)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """兜底异常。prod 不返回细节，避免泄漏内部实现。"""
        trace_id = getattr(request.state, "trace_id", None)
        message = str(exc) if settings.debug else "服务器内部错误"
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": message}},
            headers={"X-Request-ID": trace_id} if trace_id else None,
        )

    # Keep error responses inside the request trace, including Starlette debug responses.
    app.add_middleware(ServerErrorMiddleware, handler=handle_unexpected_error, debug=settings.debug)
    app.add_middleware(RequestLoggingMiddleware)

    return app


app = create_app()


async def _run_terminal() -> None:
    from backend.terminal import run_terminal

    try:
        await run_terminal(app, api_prefix=get_settings().api_prefix)
    finally:
        await _close_mcp_clients()


if __name__ == "__main__":
    try:
        asyncio.run(_run_terminal())
    except KeyboardInterrupt:
        print("\n已退出。")
