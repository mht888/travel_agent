"""工具注册表测试：profile 一致性、开关过滤、提示词渲染。

只做静态校验和本地构建，不发起任何网络请求：
    - 每个 profile 引用的名字都必须在 TOOL_SPECS 里注册；
    - 关闭 MCP 开关时，提示词与 build_tools 的结果同时少掉对应工具；
    - Agent 提示词里的「可用工具」来自注册表，而不是手写字符串。
"""

from __future__ import annotations

import pytest

from backend.agents.attraction_selection_agent import build_selection_system_prompt
from backend.agents.fx_agent import build_system_prompt as build_fx_prompt
from backend.tools.registry import (
    TOOL_PROFILES,
    TOOL_SPECS,
    ToolContext,
    build_tools,
    get_profile_tools,
    profile_specs,
    render_tool_block,
)


class _FakeSettings:
    """只实现本测试用到的工具配置。"""

    def __init__(
        self,
        *,
        gaode_maps_enabled: bool = False,
        gaode_maps_ak: str | None = None,
        bocha_mcp_enabled: bool = False,
        bocha_apikey: str | None = None,
    ) -> None:
        self.gaode_maps_enabled = gaode_maps_enabled
        self.gaode_maps_ak = gaode_maps_ak
        self.bocha_mcp_enabled = bocha_mcp_enabled
        self.bocha_apikey = bocha_apikey


def _ctx(**overrides) -> ToolContext:
    defaults = {"settings": _FakeSettings()}
    defaults.update(overrides)
    return ToolContext(**defaults)


def test_every_profile_name_is_registered() -> None:
    for profile, names in TOOL_PROFILES.items():
        for name in names:
            assert name in TOOL_SPECS, f"{profile} 引用了未注册的工具 {name}"


def test_profile_has_no_duplicate_names() -> None:
    for profile, names in TOOL_PROFILES.items():
        assert len(names) == len(set(names)), f"{profile} 有重复工具"


def test_disabled_mcp_tools_are_filtered_from_specs() -> None:
    disabled = profile_specs("hotel_search", _ctx())
    disabled_names = {spec.name for spec in disabled}
    assert not disabled_names
    assert "gaode_mcp" not in disabled_names
    assert "mcp_web_search" not in disabled_names

    enabled_settings = _FakeSettings(
        gaode_maps_enabled=True,
        gaode_maps_ak="test-key",
        bocha_mcp_enabled=True,
        bocha_apikey="test-key",
    )
    enabled_names = {
        spec.name for spec in profile_specs("hotel_search", _ctx(settings=enabled_settings))
    }
    assert "gaode_mcp" in enabled_names
    assert "mcp_web_search" in enabled_names


def test_build_tools_keeps_requested_order() -> None:
    tools = build_tools(["get_weather", "search_attractions"], _ctx())
    assert [tool.name for tool in tools] == ["get_weather", "search_attractions"]


def test_build_tools_rejects_unknown_name() -> None:
    with pytest.raises(KeyError):
        build_tools(["no_such_tool"], _ctx())


def test_flight_tool_is_available_by_name(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from backend.tools.transport import flight_web_tools
    from backend.tools.transport.flight_web_tools import FlightQuery, FlightSearchResult

    ctx = _ctx(settings=SimpleNamespace(openai_api_key="test-key"))
    [flight_tool] = build_tools(["search_flights_web"], ctx)
    assert flight_tool is flight_web_tools.search_flights_web

    search = AsyncMock(return_value=FlightSearchResult(status="ok", excerpts=["HK$2,171"]))
    monkeypatch.setattr(flight_web_tools, "run_flight_search", search)
    query = {"origin": "HKG", "destination": "KIX", "departure": "2026-12-10"}
    result = asyncio.run(flight_tool.ainvoke({"query": query}))
    assert result["excerpts"] == ["HK$2,171"]
    search.assert_awaited_once_with(FlightQuery.model_validate(query))


@pytest.mark.parametrize(
    "http_status,body_text,expected_status",
    [(200, "V106\n¥\n254.5 起", "ok"), (200, "暂未开售", "not_on_sale"), (403, "", "blocked")],
)
def test_train_tool_is_available_by_name(monkeypatch, http_status, body_text, expected_status) -> None:
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from urllib.parse import parse_qs, urlsplit

    import playwright.async_api

    from backend.tools.transport import train_web_tools

    body = SimpleNamespace(inner_text=AsyncMock(return_value=body_text))
    response = SimpleNamespace(ok=http_status == 200, status=http_status)
    page = SimpleNamespace(set_viewport_size=AsyncMock(), locator=lambda _: body)

    async def goto(url, **kwargs):
        page.url = url
        return response

    page.goto = goto

    @asynccontextmanager
    async def open_page(**kwargs):
        yield page

    monkeypatch.setattr(train_web_tools, "open_browser_page", open_page)
    monkeypatch.setattr(
        playwright.async_api, "expect", lambda _: SimpleNamespace(to_have_text=AsyncMock()),
    )

    [train_tool] = build_tools(["search_trains_web"], _ctx())
    query = {"origin": "深圳", "destination": "北京", "departure": "2026-11-29"}
    result = asyncio.run(train_tool.ainvoke({"query": query}))

    assert parse_qs(urlsplit(page.url).query) == {
        "isStudentSearch": ["false"], "isOnlyGaotieDongche": ["false"],
        "dep": ["深圳"], "fromPage": ["geo_main_search"], "arr": ["北京"],
        "date": ["2026-11-29"], "bd_source": ["qunar_geo_search"],
    }
    assert result["status"] == expected_status
    assert result["visible_text"] == body_text
    assert result["source_url"] == page.url


def test_prompt_tools_match_bound_tools() -> None:
    """关闭 MCP 后，提示词里的工具清单必须与真正 bind 的工具一致。"""
    ctx = _ctx(gaode_mcp_caller=object())
    prompt_names = {spec.name for spec in profile_specs("hotel_search", ctx)}
    bound_names = {tool.name for tool in get_profile_tools("hotel_search", ctx)}
    assert prompt_names == bound_names


def test_attraction_selection_profile_uses_web_search_extract_and_rank() -> None:
    assert TOOL_PROFILES["attraction_selection"] == (
        "mcp_web_search",
        "extract_web_places",
        "rank_attraction_pool",
    )


def test_selection_prompt_renders_tools_from_registry() -> None:
    prompt = build_selection_system_prompt(
        "南宁",
        ["自然", "历史"],
        tools=[
            "mcp_web_search",
            "extract_web_places",
            "rank_attraction_pool",
        ],
    )
    content = prompt.content

    assert "mcp_web_search" in content
    assert "extract_web_places" in content
    assert "rank_attraction_pool" in content
    # 描述来自注册表的 prompt_hint，而不是旧的手写文案
    assert "按兴趣检索城市地点线索" in content
    assert "从博查网页结果中抽取地点" in content
    assert "按兴趣对候选池排序" in content
    assert "只调用上面列出的工具" in content
    # 网页链路启用时不再引导调用百度候选池
    assert "search_attraction_pool" not in content
    # 每个兴趣只允许一种网页检索写法
    assert "南宁 自然 景点 推荐" in content
    assert "南宁 历史 景点 推荐" in content
    assert "好去处" not in content
    assert "必去" not in content


def test_fx_prompt_renders_all_fx_tools() -> None:
    content = build_fx_prompt()
    for name in TOOL_PROFILES["fx"]:
        assert name in content


def test_render_tool_block_accepts_names_and_tools() -> None:
    from_hints = render_tool_block(["get_weather"])
    assert from_hints == "- get_weather：查询城市天气"

    tools = build_tools(["get_weather"], _ctx())
    assert render_tool_block(tools) == from_hints
