"""城市 / 区域 → 美食类别 → 餐厅 → 商家核实 的 Agent 工作流。

    START → agent ──(有 tool_calls)──▶ tools ──▶ agent
              │
              (无 tool_calls)
              ▼
           finalize → END

收口节点只做两件事：
    1. 从所有成功的 gaode_mcp.around_search（poi_kind=restaurant）结果里抽餐厅，
       按 id 去重并转成 Restaurant schema（Python 对齐，不靠 LLM 输出字段）；
    2. 把 Agent 最后一段文字作为美食与餐厅分析摘要。

这样即使 LLM 在文字里写错餐厅名或价格，也不会污染结构化结果。
"""

import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import islice, zip_longest
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from backend.agents.restaurant_agent import (
    RESTAURANTS_PER_KEYWORD,
    build_restaurant_system_prompt,
    create_restaurant_agent,
)
from backend.graph.agent_tool_feedback import (
    confirmed_empty_search,
    successful_tool_payloads,
    tool_issues,
)
from backend.graph.nodes import create_agent_node, create_tool_node
from backend.graph.restaurant_state import RestaurantSearchState
from backend.schemas.agent_protocol import AgentIssue
from backend.schemas.common import Money
from backend.schemas.restaurant import Restaurant
from backend.services.places.restaurant_assembly import restaurant_from_summary
from backend.tools.mcp.gaode_mcp_tools import RestaurantSummary
from backend.tools.registry import ToolContext, build_tools

logger = logging.getLogger(__name__)

_RESTAURANT_TOOL = "gaode_mcp"
_RESTAURANT_ACTION = "around_search"
_RESTAURANT_POI_KIND = "restaurant"
_RESTAURANT_TOOL_NAMES = (
    "gaode_mcp",
    "mcp_web_search",
)
_DISCOVERY_TOOL = "mcp_web_search"
# 四个阶段都要检索，轮次比酒店更多，同时保留跑飞保护
_RECURSION_LIMIT = 50


def should_continue(
    state: RestaurantSearchState,
) -> Literal["tools", "finalize"]:
    """最后一条 AI 消息还有 tool_calls 就继续执行工具。"""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "finalize"


# ---------------------------- 结果解析 ----------------------------


def _coerce_payload(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except (TypeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None
    return None


def _last_ai_summary(messages: Sequence[BaseMessage]) -> str | None:
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        if getattr(message, "tool_calls", None):
            continue
        content = message.content
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


def _restaurants_from_messages(
    messages: Sequence[BaseMessage],
    *,
    city: str,
) -> list[Restaurant]:
    """按关键词去重，再从各商圈轮流取门店。"""
    by_keyword: dict[str, dict[str, tuple[RestaurantSummary, str]]] = defaultdict(dict)

    def order(summary: RestaurantSummary) -> tuple[float, float, str]:
        return (
            -(summary.rating if summary.rating is not None else -1),
            summary.distance_meters if summary.distance_meters is not None else float("inf"),
            summary.id,
        )

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if message.name != _RESTAURANT_TOOL:
            continue
        payload = _coerce_payload(message.artifact) or _coerce_payload(message.content)
        if payload is None or not payload.get("ok"):
            continue
        if payload.get("action") != _RESTAURANT_ACTION:
            continue
        if payload.get("poi_kind") != _RESTAURANT_POI_KIND:
            continue
        keyword = str(payload.get("keywords") or "餐厅").strip().lower() or "餐厅"
        center = payload.get("center")
        search_area = ""
        if isinstance(center, dict):
            lat, lng = center.get("latitude"), center.get("longitude")
            if isinstance(lat, (int, float)) and isinstance(lng, (int, float)):
                search_area = f"{lat:.3f},{lng:.3f}"
        candidates = by_keyword[keyword]
        for row in payload.get("items") or []:
            if not isinstance(row, dict):
                continue
            try:
                summary = RestaurantSummary.model_validate(row)
            except ValidationError as exc:
                logger.debug("跳过无法解析的餐厅条目：%s", exc)
                continue
            if summary.location is None:
                continue
            area = (summary.business_area or "").strip()
            previous = candidates.get(summary.id)
            if previous is not None:
                old = previous[0]
                if (not (old.business_area or "").strip(), order(old)) <= (not area, order(summary)):
                    continue
            candidates[summary.id] = (summary, area or search_area or summary.district or "")

    restaurants: dict[str, Restaurant] = {}
    for keyword, candidates in by_keyword.items():
        by_area: dict[str, list[RestaurantSummary]] = defaultdict(list)
        for summary, area in candidates.values():
            by_area[area].append(summary)
        groups = [sorted(group, key=order) for group in by_area.values()]
        groups.sort(key=lambda group: order(group[0]))
        rounds = zip_longest(*groups)
        selected = (summary for group in rounds for summary in group if summary is not None)
        for summary in islice(selected, RESTAURANTS_PER_KEYWORD):
            restaurant = restaurants.get(summary.id)
            if restaurant is None:
                restaurant = restaurant_from_summary(summary, city=city, keyword=keyword)
                if restaurant is None:
                    continue
                restaurants[restaurant.id] = restaurant
            else:
                restaurant.cuisines.append(keyword)
    return list(restaurants.values())


def _tool_warnings(messages: Sequence[BaseMessage]) -> list[str]:
    """保留工具失败原因，方便上层判断这次推荐的可靠程度。"""
    return [f"{issue.tool} 调用失败：{issue.message}" for issue in tool_issues(messages)]


def _confirmed_empty(messages: Sequence[BaseMessage]) -> bool:
    return confirmed_empty_search(
        successful_tool_payloads(
            messages, _RESTAURANT_TOOL, action=_RESTAURANT_ACTION, poi_kind=_RESTAURANT_POI_KIND
        )
    )


def _has_tool_result(messages: Sequence[BaseMessage]) -> bool:
    return any(isinstance(message, ToolMessage) for message in messages)


# ---------------------------- 收口节点 ----------------------------


def create_finalize_node():
    async def finalize(state: RestaurantSearchState) -> dict[str, Any]:
        messages = state["messages"]
        warnings = _tool_warnings(messages)
        if not _has_tool_result(messages):
            warnings.append("Agent 没有调用任何检索工具，推荐缺少数据依据")

        restaurants = _restaurants_from_messages(
            messages, city=state.get("city", "")
        )
        if not restaurants and not _confirmed_empty(messages):
            warnings.append("餐厅搜索未获得可核验的餐厅结果")

        summary = _last_ai_summary(messages)
        if not summary:
            warnings.append("Agent 没有输出最终推荐")

        return {
            "restaurants": [
                restaurant.model_dump(mode="json") for restaurant in restaurants
            ],
            "restaurant_summary": summary,
            "warnings": warnings,
        }

    return finalize


# ---------------------------- 图构建 ----------------------------


def build_restaurant_graph(
    *,
    agent: Runnable,
    tools: list[BaseTool],
):
    graph = StateGraph(RestaurantSearchState)
    graph.add_node("agent", create_agent_node(agent))
    graph.add_node("tools", create_tool_node(tools))
    graph.add_node("finalize", create_finalize_node())

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "finalize": "finalize"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile()


# ---------------------------- 入口 ----------------------------


@dataclass
class RestaurantSearchOutcome:
    """一次餐厅搜索的结果。

    restaurants 只来自 gaode_mcp（poi_kind=restaurant）的工具结果；
    summary 是 Agent 的文字分析，不参与结构化字段。
    """

    restaurants: list[Restaurant]
    summary: str
    source: Literal["agent", "unavailable"]
    warnings: list[str] = field(default_factory=list)
    issues: list[AgentIssue] = field(default_factory=list)
    confirmed_empty: bool = False


async def run_restaurant_search(
    city: str,
    *,
    area: str | None = None,
    cuisines: Sequence[str] | None = None,
    budget: Money | None = None,
    notes: str | None = None,
    agent: Runnable | None = None,
    tools: list[BaseTool] | None = None,
    tool_context: ToolContext | None = None,
) -> RestaurantSearchOutcome:
    """运行一次「美食发现 → 餐厅发现 → 商家核实 → 排序」。

    tools / agent 可注入，测试无需真实网络与 API Key。
    """
    normalized_city = city.strip()
    if not normalized_city:
        raise ValueError("city 不能为空白")

    if tools is None:
        try:
            context = replace(
                tool_context or ToolContext(),
                gaode_city=normalized_city, gaode_compact_poi_results=True,
                gaode_restaurant_limit=RESTAURANTS_PER_KEYWORD,
            )
            tools = build_tools(_RESTAURANT_TOOL_NAMES, context)
        except ValueError as exc:
            logger.warning("餐厅工具不可用：%s", exc)
            tools = []

        available = {tool.name for tool in tools}
        if not available & {_DISCOVERY_TOOL, _RESTAURANT_TOOL}:
            return RestaurantSearchOutcome(
                restaurants=[],
                summary="网页检索与餐厅搜索都不可用，无法发现当地美食与餐厅。",
                source="unavailable",
                warnings=[
                    f"缺少 {_DISCOVERY_TOOL} 与 {_RESTAURANT_TOOL}"
                    "（BOCHA_API_KEY 或 GAODE_MAPS_AK 未配置）"
                ],
            )

    if agent is None:
        try:
            agent = create_restaurant_agent(tools)
        except ValueError as exc:
            logger.warning("餐厅 Agent 不可用：%s", exc)
            return RestaurantSearchOutcome(
                restaurants=[],
                summary=f"餐厅 Agent 不可用：{exc}",
                source="unavailable",
                warnings=["缺少 OPENAI_API_KEY 或检索工具"],
            )

    graph = build_restaurant_graph(agent=agent, tools=tools)
    initial_state: RestaurantSearchState = {
        "messages": [
            build_restaurant_system_prompt(
                normalized_city,
                area=area,
                cuisines=list(cuisines or []),
                budget=budget,
                notes=notes,
                tools=tools,
            ),
            HumanMessage(content="请开始发现当地美食并推荐餐厅"),
        ],
        "city": normalized_city,
        "area": area,
        "cuisines": list(cuisines or []),
        "budget": budget.model_dump(mode="json") if budget else None,
        "notes": notes,
        "restaurants": [],
        "restaurant_summary": None,
        "warnings": [],
    }
    final_state = await graph.ainvoke(
        initial_state,
        config={"recursion_limit": _RECURSION_LIMIT},
    )

    restaurants = [
        Restaurant.model_validate(item)
        for item in final_state.get("restaurants") or []
    ]
    summary = final_state.get("restaurant_summary")
    warnings = list(final_state.get("warnings") or [])
    messages = final_state["messages"]
    if not summary:
        summary = (
            f"已完成美食与餐厅分析，搜索到 {len(restaurants)} 家餐厅。"
            if restaurants
            else "未获得可用的餐厅推荐。"
        )

    return RestaurantSearchOutcome(
        restaurants=restaurants,
        summary=summary,
        source="agent",
        warnings=warnings,
        issues=tool_issues(messages),
        confirmed_empty=_confirmed_empty(messages),
    )


__all__ = [
    "RestaurantSearchOutcome",
    "build_restaurant_graph",
    "create_finalize_node",
    "run_restaurant_search",
    "should_continue",
]
