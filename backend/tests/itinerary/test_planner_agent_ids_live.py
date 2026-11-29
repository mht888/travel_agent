"""Run with python -m backend.tests.itinerary.test_planner_agent_ids_live."""

import asyncio
import json
import os

import pytest
from langchain_core.runnables import RunnableLambda

from backend.agents.planner_agent import (
    LlmItineraryPlanner,
    RuleBasedItineraryPlanner,
    create_planner_runnable,
)
from backend.cache.pool_cache import AttractionPoolCache
from backend.config import get_settings
from backend.schemas.attraction import Attraction, AttractionCategory
from backend.schemas.common import DataStatus, Provenance, TransportMode
from backend.schemas.planner import ItineraryDraft
from backend.schemas.route import RouteMatrix, RouteMatrixEntry
from backend.schemas.trip import TripRequirements
from backend.schemas.web_place import ExtractedPlace
from backend.tools.rank_attraction_pool_tools import (
    LLMWebPlaceRanker,
    _build_rank_runnable,
    create_rank_attraction_pool_tool,
)
from backend.tools.web_place_extract_tools import make_place_id


async def run_planner_id_check() -> None:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("缺少 OPENAI_API_KEY")

    city = "北京"
    provenance = Provenance(source="planner-id-check", status=DataStatus.MOCK)
    mock_attractions = [
        Attraction(
            id=make_place_id(city, name), name=name, city=city, category=category,
            estimated_duration_minutes=duration, provenance=provenance,
        )
        for name, category, duration in (
            ("故宫博物院", AttractionCategory.CULTURE, 120),
            ("景山公园", AttractionCategory.NATURE, 45),
            ("北海公园", AttractionCategory.NATURE, 60),
            ("护国寺小吃街", AttractionCategory.FOOD, 45),
        )
    ]
    places = [
        ExtractedPlace(id=item.id, name=item.name, city=city, category=item.category)
        for item in mock_attractions
    ]
    mock_by_id = {item.id: item for item in mock_attractions}
    interests = ["nature", "culture", "food"]

    print(f"排序模型：{settings.model_for('attraction')}", flush=True)
    print("输入景点：", flush=True)
    for place in places:
        print(f"  {place.id} | {place.name}", flush=True)

    ranking_model = _build_rank_runnable(settings)

    async def invoke_ranker(prompt: str):
        result = await ranking_model.ainvoke(prompt)
        model_ids = [item.id for item in result.items]
        unknown_ids = sorted(set(model_ids).difference(mock_by_id))
        print(f"排序模型返回的 ID（候选校验前）：{json.dumps(model_ids, ensure_ascii=False)}", flush=True)
        print(f"排序结果的候选池外 ID：{json.dumps(unknown_ids, ensure_ascii=False)}", flush=True)
        return result

    cache = AttractionPoolCache()
    search_id = cache.save(city, places, kind="web_place")
    rank_tool = create_rank_attraction_pool_tool(
        cache, web_place_ranker=LLMWebPlaceRanker(
            RunnableLambda(invoke_ranker), timeout_seconds=settings.attraction_ranking_timeout_seconds,
        ),
    )
    ranking = json.loads(await rank_tool.ainvoke({"search_id": search_id, "interests": interests}))
    assert ranking["ok"], ranking
    for interest, rows in ranking["by_interest"].items():
        print(f"排序工具接受的 ID（{interest}）：{json.dumps([row['id'] for row in rows])}", flush=True)

    candidates = [mock_by_id[row["id"]] for row in ranking["items"]]
    candidate_ids = [candidate.id for candidate in candidates]
    assert candidate_ids, "排序工具没有返回可交给 Plan Agent 的候选"
    matrix = RouteMatrix(
        city=city, mode=TransportMode.WALK, attraction_ids=candidate_ids,
        entries=[
            RouteMatrixEntry(
                from_id=origin.id, to_id=destination.id, mode=TransportMode.WALK,
                duration_minutes=20, provenance=provenance,
            )
            for origin in candidates for destination in candidates if origin.id != destination.id
        ],
    )
    requirements = TripRequirements(
        destination=city, origin="深圳", duration_days=1, interests=interests,
    )

    print(f"Plan Agent 模型：{settings.model_for('planner')}", flush=True)
    print(f"Plan Agent 输入 ID：{json.dumps(candidate_ids)}", flush=True)
    model = create_planner_runnable(settings)

    async def invoke_and_print(prompt: str) -> ItineraryDraft:
        draft = ItineraryDraft.model_validate(await model.ainvoke(prompt))
        print("Plan Agent 返回的 ID（候选校验前）：", flush=True)
        for day in draft.days:
            print(f"  第 {day.day_index} 天 {json.dumps(day.attraction_ids)}", flush=True)
        returned_ids = {attraction_id for day in draft.days for attraction_id in day.attraction_ids}
        print(f"候选池外 ID：{json.dumps(sorted(returned_ids.difference(candidate_ids)))}", flush=True)
        return draft

    planner = LlmItineraryPlanner(RunnableLambda(invoke_and_print), RuleBasedItineraryPlanner())
    outcome = await asyncio.wait_for(
        planner.plan(requirements=requirements, candidates=candidates, matrix=matrix), timeout=45,
    )
    print(f"排程来源：{outcome.source}", flush=True)
    assert outcome.source == "llm", "；".join(outcome.warnings)


def test_planner_agent_returns_candidate_ids() -> None:
    if os.getenv("RUN_PLANNER_AGENT_ID_TEST") != "1":
        pytest.skip("真实模型测试，设置 RUN_PLANNER_AGENT_ID_TEST=1 后运行")
    asyncio.run(run_planner_id_check())


if __name__ == "__main__":
    asyncio.run(run_planner_id_check())
