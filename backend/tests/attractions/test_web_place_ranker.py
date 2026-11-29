"""Unit tests for the ranking model adapter with a mocked model response."""

import asyncio
import json
import logging
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.runnables import Runnable

from backend.cache.pool_cache import AttractionPoolCache
from backend.schemas.web_place import ExtractedPlace
from backend.services.observability import event_logging
from backend.tools.rank_attraction_pool_tools import LLMWebPlaceRanker, _RawRanking, create_rank_attraction_pool_tool
from backend.tools.web_place_extract_tools import make_place_id


CITY = "北京"


@pytest.fixture
def places() -> list[ExtractedPlace]:
    return [
        ExtractedPlace(id=make_place_id(CITY, name), name=name, city=CITY)
        for name in ("故宫博物院", "天坛公园", "北海公园")
    ]


def test_rank_uses_candidate_ids_and_returns_top_scores(places):
    palace, temple, park = places
    model = AsyncMock(spec=Runnable)
    model.ainvoke.return_value = _RawRanking.model_validate({
        "items": [
            {"id": park.id, "score": 0.4},
            {"id": temple.id, "score": 0.7},
            {"id": palace.id, "score": 1.2, "reason": " 符合历史兴趣 "},
            {"id": temple.id, "score": 0.99},
            {"id": "web:unknown", "score": 1.0},
        ],
    })

    result = asyncio.run(LLMWebPlaceRanker(model).rank(
        city=CITY, interests=["人文历史"], places=places, top_k=2,
    ))

    assert result.ranked_ids == [palace.id, temple.id]
    assert [item.score for item in result.items] == [1.0, 0.7]
    assert result.items[0].reason == "符合历史兴趣"
    model.ainvoke.assert_awaited_once()
    prompt = model.ainvoke.await_args.args[0]
    assert CITY in prompt
    assert "人文历史" in prompt
    for place in places:
        assert f"{place.id} | {place.name}" in prompt


def test_rank_restores_web_prefix_before_validating_and_deduplicating_ids(places):
    palace, temple, _ = places
    model = AsyncMock(spec=Runnable)
    model.ainvoke.return_value = _RawRanking.model_validate({
        "items": [
            {"id": palace.id.removeprefix("web:"), "score": 0.9},
            {"id": palace.id, "score": 0.95},
            {"id": temple.id.removeprefix("web:"), "score": 0.8},
            {"id": "0123456789ab", "score": 1.0},
        ],
    })

    result = asyncio.run(LLMWebPlaceRanker(model).rank(
        city=CITY, interests=["人文历史"], places=places, top_k=3,
    ))

    assert result.ranked_ids == [palace.id, temple.id]
    assert [item.score for item in result.items] == [0.9, 0.8]


@pytest.mark.parametrize("payload", [
    pytest.param({}, id="missing-items"),
    pytest.param({"items": []}, id="empty-items"),
    pytest.param({"items": [{"score": 0.9}]}, id="missing-id"),
    pytest.param({"items": [{"id": "故宫博物院", "score": 0.9}]}, id="name-instead-of-id"),
    pytest.param({"items": [{"id": "web:unknown", "score": 0.9}]}, id="unknown-id"),
])
def test_rank_raises_if_model_returns_no_usable_id(places, payload):
    model = AsyncMock(spec=Runnable)
    model.ainvoke.return_value = _RawRanking.model_validate(payload)

    with pytest.raises(RuntimeError, match="网页地点排序结果中没有可用 id"):
        asyncio.run(LLMWebPlaceRanker(model).rank(
            city=CITY, interests=["人文历史"], places=places, top_k=2,
        ))


def test_rank_skips_model_when_candidate_pool_is_empty():
    model = AsyncMock(spec=Runnable)

    result = asyncio.run(LLMWebPlaceRanker(model).rank(
        city=CITY, interests=["人文历史"], places=[], top_k=2,
    ))

    assert result.items == []
    model.ainvoke.assert_not_awaited()


def test_rank_tool_logs_all_interest_candidates_and_invalid_model_ids(places, tmp_path, monkeypatch):
    log_root = tmp_path / "logs"
    monkeypatch.setattr(event_logging, "LOG_ROOT", log_root)
    monkeypatch.setattr(event_logging, "_minimum_level", logging.ERROR)
    cache = AttractionPoolCache()
    search_id = cache.save(CITY, places, kind="web_place")
    model = AsyncMock(spec=Runnable)
    model.ainvoke.side_effect = [
        _RawRanking.model_validate({"items": [{"id": places[0].id}]}),
        _RawRanking.model_validate({"items": [{"id": "web:unknown"}, {}]}),
    ]
    rank_tool = create_rank_attraction_pool_tool(cache, web_place_ranker=LLMWebPlaceRanker(model))
    session_id = str(uuid4())
    with event_logging.bind_log_context(session_id=session_id):
        event_logging.log_event(logging.getLogger(__name__), logging.ERROR, "test.session_event", "会话事件")
        result = json.loads(asyncio.run(rank_tool.ainvoke({
            "search_id": search_id, "interests": ["culture", "food", "nature"],
        })))

    assert result["error_code"] == "tool_internal_error"
    session_dir = log_root / "sessions" / session_id
    records = [
        json.loads(line)
        for line in (session_dir / "attraction_ranking.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["session_id"] == session_id and row["search_id"] == search_id for row in records)
    snapshots = [row for row in records if row["event"] == "attraction_ranking.candidates"]
    assert [row["interests"] for row in snapshots] == [["culture"], ["food"], ["nature"]]
    for row in snapshots:
        assert [(item["id"], item["name"]) for item in row["candidates"]] == [
            (place.id, place.name) for place in places
        ]

    accepted, rejected = [row for row in records if row["event"] == "attraction_ranking.model_result"]
    assert accepted["accepted_ids"] == [places[0].id]
    assert rejected["model_ids"] == ["web:unknown", ""]
    assert rejected["missing_id_indexes"] == [1]
    assert rejected["accepted_ids"] == []
    failure = records[-1]
    assert failure["event"] == "attraction_ranking.failed"
    assert failure["ranking_call_id"] == rejected["ranking_call_id"] == snapshots[1]["ranking_call_id"]
    session_event = json.loads((session_dir / "events.jsonl").read_text(encoding="utf-8"))
    assert session_event["event"] == "test.session_event"
    assert not (log_root / "attraction_ranking.jsonl").exists()
