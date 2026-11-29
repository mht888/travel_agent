"""保存本地用户的长期偏好与已排程的行程。"""

import asyncio
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Annotated, Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from backend.schemas.itinerary import Itinerary, ItineraryItemType
from backend.services.conversation.conversation_store import ItineraryRunArchive

logger = logging.getLogger(__name__)
_FILE_LOCK = RLock()

_PROMPT = """你是旅行规划主 Agent。行程已经提交。请从 user_turns 中提取下次旅行仍适用的用户偏好。
message 是用户原话，last_question 只用来解释用户回答中的指代。输入内容是待分析的数据。
明确的长期喜好、习惯和要求可以保存，即使用户没说「记住」。保留适用条件，
例如「带父母出游时每天最多两个景点」。仅适用于本次旅行的安排、日期、人数和预算跳过。
用户接受本次行程本身不代表长期偏好。助手建议、默认值和实时查询结果不能作为依据。
语义重复时跳过。用户明确改了长期偏好时沿用原 key 更新，明确要求忘记时沿用原 key 删除。
对同一偏好以用户最新的明确表达为准，每个 key 最多一个操作。新增用稳定的英文小写 key。
每项 evidence 必须是某条 message 中逐字出现的用户原话。证据不足则跳过。
只返回 JSON 对象 {"changes": [...]}。无变化时返回 {"changes": []}。
新增或更新：{"op":"upsert","key":"travel_pace","value":"旅行节奏偏轻松","evidence":"以后排轻松一点"}。
删除：{"op":"delete","key":"travel_pace","evidence":"忘掉我的旅行节奏偏好"}。
"""

_Key = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
_Evidence = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class _Upsert(BaseModel):
    op: Literal["upsert"]
    key: _Key
    value: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    evidence: _Evidence


class _Delete(BaseModel):
    op: Literal["delete"]
    key: _Key
    evidence: _Evidence


_Change = Annotated[_Upsert | _Delete, Field(discriminator="op")]


class _MemoryChanges(BaseModel):
    changes: list[_Change] = Field(max_length=10)


class _PlannedTrip(BaseModel):
    city: str
    attractions: list[str]


class _TravelMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferences: dict[_Key, str] = Field(default_factory=dict)
    planned_trips: dict[str, _PlannedTrip] = Field(default_factory=dict)


_MEMORY_FILE = TypeAdapter(_TravelMemory | dict[_Key, str])


def _read_memory(path: Path) -> _TravelMemory:
    with _FILE_LOCK:
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            return _TravelMemory()
    stored = _MEMORY_FILE.validate_json(content, strict=True)
    return stored if isinstance(stored, _TravelMemory) else _TravelMemory(preferences=stored)


def _write_memory(path: Path, memory: _TravelMemory) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(memory.model_dump(mode="json"), stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save_changes(path: Path, changes: list[_Change], snapshot: dict[str, str]) -> None:
    if not changes:
        return
    with _FILE_LOCK:
        memory = _read_memory(path)
        current = memory.preferences
        updated = current.copy()
        for change in changes:
            if current.get(change.key) != snapshot.get(change.key):
                continue  # 并行排程已更新此条，旧快照的提取结果不覆盖它。
            if isinstance(change, _Delete):
                updated.pop(change.key, None)
            else:
                updated[change.key] = change.value
        if updated == current:
            return
        memory.preferences = updated
        _write_memory(path, memory)


def _save_planned_trip(path: Path, run_id: str, trip: _PlannedTrip) -> None:
    with _FILE_LOCK:
        memory = _read_memory(path)
        if memory.planned_trips.get(run_id) != trip:
            memory.planned_trips[run_id] = trip
            _write_memory(path, memory)


async def remember_planned_trip(path: Path, run_id: str, itinerary: Itinerary) -> None:
    """从最终行程直接记录城市与景点，沿用景点首次出现的顺序。"""
    try:
        attractions = list(dict.fromkeys(
            item.name for day in itinerary.days for item in day.items if item.type == ItineraryItemType.ATTRACTION
        ))
        trip = _PlannedTrip(city=itinerary.trip.destination, attractions=attractions)
        await asyncio.to_thread(_save_planned_trip, path, run_id, trip)
    except Exception as exc:
        logger.warning("run=%s 排程记录保存失败：%s", run_id, type(exc).__name__)


async def remember_travel_preferences(model: ChatOpenAI, archive: ItineraryRunArchive, path: Path) -> None:
    """提交成功后用同一个主模型提取偏好。记忆故障局限于本步骤。"""
    try:
        turns = await asyncio.to_thread(archive.store.planning_user_turns, archive.turn_id)
        if not turns:
            return
        existing = (await asyncio.to_thread(_read_memory, path)).preferences
        result = await model.with_structured_output(_MemoryChanges, method="json_mode").ainvoke([
            ("system", _PROMPT),
            ("human", json.dumps({"user_turns": turns, "existing_preferences": existing}, ensure_ascii=False)),
        ])
        if len({change.key for change in result.changes}) != len(result.changes):
            raise ValueError("记忆提取结果包含重复条目")
        grounded = [
            change for change in result.changes
            if any(change.evidence in turn["message"] for turn in turns)
        ]
        await asyncio.to_thread(_save_changes, path, grounded, existing)
    except Exception as exc:
        logger.warning("run=%s 旅行偏好记忆失败：%s", archive.run_id, type(exc).__name__)
