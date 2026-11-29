"""Local conversation history and latest itinerary state."""

import json
import logging
import os
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.messages import BaseMessage, message_to_dict

from backend.schemas.itinerary import Itinerary
from backend.schemas.trip import TripRequirements

logger = logging.getLogger(__name__)
CONVERSATIONS_ROOT = Path(__file__).resolve().parents[3] / "conversations"
ITINERARIES_ROOT = CONVERSATIONS_ROOT.with_name("itineraries")
_FILE_LOCK = Lock()


class ContextStorageError(RuntimeError):
    """An original conversation event could not be archived."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    temp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("清理行程临时文件失败 path=%s", temp_path)


class ConversationStore:
    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        self.directory = CONVERSATIONS_ROOT / str(session_id)

    def planning_user_turns(self, turn_id: str) -> list[dict[str, str]]:
        """读取当前轮及上次完成排程以来的近期用户原话。"""
        turns: deque[dict[str, str]] = deque(maxlen=10)
        path = self.directory / "context.jsonl"
        if not path.exists():
            return []
        with _FILE_LOCK, path.open(encoding="utf-8") as stream:
            for line in stream:
                # Agent 工具轨迹可能很大，只解析聊天事件。
                if not line.startswith(('{"type":"user_message",', '{"type":"chat_response",')):
                    continue
                event = json.loads(line)
                payload = event["payload"]
                if event["type"] == "chat_response":
                    if (payload.get("itinerary") or {}).get("days"):
                        turns.clear()
                    continue
                turns.append({"message": payload["message"], "last_question": payload.get("last_question") or ""})
                if event["turn_id"] == turn_id:
                    return list(turns)
        return []

    def append(
        self, event_type: str, payload: dict[str, Any], *, turn_id: str, run_id: str | None = None,
        agent: str | None = None, request_id: str | None = None, context_id: str | None = None,
    ) -> None:
        try:
            with _FILE_LOCK:
                event = {"type": event_type, "turn_id": turn_id, "timestamp": _now(), "payload": payload}
                if run_id is not None:
                    event["run_id"] = run_id
                if agent is not None:
                    event.update(agent=agent, request_id=request_id, context_id=context_id)
                line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                self.directory.mkdir(parents=True, exist_ok=True)
                with (self.directory / "context.jsonl").open("ab", buffering=0) as stream:
                    offset = stream.seek(0, os.SEEK_END)
                    try:
                        if stream.write(line) != len(line):
                            raise OSError("上下文记录写入不完整")
                    except OSError:
                        stream.truncate(offset)
                        raise
        except (OSError, TypeError, ValueError) as exc:
            logger.exception("session=%s turn=%s run=%s 写入上下文失败", self.session_id, turn_id, run_id)
            raise ContextStorageError("会话上下文保存失败") from exc

    def write_state(self, state: dict[str, Any], *, start: bool = False) -> None:
        path = self.directory / "state.json"
        try:
            with _FILE_LOCK:
                if not start and path.exists():
                    current = json.loads(path.read_text(encoding="utf-8"))
                    if current.get("run_id") != state["run_id"]:
                        return
                _write_json_file(path, state)
        except (OSError, ValueError):
            logger.exception("session=%s run=%s 写入行程状态失败", self.session_id, state["run_id"])

    def write_itinerary(self, run_id: str, itinerary: Itinerary) -> None:
        path = ITINERARIES_ROOT / str(self.session_id) / f"{run_id}.json"
        try:
            _write_json_file(path, itinerary.model_dump(mode="json"))
        except (OSError, ValueError) as exc:
            logger.exception("session=%s run=%s 写入最终行程失败", self.session_id, run_id)
            raise ContextStorageError("最终行程保存失败") from exc


class ItineraryRunArchive:
    def __init__(self, store: ConversationStore, turn_id: str, run_id: str, trip: TripRequirements) -> None:
        self.store = store
        self.turn_id = turn_id
        self.run_id = run_id
        self.state: dict[str, Any] = {
            "schema_version": 1,
            "session_id": str(store.session_id),
            "run_id": run_id,
            "turn_id": turn_id,
            "updated_at": _now(),
            "status": "running",
            "trip": trip.model_dump(mode="json"),
            "jobs": {},
            "routes": {},
            "forecasts": {},
            "drafts": {},
            "submitted": None,
        }
        store.write_state(self.state, start=True)

    def update(self, **changes: Any) -> None:
        if all(self.state.get(key) == value for key, value in changes.items()):
            return
        self.state.update(changes, updated_at=_now())
        self.store.write_state(self.state)

    def set_item(self, section: str, key: str, value: dict[str, Any]) -> None:
        self.update(**{section: {**self.state[section], key: value}})

    def append_message(
        self, message: BaseMessage, *, agent: str | None = None, request_id: str | None = None,
        context_id: str | None = None,
    ) -> None:
        self.store.append(
            "agent_message", message_to_dict(message), turn_id=self.turn_id, run_id=self.run_id,
            agent=agent, request_id=request_id, context_id=context_id,
        )


active_run_archive: ContextVar[ItineraryRunArchive | None] = ContextVar("active_run_archive", default=None)
active_child_task: ContextVar[tuple[str, str] | None] = ContextVar("active_child_task", default=None)
