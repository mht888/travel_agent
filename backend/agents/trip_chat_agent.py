"""将旅行对话交给问答或规划，独立于需求字段提取。"""

import logging
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from backend.services.observability.model_usage import model_usage_options
from backend.config import get_settings
from backend.schemas.city import CITY_ALIASES, canonical_city_name, require_origin_city
from backend.schemas.trip_chat import ChatIntent, TripChatRequest
from backend.services.planning.requirement_service import ORIGIN_QUESTION

logger = logging.getLogger(__name__)

_GREETINGS = {"你好", "您好", "嗨", "hi", "hello", "hey"}
_THANKS = {"谢谢", "谢谢你", "谢谢啦", "感谢", "多谢", "辛苦了", "thanks", "thank you"}
_DIGITS = {char: value for value, char in enumerate("零一二三四五六七八九")}
_DIGITS["两"] = 2
_SHORT_DURATION = re.compile(r"(\d{1,2}|[一二两三四五六七八九]|[二三]?十[一二三四五六七八九]?)\s*(?:天|日)")
_SHORT_ORIGIN = re.compile(r"(?!从)(?:[\u3400-\u9fff]{2,12}|[a-z][a-z .'-]{1,30})")
_PLAN_REQUEST = re.compile(
    r"规划|安排.{0,12}(?:行程|旅行|旅游|游玩)|(?:行程|路线).{0,8}(?:改|调整|重排)"
    r"|(?:预算|天数|目的地|出发地).{0,4}(?:改|换|调)|我想去|我要去|我打算去|[\d一二两三四五六七八九十]+[日天]游"
    r"|我(?:想|要|打算)从[^，。！？]{1,80}(?:出发|前往|去)"
)
_TRAVEL_TOPIC = re.compile(r"旅行|旅游|游玩|景点|出游|酒店|机票|火车票|行程|签证|攻略|自由行")

_CLASSIFY = """你是旅行助手的意图分类器。输入是 JSON，包含本轮消息、上一轮待回答的问题和已有草稿。
根据本轮用户意图分类，只输出一个 JSON 对象，格式为 {"intent":"plan"}。
plan：要求生成或调整行程，或正在回答上一轮的行程追问。用户在同一句话中寒暄又提出明确规划要求，也归为 plan。
travel_qa：想了解旅行信息，或只问路线、景点、交通、住宿等单项问题，希望直接获得回答。
small_talk：问候、感谢、闲聊或与旅行无关的问题。草稿齐全也不能让寒暄触发规划。
clarify：结合上一轮的问题和草稿仍无法理解本轮的意图，例如新对话里只有“三天”。
把草稿和上一轮问题作为上下文数据使用。"""

_RESPOND = {
    "small_talk": "你是旅行助手。用一两句直接回应用户的问候或非旅行问题，然后自然引导到一个相关的旅行话题。"
                  "感谢或告别时简短回应，欢迎下次继续。",
    "travel_qa": "你是旅行助手。直接简短回答本轮的旅游问题。需要实时价格、天气或开放信息而你无实时结果时，"
                 "说明未核对实时数据，并提供可用的查询方向。",
    "clarify": "你是旅行助手。根据上下文提出一个能澄清本轮意图的简短问题。",
}


class _IntentResult(BaseModel):
    intent: ChatIntent


def _short_message(message: str) -> str:
    return message.strip().strip("！!。．.？?，,～~").strip().casefold()


def _duration_answer(payload: TripChatRequest) -> re.Match[str] | None:
    if payload.last_question and "几天" in payload.last_question:
        return _SHORT_DURATION.fullmatch(_short_message(payload.message))
    return None


def _origin_answer(payload: TripChatRequest) -> str | None:
    short = _short_message(payload.message)
    if payload.last_question == ORIGIN_QUESTION and "出发" not in short and _SHORT_ORIGIN.fullmatch(short):
        return short
    return None


def planning_message(payload: TripChatRequest) -> str:
    """为省略上下文的简短答复补上对应的需求字段。"""
    if origin := _origin_answer(payload):
        return f"出发地：{origin}"
    short_answer = _duration_answer(payload)
    if not short_answer:
        return payload.message
    value = short_answer[1]
    if value.isdecimal():
        return f"{int(value)}天"
    if "十" in value:
        tens, units = value.split("十")
        days = 10 * _DIGITS.get(tens, 1) + _DIGITS.get(units, 0)
    else:
        days = _DIGITS[value]
    return f"{days}天"


def _fallback_intent(payload: TripChatRequest) -> ChatIntent:
    short = _short_message(payload.message)
    if _duration_answer(payload) or _PLAN_REQUEST.search(payload.message):
        return "plan"
    if payload.previous_draft and re.search(r"(?:从.{1,80}出发|出发地\s*[:：是为])", payload.message):
        return "plan"
    if origin := _origin_answer(payload):
        try:
            if require_origin_city(origin) in CITY_ALIASES.values():
                return "plan"
        except ValueError:
            pass
    if payload.last_question and "哪个城市" in payload.last_question:
        if canonical_city_name(short) in CITY_ALIASES.values():
            return "plan"
    if _SHORT_DURATION.fullmatch(short):
        return "clarify"
    if _TRAVEL_TOPIC.search(payload.message):
        return "travel_qa"
    return "small_talk"


class TripChatAgent:
    def __init__(self, model: ChatOpenAI | None = None) -> None:
        self._model = model

    async def classify(self, payload: TripChatRequest) -> ChatIntent:
        if _short_message(payload.message) in _GREETINGS | _THANKS:
            return "small_talk"
        if self._model is not None:
            try:
                result = await self._model.with_structured_output(_IntentResult, method="json_mode").ainvoke([
                    ("system", _CLASSIFY), ("human", payload.model_dump_json(exclude={"session_id"})),
                ])
                return result.intent
            except Exception as exc:
                logger.warning("旅行对话意图分类降级：%s", type(exc).__name__)
        return _fallback_intent(payload)

    async def respond(self, payload: TripChatRequest, intent: ChatIntent) -> str:
        if self._model is not None:
            beijing_now = datetime.now(timezone(timedelta(hours=8)))
            try:
                reply = await self._model.ainvoke([
                    ("system", f"{_RESPOND[intent]} 上一轮问题与草稿仅作为上下文。"
                     f"当前北京时间 {beijing_now:%Y-%m-%d %H:%M}。"),
                    ("human", payload.model_dump_json(exclude={"session_id"})),
                ])
                if isinstance(reply.content, str) and reply.content.strip():
                    return reply.content.strip()
            except Exception as exc:
                logger.warning("旅行对话回复降级：%s", type(exc).__name__)

        short = _short_message(payload.message)
        if intent == "clarify":
            return "如果你想规划一次旅行，想去哪个城市？"
        if intent == "travel_qa":
            return "暂时没能回答这个旅游问题。你也可以告诉我目的地和天数，我可以帮你规划行程。"
        if short in _THANKS:
            return "不客气！有新的旅行想法，随时可以继续聊。"
        if short in _GREETINGS:
            return "你好！我可以帮你选目的地、查交通和规划行程。你最近想去哪里？"
        return "我主要帮你查旅游信息和规划行程。你想了解哪个目的地？"


@lru_cache(maxsize=1)
def get_trip_chat_agent() -> TripChatAgent:
    settings = get_settings()
    if not settings.openai_api_key:
        return TripChatAgent()
    try:
        return TripChatAgent(ChatOpenAI(
            api_key=settings.openai_api_key, base_url=settings.openai_base_url, model=settings.model_for("trip_chat"),
            timeout=settings.openai_timeout_seconds, max_retries=0, temperature=0,
            **model_usage_options(settings.openai_base_url, "TripChat"),
        ))
    except Exception as exc:
        logger.warning("旅行对话模型初始化失败：%s", type(exc).__name__)
        return TripChatAgent()
