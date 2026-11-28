"""行程对话的请求、意图和响应。"""

from typing import Literal

from pydantic import UUID4, BaseModel, Field

from backend.schemas.itinerary import Itinerary
from backend.schemas.requirement import RequirementExtractionRequest, TripRequirementDraft

ChatIntent = Literal["plan", "travel_qa", "small_talk", "clarify"]


class TripChatRequest(RequirementExtractionRequest):
    session_id: UUID4 | None = Field(None, description="继续同一会话时传入上一轮返回的 ID，新会话省略")
    last_question: str | None = Field(None, max_length=500, description="上一轮返回的待回答问题")


class TripChatResponse(BaseModel):
    session_id: UUID4 = Field(description="本次对话的会话 ID")
    intent: ChatIntent
    reply: str
    draft: TripRequirementDraft | None = None
    last_question: str | None = None
    itinerary: Itinerary | None = None
