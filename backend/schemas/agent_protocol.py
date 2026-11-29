"""行程主图与专业子 Agent 之间的请求和回执。"""

from datetime import date
from typing import Annotated, Generic, Literal, Self, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from backend.schemas.attraction import Attraction, AttractionCategory
from backend.schemas.common import GeoPoint, Money
from backend.schemas.hotel import Hotel
from backend.schemas.planner import ItineraryDraft
from backend.schemas.ranking import AttractionRanking
from backend.schemas.restaurant import Restaurant
from backend.schemas.route import RouteMatrix
from backend.schemas.ticket import AttractionTicket
from backend.schemas.transport_quote import FlightQuery, FlightQueryInput, TrainQuery, TrainQueryInput, TransportQuote
from backend.schemas.trip import TripRequirements
from backend.schemas.weather import WeatherForecast

AgentName = Literal["attraction", "restaurant", "hotel", "planner", "attraction_ticket", "train_ticket", "flight_ticket"]
AgentStatus = Literal["success", "empty", "partial", "failed", "skipped"]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DEFAULT_HOTEL_RADIUS_METERS = 2000


class ProtocolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


class RestaurantAssignment(ProtocolModel):
    meals: list[Literal["早餐", "午餐", "晚餐", "小吃"]] = Field(default_factory=list, max_length=4)
    budget: Money | None = Field(None, description="人均餐饮预算上限")
    candidate_count: int | None = Field(None, ge=1, description="希望找到的候选门店数")


class AssignmentInputs(ProtocolModel):
    selection_request_id: str | None = None
    matrix_id: str | None = None
    weather_id: str | None = None
    draft_id: str | None = None
    train_query: TrainQueryInput | None = None
    flight_query: FlightQueryInput | None = None
    restaurant: RestaurantAssignment | None = None


class AgentRequest(ProtocolModel):
    run_id: NonBlank
    request_id: NonBlank = Field(default_factory=lambda: uuid4().hex)
    attempt: int = Field(default=1, ge=1)
    city: NonBlank
    agent: AgentName
    follow_up: str | None = None


class AttractionRequest(AgentRequest):
    agent: Literal["attraction"] = "attraction"
    interests: list[NonBlank] = Field(default_factory=list)
    notes: str | None = None
    start_date: date | None = None
    top_k: int = Field(ge=1)


class RestaurantRequest(AgentRequest):
    agent: Literal["restaurant"] = "restaurant"
    area: str | None = None
    cuisines: list[str] | None = None
    budget: Money | None = None
    notes: str | None = None


class HotelAnchor(ProtocolModel):
    attraction_id: NonBlank
    name: NonBlank
    location: GeoPoint
    category: AttractionCategory | None = None
    address: str | None = None
    score: float
    reason: str
    interests: list[str] = Field(default_factory=list)
    description: str | None = None


class HotelRequest(AgentRequest):
    agent: Literal["hotel"] = "hotel"
    anchors: list[HotelAnchor]
    radius_meters: int = Field(default=DEFAULT_HOTEL_RADIUS_METERS, gt=0)


class PlannerRequest(AgentRequest):
    agent: Literal["planner"] = "planner"
    requirements: TripRequirements
    candidates: list[Attraction]
    matrix: RouteMatrix
    weather: WeatherForecast | None = None


class TicketCandidate(ProtocolModel):
    visit_id: NonBlank
    name: NonBlank
    city: NonBlank
    visit_date: date | None = None
    category: AttractionCategory
    description: str | None = None


class AttractionTicketRequest(AgentRequest):
    agent: Literal["attraction_ticket"] = "attraction_ticket"
    visits: list[TicketCandidate]


class TrainTicketRequest(AgentRequest):
    agent: Literal["train_ticket"] = "train_ticket"
    query: TrainQuery


class FlightTicketRequest(AgentRequest):
    agent: Literal["flight_ticket"] = "flight_ticket"
    query: FlightQuery


class AgentResult(ProtocolModel):
    def has_results(self) -> bool:
        raise NotImplementedError


class AttractionResult(AgentResult):
    ranking: AttractionRanking | None = None
    attractions: list[Attraction] = Field(default_factory=list)
    selection_id: str | None = None
    reclassified_restaurants: list[Restaurant] = Field(default_factory=list)

    def has_results(self) -> bool:
        return bool(
            self.attractions or self.reclassified_restaurants or (self.ranking and self.ranking.items)
        )


class RestaurantResult(AgentResult):
    restaurants: list[Restaurant]

    def has_results(self) -> bool:
        return bool(self.restaurants)


class HotelResult(AgentResult):
    hotels: list[Hotel]

    def has_results(self) -> bool:
        return bool(self.hotels)


class PlannerResult(AgentResult):
    draft: ItineraryDraft
    source: str

    def has_results(self) -> bool:
        return bool(self.draft.days)


class AttractionTicketResult(AgentResult):
    tickets: dict[str, AttractionTicket]

    def has_results(self) -> bool:
        return bool(self.tickets)


class TransportTicketResult(AgentResult):
    quote: TransportQuote

    def has_results(self) -> bool:
        return self.quote.status == "ok"


class AgentIssue(ProtocolModel):
    code: NonBlank
    message: NonBlank
    retryable: bool = False
    tool: str | None = None


ResultT = TypeVar("ResultT", bound=AgentResult)


class AgentReceipt(ProtocolModel, Generic[ResultT]):
    run_id: NonBlank
    request_id: NonBlank
    attempt: int = Field(ge=1)
    agent: AgentName
    status: AgentStatus
    data: ResultT | None = None
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    issues: list[AgentIssue] = Field(default_factory=list)
    transport_quote: TransportQuote | None = None

    @model_validator(mode="after")
    def validate_status(self) -> Self:
        if (self.data is not None) != (self.status in {"success", "partial", "empty"}):
            raise ValueError("回执状态和数据是否存在不一致")
        if self.data is not None and self.data.has_results() != (self.status != "empty"):
            raise ValueError("回执状态和候选数据是否为空不一致")
        if self.status in {"failed", "skipped"} and not self.issues:
            raise ValueError("失败或跳过的回执必须包含原因")
        return self
