"""火车票和机票的查询条件及来源报价。"""

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator

Location = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class TrainQueryInput(BaseModel):
    origin: Location | None = Field(None, description="出发城市或车站，省略时沿用本次行程出发地")
    destination: Location = Field(description="到达城市或车站，如北京")
    departure: date = Field(description="乘车日期，格式 YYYY-MM-DD")


class TrainQuery(TrainQueryInput):
    origin: Location = Field(description="出发城市或车站，如深圳")


class FlightQueryInput(BaseModel):
    origin: Location | None = Field(None, description="出发机场代码，省略时沿用本次行程中可识别的出发地")
    destination: Location = Field(description="目的地，优先传三字母机场代码，如 KIX")
    departure: date = Field(description="出发日期，格式 YYYY-MM-DD")
    return_date: date | None = None
    adults: int = Field(default=1, ge=1, le=8)
    cabin: Literal["economy", "premium_economy", "business", "first"] = "economy"
    direct_only: bool = False

    @model_validator(mode="after")
    def validate_dates(self) -> Self:
        if self.return_date and self.return_date < self.departure:
            raise ValueError("返程日期不能早于去程日期")
        return self


class FlightQuery(FlightQueryInput):
    origin: Location = Field(description="出发地，优先传三字母机场代码，如 HKG")


class TransportOption(BaseModel):
    label: str
    amount: Decimal = Field(ge=0)
    currency: str = Field(min_length=3, max_length=3)
    price_type: Literal["listed", "from", "seat_change"] = "listed"


class QuoteOutcome(BaseModel):
    status: Literal["ok", "no_results", "not_on_sale", "blocked", "timeout", "unavailable", "load_error"]
    source_url: str
    attempts: int = Field(default=1, ge=0, le=3)
    manual_lookup: bool = False
    error_code: str | None = None
    http_status: int | None = None
    options: list[TransportOption] = Field(default_factory=list, max_length=4)


class TrainQuote(TrainQuery, QuoteOutcome):
    mode: Literal["train"] = "train"


class FlightQuote(FlightQuery, QuoteOutcome):
    mode: Literal["flight"] = "flight"


TransportQuote = Annotated[TrainQuote | FlightQuote, Field(discriminator="mode")]


class TransportProgress(BaseModel):
    status: Literal["running", "retry_scheduled"]
    attempt: int = Field(ge=1, le=3)
    reason: str | None = None
    retry_at: datetime | None = None
