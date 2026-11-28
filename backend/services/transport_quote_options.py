"""从网页可见证据中选出可比较的交通报价。"""

import re
from collections.abc import Sequence
from decimal import Decimal

from backend.schemas.transport_quote import TransportOption


_AMOUNT = r"(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d{1,2})?"
_TRAIN_PRICE = re.compile(
    rf"^[ \t]*(?:[¥￥][ \t]*(?:\n[ \t]*)?(?P<symbol_amount>{_AMOUNT})[ \t]*元?"
    rf"|(?P<yuan_amount>{_AMOUNT})[ \t]*元)[ \t]*(?P<from>起)?[ \t]*$", re.M,
)
_CLOCK = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$", re.M)
_TRAIN_NUMBER = re.compile(r"(?:[GDCZTKYSV]\s?\d{1,5}|\d{4})")
_SEAT_CHANGE_PRICE = re.compile(rf"换座[^\n]*?票价[：: ]*[¥￥]\s*(?P<amount>{_AMOUNT})")
_CURRENCY = {
    "HK$": "HKD", "HKD": "HKD", "港元": "HKD", "港幣": "HKD", "港币": "HKD",
    "US$": "USD", "USD": "USD", "€": "EUR", "EUR": "EUR", "£": "GBP", "GBP": "GBP",
    "CNY": "CNY", "人民币": "CNY", "人民幣": "CNY", "JPY": "JPY", "KRW": "KRW", "₩": "KRW",
    "SGD": "SGD", "S$": "SGD", "AUD": "AUD", "A$": "AUD", "CAD": "CAD", "C$": "CAD",
}
_CURRENCY_PATTERN = "|".join(re.escape(currency) for currency in _CURRENCY)
_FLIGHT_PRICE = re.compile(
    rf"(?<![A-Z\d])(?P<prefix>{_CURRENCY_PATTERN})\s*(?P<first>{_AMOUNT})(?![\d,.，:])"
    rf"|(?<![A-Z\d:.,，])(?P<last>{_AMOUNT})\s*(?P<suffix>{_CURRENCY_PATTERN})(?![A-Z]|[ \t]*\d)",
    re.I,
)


def _amount(value: str) -> Decimal:
    return Decimal(value.replace(",", "").replace("，", ""))


def _rank(options: dict[str, TransportOption]) -> list[TransportOption]:
    return sorted(options.values(), key=lambda option: option.amount)[:4]


def _keep_cheapest(options: dict[str, TransportOption], key: str, candidate: TransportOption) -> None:
    previous = options.get(key)
    if previous is None or candidate.amount < previous.amount:
        options[key] = candidate


def _station(text: str) -> str:
    return next((line for line in text.splitlines() if line not in {"始", "终", "終"}
                 and re.search(r"[\u3400-\u9fff]", line)), "")


def train_options(text: str) -> list[TransportOption]:
    """用同一张车次卡片的发到站、发到时间和票价，跳过页头起价。"""
    text = "\n".join(line.strip() for line in text.splitlines())
    options: dict[str, TransportOption] = {}
    previous_price_end = 0
    for price in _TRAIN_PRICE.finditer(text):
        segment = text[previous_price_end:price.start()]
        previous_price_end = price.end()
        clocks = list(_CLOCK.finditer(segment))
        if len(clocks) < 2:
            continue
        departure, arrival = clocks[-2:]
        journey = segment[departure.end():arrival.start()]
        arrival_details = segment[arrival.end():]
        origin, destination = _station(journey), _station(arrival_details)
        if not origin or not destination:
            continue
        services = [line for line in journey.splitlines() if _TRAIN_NUMBER.fullmatch(line)]
        tail = _CLOCK.split(text[price.end():], maxsplit=1)[0]
        if services:
            service = "/".join(services)
        elif "中转" in tail and (stop := re.search(r"^([^\n]+)\n停\d", journey, re.M)):
            service = f"经{stop[1]}中转"
        else:
            continue

        next_day = " 次日" if "+1" in arrival_details.splitlines() else ""
        label = f"{service} · {departure[0]} {origin} →{next_day} {arrival[0]} {destination}"
        number = price["symbol_amount"] or price["yuan_amount"]
        if changed_price := _SEAT_CHANGE_PRICE.search(tail):
            option = TransportOption(label=label, amount=_amount(changed_price["amount"]),
                                     currency="CNY", price_type="seat_change")
        else:
            option = TransportOption(label=label, amount=_amount(number), currency="CNY",
                                     price_type="from" if price["from"] else "listed")
        _keep_cheapest(options, label, option)
    return _rank(options)


def flight_options(excerpts: Sequence[str]) -> list[TransportOption]:
    """比较已经过网页原文核验的机票报价。"""
    by_currency: dict[str, dict[str, TransportOption]] = {}
    for excerpt in excerpts:
        prices = list(_FLIGHT_PRICE.finditer(excerpt))
        amounts = {
            (_CURRENCY[(match["prefix"] or match["suffix"]).upper()], _amount(match["first"] or match["last"]))
            for match in prices
        }
        if len(amounts) != 1:
            continue
        currency, amount = next(iter(amounts))
        label = " ".join(_FLIGHT_PRICE.sub(" ", excerpt).split()).strip(" ·-–—|")
        label = re.sub(r"(?:\s+from\b|\s*起)$", "", label, flags=re.I)
        if not label:
            continue
        is_from = any(
            re.search(r"\bfrom\s*$", excerpt[:match.start()], re.I) or re.match(r"\s*起", excerpt[match.end():])
            for match in prices
        )
        price_type = "from" if is_from else "listed"
        candidate = TransportOption(label=label[:180], amount=amount, currency=currency, price_type=price_type)
        _keep_cheapest(by_currency.setdefault(currency, {}), label, candidate)
    if not by_currency:
        return []
    # 港站优先使用港币。同一组结果只比较一种币种。
    comparable = by_currency.get("HKD") or max(by_currency.values(), key=len)
    return _rank(comparable)
