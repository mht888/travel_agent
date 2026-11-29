"""Convert a saved travel_agent API response to a ChinaTravel submission."""

import argparse
import json
import sys
from datetime import time
from decimal import Decimal, InvalidOperation
from pathlib import Path


def minutes(value: str) -> int:
    clock = time.fromisoformat(value)
    if clock.tzinfo is not None or clock.second or clock.microsecond:
        raise ValueError(f"活动时间必须是当地时间且精确到分钟：{value}")
    return clock.hour * 60 + clock.minute


def hhmm(value: int) -> str:
    hour, minute = divmod(value, 60)
    return f"{hour:02d}:{minute:02d}"


def yuan(money: dict | None) -> Decimal:
    if money is None or money.get("currency") != "CNY":
        raise ValueError("缺少人民币单价")
    price = Decimal(str(money["amount"]))
    if not price.is_finite() or price < 0:
        raise ValueError("单价必须是有限的非负数")
    return price


def walking_transfer(
    previous: dict | None, item: dict, arrival: int, people: int, label: str, warnings: list[str],
) -> list[dict]:
    leg = item.get("transport_from_previous")
    if previous is None or previous["position"] == item["name"]:
        if leg:
            warnings.append(f"{label}：路线缺少可识别的不同起终点，未导出")
        return []

    if not leg or leg["mode"] != "walk" or leg.get("distance_meters") is None:
        warnings.append(f"{label}：缺少可导出的步行路线或距离")
        return []

    departure = arrival - leg["duration_minutes"]
    if not minutes(previous["end_time"]) <= departure < arrival:
        warnings.append(f"{label}：步行耗时无法放入两个活动之间，未导出")
        return []

    return [{
        "start": previous["position"],
        "end": item["name"],
        "mode": "walk",
        "start_time": hhmm(departure),
        "end_time": hhmm(arrival),
        "price": 0,
        "cost": 0,
        "tickets": people,
        "distance": leg["distance_meters"] / 1000,
    }]


def convert(payload: dict, *, allow_incomplete: bool = False) -> tuple[dict, list[str]]:
    itinerary = payload.get("itinerary", payload)
    if not itinerary or not itinerary.get("days"):
        raise ValueError("响应没有可导出的每日行程")
    trip = itinerary["trip"]
    people = trip["travelers"]
    warnings: list[str] = []
    if itinerary["hotels"] or trip["duration_days"] > 1:
        warnings.append("当前行程结构未记录每日选定住宿，酒店候选未导出")
    if itinerary["transport_quotes"] or trip["origin"] != trip["destination"]:
        warnings.append("当前行程结构未记录选定的城际班次，交通报价候选未导出")

    days = []
    missing_prices = []
    for day in itinerary["days"]:
        day_index = day["day_index"]
        activities: list[dict] = []
        previous = None
        for item in day["items"]:
            label = f"第 {day_index} 天「{item['name']}」"
            item_type = item["type"]
            if item_type == "break":
                continue
            if item_type not in {"attraction", "restaurant"}:
                warnings.append(f"{label}：{item_type} 无法映射成官方活动，未导出")
                previous = None
                continue
            start, end = minutes(item["start_time"]), minutes(item["end_time"])
            if end <= start:
                raise ValueError(f"{label}：结束时间必须晚于开始时间")
            activity = {
                "type": item_type if item_type == "attraction" else (item.get("meal") or "lunch"),
                "position": item["name"],
                "start_time": hhmm(start),
                "end_time": hhmm(end),
                "tickets": people,
                "transports": walking_transfer(previous, item, start, people, label, warnings),
            }
            ticket_price = (item.get("ticket") or {}).get("adult_price") if item_type == "attraction" else None
            try:
                price = yuan(ticket_price or item.get("cost"))
            except (ValueError, InvalidOperation) as exc:
                missing_prices.append(f"{label}：{exc}")
            else:
                activity.update(price=float(price), cost=float(price * people))
            activities.append(activity)
            previous = activity
        days.append({"day": day_index, "activities": activities})

    if missing_prices and not allow_incomplete:
        raise ValueError("\n".join([*missing_prices, "可加 --allow-incomplete 导出供诊断的文件"]))
    warnings.extend(missing_prices)
    return {
        "people_number": people,
        "start_city": trip["origin"],
        "target_city": trip["destination"],
        "itinerary": days,
    }, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="保存的 /chat、/plan 或 /plan-from-text JSON 响应")
    parser.add_argument("output", type=Path, help="ChinaTravel/results/<method>/<uid>.json")
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="允许导出缺少必填价格的诊断文件",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("输出文件必须与输入文件不同")
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result, warnings = convert(payload, allow_incomplete=args.allow_incomplete)
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"导出失败：{exc}\n")
    for warning in warnings:
        print(f"注意：{warning}", file=sys.stderr)
    print(args.output)


if __name__ == "__main__":
    main()
