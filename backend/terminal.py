"""通过项目的对话路由在终端运行旅行 Agent。"""

import httpx
from fastapi import FastAPI
from pydantic import ValidationError

from backend.schemas.itinerary import Itinerary
from backend.schemas.trip_chat import TripChatRequest, TripChatResponse


def _print_itinerary(itinerary: Itinerary) -> None:
    for day in itinerary.days:
        heading = f"第 {day.day_index} 天"
        if day.date:
            heading += f" {day.date:%Y-%m-%d}"
        if day.theme:
            heading += f"  {day.theme}"
        print(f"\n{heading}")
        for item in day.items:
            label = "早餐：" if item.meal == "breakfast" else ""
            print(f"  {item.start_time:%H:%M}–{item.end_time:%H:%M}  {label}{item.name}")
        for suggestion in day.restaurant_suggestions:
            cuisines = f"（{'、'.join(suggestion.cuisines)}）" if suggestion.cuisines else ""
            print(
                f"  餐厅：{suggestion.name}{cuisines}"
                f" · 距午间景点「{day.lunch_anchor}」{suggestion.lunch_distance_meters / 1000:.2f} km"
                f" · 距晚间景点「{day.dinner_anchor}」{suggestion.dinner_distance_meters / 1000:.2f} km（直线）"
            )

    if itinerary.hotels:
        print("\n酒店候选")
        for hotel in itinerary.hotels:
            print(f"  {hotel.name}")

    for quote in itinerary.transport_quotes:
        label = "火车票" if quote.mode == "train" else "机票"
        print(f"\n{label}  {quote.origin} → {quote.destination}  {quote.departure:%Y-%m-%d}")
        for option in quote.options:
            suffix = "起" if option.price_type == "from" else ""
            print(f"  {option.label}  {option.amount} {option.currency}{suffix}")
        if not quote.options:
            print(f"  暂无可显示的报价（{quote.status}）")
        print(f"  查询来源  {quote.source_url}")

    if itinerary.budget and (total := itinerary.budget.total):
        print(f"\n费用合计  {total.amount} {total.currency}（{total.status.value}）")

    for warning in dict.fromkeys([*itinerary.warnings, *itinerary.unresolved_issues]):
        print(f"  提醒  {warning}")


async def run_terminal(app: FastAPI, *, api_prefix: str) -> None:
    """逐轮调用应用内的对话路由，沿用成功响应中的会话上下文。"""
    state: TripChatResponse | None = None
    print("旅行 Agent 已就绪。输入 /exit 退出。")
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        while True:
            try:
                message = input("\n你 > ").strip()
            except EOFError:
                print("\n已退出。")
                return
            if message.casefold() in {"/exit", "/quit"}:
                print("已退出。")
                return
            if not message:
                continue
            try:
                payload = TripChatRequest(
                    message=message,
                    session_id=state.session_id if state else None,
                    previous_draft=state.draft if state else None,
                    last_question=state.last_question if state else None,
                )
            except ValidationError as exc:
                print(f"Agent > {exc.errors()[0]['msg']}")
                continue
            result = await client.post(
                f"{api_prefix}/trips/chat", json=payload.model_dump(mode="json", exclude_none=True),
            )
            if result.is_error:
                print(f"Agent > 这条消息处理失败（HTTP {result.status_code}），请再试一次。")
                continue
            state = TripChatResponse.model_validate_json(result.content)
            print(f"Agent > {state.reply}")
            if state.itinerary:
                _print_itinerary(state.itinerary)
