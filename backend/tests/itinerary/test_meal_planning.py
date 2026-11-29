import asyncio
import json
from datetime import time
from unittest.mock import AsyncMock

from backend.schemas.attraction import Attraction
from backend.schemas.common import GeoPoint, Provenance
from backend.schemas.planner import DayPlan, ItineraryDraft
from backend.schemas.restaurant import Restaurant
from backend.schemas.route import RouteMatrix
from backend.schemas.trip import TripRequirements
from backend.services.planning.itinerary_builder import build_itinerary
from backend.services.planning.meal_planning import add_breakfasts, add_restaurant_suggestions
from backend.services.planning.trip_data import GaodeTripData
from backend.terminal import _print_itinerary


def test_daily_meal_output_reserves_dinner_and_lists_choices_separately(capsys):
    provenance = Provenance(source="test")
    locations = [GeoPoint(lat=22.8, lng=lng) for lng in (108.3, 108.4)]
    attractions = [
        Attraction(
            id=f"a{index}", name=name, city="南宁", location=locations[index],
            category=category, estimated_duration_minutes=minutes, provenance=provenance,
        )
        for index, (name, category, minutes) in enumerate([
            ("博物馆", "culture", 180), ("夜市", "nightlife", 60),
        ])
    ]
    restaurants = [
        Restaurant(
            id=f"r{index}", name=f"餐厅{index}", city="南宁", cuisines=["川菜"],
            location=GeoPoint(lat=22.8, lng=lng), provenance=provenance,
        )
        for index, lng in enumerate((108.31, 108.32))
    ]
    ids = [item.id for item in attractions]
    trip = TripRequirements(destination="南宁", origin="广州", duration_days=1)
    matrix = RouteMatrix(city="南宁", mode="walk", attraction_ids=ids, entries=[{
        "from_id": ids[0], "to_id": ids[1], "mode": "walk", "duration_minutes": 15, "provenance": provenance,
    }])
    itinerary = build_itinerary(
        trip, ItineraryDraft(days=[DayPlan(day_index=1, attraction_ids=ids)]),
        attractions, matrix, reserve_dinner=True, require_routes=True,
    )
    tool = AsyncMock()
    tool.ainvoke.side_effect = [
        json.dumps({"ok": True, "items": [
            {"id": "breakfast", "name": "早茶铺", "location": {"lat": 22.8, "lng": 108.301}},
        ]}),
        json.dumps({"ok": True, "data": {"results": [
            {"origin_id": 2, "distance": 2400}, {"origin_id": 1, "distance": 1000},
        ]}}),
        json.dumps({"ok": True, "data": {"results": [
            {"origin_id": 1, "distance": 9000}, {"origin_id": 2, "distance": 8000},
        ]}}),
    ]
    data = GaodeTripData(tool, concurrency=1)

    async def prepare():
        await add_breakfasts(itinerary, attractions, data)
        await add_restaurant_suggestions(itinerary, attractions, restaurants, data)

    asyncio.run(prepare())
    day = itinerary.days[0]
    assert day.theme == "博物馆、夜市游览"
    assert [item.name for item in day.items] == ["早茶铺", "博物馆", "晚餐（自选）", "夜市"]
    assert day.items[2].start_time == time(17, 30)
    assert day.items[2].end_time == time(18, 30)
    assert day.items[3].start_time == time(18, 45)
    requests = [call.args[0] for call in tool.ainvoke.await_args_list]
    assert [request["action"] for request in requests] == ["around_search", "distance", "distance"]
    assert requests[0]["limit"] == 5
    assert all("|" in request["origin"] for request in requests[1:])
    assert [(item.lunch_distance_meters, item.dinner_distance_meters) for item in day.restaurant_suggestions] == [
        (1000, 9000), (2400, 8000),
    ]
    _print_itinerary(itinerary)
    output = capsys.readouterr().out
    assert "博物馆、夜市游览" in output
    assert "早餐：早茶铺" in output
    assert "餐厅：餐厅0（川菜） · 距午间景点「博物馆」1.00 km" in output
