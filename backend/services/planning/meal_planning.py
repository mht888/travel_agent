"""为当天首个景点匹配附近的早餐。"""

import asyncio
import logging
from collections.abc import Sequence
from datetime import time
from math import ceil

from backend.schemas.attraction import Attraction
from backend.schemas.common import DataStatus, Provenance, TransportMode
from backend.schemas.itinerary import (
    Itinerary, ItineraryItem, ItineraryItemType, RestaurantSuggestion, TransportLeg,
)
from backend.schemas.restaurant import Restaurant
from backend.services.planning.trip_data import GaodeTripData
from backend.tools.mcp.gaode_mcp_tools import haversine_meters


logger = logging.getLogger(__name__)
BREAKFAST_CANDIDATE_LIMIT = 5
BREAKFAST_DURATION_MINUTES = 45
WALK_METERS_PER_MINUTE = 75
METERS_PER_RATING_POINT = 200


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


async def add_breakfasts(
    itinerary: Itinerary, attractions: Sequence[Attraction], data: GaodeTripData
) -> None:
    locations = {item.id: item.location for item in attractions}
    used_ids: set[str] = set()
    for day in itinerary.days:
        anchor = next((item for item in day.items if item.attraction_id in locations), None)
        if anchor is None:
            continue
        point = locations.get(anchor.attraction_id)
        if point is None:
            continue
        try:
            candidates = await data.nearby_restaurants(
                itinerary.trip.destination, point, keywords="早餐", limit=BREAKFAST_CANDIDATE_LIMIT
            )
        except Exception as exc:
            logger.warning("第 %s 天早餐搜索失败（%s）", day.day_index, type(exc).__name__)
            candidates = []

        options = []
        for restaurant in candidates[:BREAKFAST_CANDIDATE_LIMIT]:
            if restaurant.id in used_ids:
                continue
            distance = haversine_meters(point, restaurant.location)
            walk_minutes = ceil(distance / WALK_METERS_PER_MINUTE)
            latest = min(9 * 60, _minutes(anchor.start_time) - walk_minutes)
            windows = [(7 * 60, latest)]
            if day.date and restaurant.opening_hours:
                windows = [
                    (max(7 * 60, _minutes(interval.opens_at)), min(latest, _minutes(interval.closes_at)))
                    for interval in restaurant.opening_hours
                    if interval.weekday == day.date.weekday()
                ]
            end = max(
                (end for start, end in windows if end - start >= BREAKFAST_DURATION_MINUTES),
                default=None,
            )
            if end is not None:
                score = distance - METERS_PER_RATING_POINT * (restaurant.rating or 0)
                options.append((score, distance, restaurant, end, walk_minutes))

        if not options:
            itinerary.warnings.append(f"第 {day.day_index} 天未找到符合时段的附近早餐餐厅")
            continue

        _, distance, restaurant, end, walk_minutes = min(
            options, key=lambda option: (option[0], option[1], option[2].id),
        )
        used_ids.add(restaurant.id)
        breakfast = ItineraryItem(
            seq=1, type=ItineraryItemType.RESTAURANT, name=restaurant.name,
            restaurant_id=restaurant.id, meal="breakfast", cost=restaurant.average_price,
            start_time=time(*divmod(end - BREAKFAST_DURATION_MINUTES, 60)),
            end_time=time(*divmod(end, 60)),
        )
        leg = TransportLeg(
            mode=TransportMode.WALK, duration_minutes=walk_minutes, distance_meters=distance,
            provenance=Provenance(source="estimated:straight_line", status=DataStatus.ESTIMATED),
        )
        if day.items[0] is anchor:
            day.items[0] = anchor.model_copy(update={"transport_from_previous": leg})
        items = [breakfast, *day.items]
        day.items = [item.model_copy(update={"seq": index}) for index, item in enumerate(items, start=1)]


async def add_restaurant_suggestions(
    itinerary: Itinerary, attractions: Sequence[Attraction], candidates: Sequence[Restaurant], data: GaodeTripData,
) -> None:
    if not candidates:
        return
    restaurants = list({restaurant.id: restaurant for restaurant in candidates}.values())
    origins = [restaurant.location for restaurant in restaurants]
    locations = {item.id: item.location for item in attractions if item.location is not None}
    day_anchors = []
    noon = 12 * 60
    for day in itinerary.days:
        visits = [item for item in day.items if item.attraction_id in locations]
        if not visits:
            continue
        lunch = min(
            visits, key=lambda item: max(_minutes(item.start_time) - noon, noon - _minutes(item.end_time), 0),
        )
        dinner = next((item for item in visits if _minutes(item.start_time) >= 18 * 60), visits[-1])
        day_anchors.append((day, lunch, dinner))

    anchor_ids = dict.fromkeys(item.attraction_id for _, lunch, dinner in day_anchors for item in (lunch, dinner))
    measured = await asyncio.gather(*(data.straight_distances(origins, locations[anchor_id]) for anchor_id in anchor_ids))
    distances = dict(zip(anchor_ids, measured))
    for day, lunch, dinner in day_anchors:
        day.lunch_anchor, day.dinner_anchor = lunch.name, dinner.name
        day.restaurant_suggestions = sorted(
            (
                RestaurantSuggestion(
                    restaurant_id=restaurant.id, name=restaurant.name, cuisines=restaurant.cuisines,
                    lunch_distance_meters=lunch_distance, dinner_distance_meters=dinner_distance,
                )
                for restaurant, lunch_distance, dinner_distance in zip(
                    restaurants, distances[lunch.attraction_id], distances[dinner.attraction_id],
                )
            ),
            key=lambda suggestion: (
                min(suggestion.lunch_distance_meters, suggestion.dinner_distance_meters), suggestion.name,
            ),
        )
