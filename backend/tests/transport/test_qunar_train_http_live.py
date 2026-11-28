"""直达去哪儿火车票结果页，读取渲染后的可见报价。"""

import asyncio
import json
import os
from datetime import date, datetime, timedelta, timezone

import pytest

from backend.tools.registry import build_tools


DEFAULT_CITY_PAIRS = (
    pytest.param("深圳", "北京", id="shenzhen-beijing"),
    pytest.param("北京", "上海", id="beijing-shanghai"),
    pytest.param("广州", "长沙", id="guangzhou-changsha"),
    pytest.param("成都", "重庆", id="chengdu-chongqing"),
)


def _city_pairs():
    origin = os.getenv("QUNAR_TRAIN_ORIGIN")
    destination = os.getenv("QUNAR_TRAIN_DESTINATION")
    if origin or destination:
        return (pytest.param(origin or "深圳", destination or "北京", id="custom-route"),)
    return DEFAULT_CITY_PAIRS


@pytest.mark.skipif(
    os.getenv("RUN_QUNAR_TRAIN_RESULT_LIVE_TESTS") != "1",
    reason="设置 RUN_QUNAR_TRAIN_RESULT_LIVE_TESTS=1 后打开去哪儿结果页",
)
@pytest.mark.parametrize("origin,destination", _city_pairs())
def test_qunar_train_results_show_prices(origin: str, destination: str) -> None:
    tomorrow = datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=1)
    departure = date.fromisoformat(os.getenv("QUNAR_TRAIN_DEPARTURE", tomorrow.isoformat()))

    [train_tool] = build_tools(["search_trains_web"])
    query = {"origin": origin, "destination": destination, "departure": departure.isoformat()}
    result = asyncio.run(train_tool.ainvoke({"query": query}))

    print(json.dumps(result, ensure_ascii=False, indent=2))
    assert result["status"] == "ok", f"未读到车次和票价：{result['status']}"
