"""验证 Trip.com 国内往返机票结果页能否读到航班和票价。"""

import asyncio
import os
import re
from datetime import date
from urllib.parse import urlencode, urlsplit

import pytest
from playwright.async_api import Error as PlaywrightError

from backend.tools.transport.flight_web_tools import open_browser_page


ENDPOINT = "https://sg.trip.com/chinaflights/showfarefirst"
FIXED_PARAMS = {"lowpricesource": "searchform", "searchboxarg": "t"}
FARE = re.compile(r"(?:HK\$|HKD|港幣|港币)\s*[\d,，]+(?:\.\d{1,2})?", re.I)
FLIGHT_NUMBER = re.compile(r"(?<![A-Z\d])[A-Z][A-Z0-9]\s?\d{3,4}(?![A-Z\d])")
ACCESS_NOTICE = re.compile(r"人机验证|人機驗證|安全验证|安全驗證|verify (?:that )?you are human|access denied", re.I)


def _search_params() -> dict[str, str]:
    origin = os.getenv("FLIGHT_TEST_ORIGIN", "szx").strip().lower()
    destination = os.getenv("FLIGHT_TEST_DESTINATION", "ctu").strip().lower()
    city_ids = {"szx": "30", "ctu": "28"}
    origin_id = os.getenv("FLIGHT_TEST_ORIGIN_CITY_ID", city_ids.get(origin, ""))
    destination_id = os.getenv("FLIGHT_TEST_DESTINATION_CITY_ID", city_ids.get(destination, ""))
    assert origin_id.isdecimal() and destination_id.isdecimal(), "新城市需要同时配置 Trip.com 城市 ID"
    departure = date.fromisoformat(os.getenv("FLIGHT_TEST_DEPARTURE", "2026-11-30"))
    return_date = date.fromisoformat(os.getenv("FLIGHT_TEST_RETURN_DATE", "2026-12-02"))
    assert return_date >= departure, "返程日期不能早于去程日期"
    party_size = int(os.getenv("FLIGHT_TEST_ADULTS", "1"))
    assert party_size > 0, "乘客数必须为正整数"

    return {
        "dcity": origin, "acity": destination, "dcityid": origin_id, "acityid": destination_id,
        "ddate": departure.isoformat(), "rdate": return_date.isoformat(), "triptype": "rt",
        "class": "y", "quantity": str(party_size), "nonstoponly": "off", "locale": "zh-SG", "curr": "HKD",
        **FIXED_PARAMS,
    }


def _same_site(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.hostname == "sg.trip.com"


async def _read_results(url: str) -> str:
    async with open_browser_page(headless=False, allow_navigation=_same_site) as page:
        response = await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        status = response.status if response is not None else "无响应"
        print(f"[HTTP 状态] {status}", flush=True)
        await asyncio.sleep(15)

        print(f"[落地页] {page.url}", flush=True)
        print(f"[标题] {await page.title()}", flush=True)
        if response is not None and not response.ok:
            content_type = await response.header_value("content-type")
            print(f"[错误响应类型] {content_type or '未知'}", flush=True)
            try:
                error_text = (await page.locator("body").inner_text(timeout=3_000)).strip()
            except PlaywrightError:
                error_text = "未能读取错误页文字"
            print(f"[错误页文字]\n{error_text[:1_600] or '正文为空'}", flush=True)
            pytest.fail(f"Trip.com 返回 HTTP {status}，落地页 {page.url}", pytrace=False)
        return (await page.locator("body").inner_text(timeout=5_000)).strip()


@pytest.mark.skipif(
    os.getenv("RUN_FLIGHT_TICKET_AGENT_LIVE_TESTS") != "1",
    reason="设置 RUN_FLIGHT_TICKET_AGENT_LIVE_TESTS=1 后查询 Trip.com 实站",
)
def test_tripcom_returns_live_fares() -> None:
    params = _search_params()
    url = f"{ENDPOINT}?{urlencode(params)}"
    print(f"\n[查询网址] {url}", flush=True)
    try:
        body = asyncio.run(_read_results(url))
    except PlaywrightError as exc:
        pytest.fail(f"Playwright 无法读取 Trip.com：{exc}", pytrace=False)

    print(f"[页面原文节选]\n{body[:2_500]}", flush=True)
    if ACCESS_NOTICE.search(body):
        pytest.fail("Trip.com 页面要求验证或限制访问", pytrace=False)
    flight_numbers = list(dict.fromkeys(FLIGHT_NUMBER.findall(body)))
    fares = list(dict.fromkeys(FARE.findall(body)))
    print(f"[匹配航班号] {flight_numbers[:10]}", flush=True)
    print(f"[匹配票价] {fares[:10]}", flush=True)
    assert flight_numbers and fares, "页面原文未同时匹配到航班号和港币票价"
