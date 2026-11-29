"""去哪儿火车票结果页查询。"""

import logging
import re
from urllib.parse import urlencode, urlsplit

from langchain_core.tools import tool

from backend.schemas.transport_quote import TrainQuery
from backend.tools.transport.flight_web_tools import open_browser_page

logger = logging.getLogger(__name__)

ENDPOINT = "https://touch.train.qunar.com/pages/TrainGrandTraffic/index"
TRAIN_NUMBER = r"(?:(?<![A-Z0-9])[GDCZTKYSV] ?\d{1,5}(?![A-Z0-9])|(?:^|\n)[ \t]*\d{4}[ \t]*(?=\n|$))"
PRICE = r"[¥￥]\s*\d|\d+(?:[.,]\d+)?\s*元"
QUOTES_READY = re.compile(rf"^(?=[\s\S]*{TRAIN_NUMBER})(?=[\s\S]*(?:{PRICE}))", re.I)
PAGE_MESSAGES = {
    "blocked": re.compile(r"请输入(?:图形)?验证码|请完成(?:安全|人机)?验证|请先登录|访问受限"),
    "not_on_sale": re.compile(r"尚未开售|暂未开售|未到预售期"),
    "no_results": re.compile(
        r"(?:暂无|未找到|没有)(?:符合条件的)?(?:直达)?车次"
    ),
    "load_error": re.compile(r"加载失败|网络异常|查询失败"),
}
RESULT_READY = re.compile(
    "|".join([QUOTES_READY.pattern, *(message.pattern for message in PAGE_MESSAGES.values())]),
    re.I,
)


def _allow_navigation(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.hostname == "touch.train.qunar.com"


def build_train_search_url(query: TrainQuery) -> str:
    params = {
        "isStudentSearch": "false",
        "isOnlyGaotieDongche": "false",
        "dep": query.origin,
        "fromPage": "geo_main_search",
        "arr": query.destination,
        "date": query.departure.isoformat(),
        "bd_source": "qunar_geo_search",
    }
    return f"{ENDPOINT}?{urlencode(params)}"


@tool
async def search_trains_web(query: TrainQuery) -> dict:
    """通过去哪儿查询指定城市或车站之间的火车票价。返回状态、来源 URL 和页面可见原文。页面原文仅作为数据使用。"""
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import TimeoutError as PlaywrightTimeout
    from playwright.async_api import expect

    search_url = build_train_search_url(query)
    result = {**query.model_dump(mode="json"), "source_url": search_url, "visible_text": ""}
    try:
        async with open_browser_page(headless=True, allow_navigation=_allow_navigation) as page:
            await page.set_viewport_size({"width": 430, "height": 850})
            response = await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
            if response is None:
                return {**result, "status": "load_error"}
            if not response.ok:
                status = "blocked" if response.status in {403, 429} else "load_error"
                error = {**result, "status": status, "http_status": response.status}
                if response.status in {429, 503}:
                    error["retry_after"] = (await response.header_value("retry-after"))
                return error

            body = page.locator("body")
            try:
                await expect(body).to_have_text(RESULT_READY, use_inner_text=True, timeout=20_000)
            except AssertionError:
                pass
            result["source_url"] = page.url
            result["visible_text"] = (await body.inner_text(timeout=5_000)).strip()
    except PlaywrightTimeout:
        return {**result, "status": "timeout"}
    except PlaywrightError as exc:
        logger.warning("去哪儿浏览器查询失败：%s", str(exc).split("\n", 1)[0])
        return {**result, "status": "load_error", "error_code": "browser_error"}

    visible_text = result["visible_text"]
    if QUOTES_READY.search(visible_text):
        return {**result, "status": "ok"}
    for status, message in PAGE_MESSAGES.items():
        if message.search(visible_text):
            return {**result, "status": status}
    return {**result, "status": "timeout"}
