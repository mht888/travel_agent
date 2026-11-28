"""行程使用中文城市名，兼容常用英文城市名和中文全称。"""

import re

CITY_ALIASES = {
    "tokyo": "东京", "東京都": "东京",
    "osaka": "大阪", "大阪市": "大阪",
    "kyoto": "京都", "京都市": "京都",
    "seoul": "首尔", "bangkok": "曼谷",
    "singapore": "新加坡", "paris": "巴黎",
    "london": "伦敦", "new york": "纽约",
    "nanning": "南宁", "南宁市": "南宁",
    "chengdu": "成都", "成都市": "成都",
    "beijing": "北京", "北京市": "北京",
    "shanghai": "上海", "上海市": "上海",
    "guangzhou": "广州", "广州市": "广州",
    "shenzhen": "深圳", "深圳市": "深圳",
    "hangzhou": "杭州", "杭州市": "杭州",
    "chongqing": "重庆", "重庆市": "重庆",
    "wuhan": "武汉", "武汉市": "武汉",
    "nanjing": "南京", "南京市": "南京",
    "xian": "西安", "xi'an": "西安", "西安市": "西安",
    "guilin": "桂林", "桂林市": "桂林",
    "hong kong": "香港", "macau": "澳门",
}

_HAN = re.compile(r"[\u3400-\u9fff]")
_KNOWN_CITIES = sorted(set(CITY_ALIASES.values()), key=len, reverse=True)


def canonical_city_name(value: str) -> str:
    """统一已知别名，保留其他名称供调用方按场景校验。"""
    clean = " ".join(value.split())
    return CITY_ALIASES.get(clean.casefold(), clean)


def require_chinese_city_name(value: str) -> str:
    city = canonical_city_name(value)
    if not city:
        raise ValueError("destination 不能为空白")
    if not _HAN.search(city) or re.search(r"[A-Za-z]", city):
        raise ValueError("无法识别城市的中文名称，请提供中文城市名")
    return city


def require_origin_city(value: str) -> str:
    """归一化出发城市，并处理城市名开头的常见车站和机场。"""
    city = require_chinese_city_name(value)
    if city in _KNOWN_CITIES:
        return city
    is_terminal = city.endswith(("站", "机场", "機場"))
    for known in _KNOWN_CITIES:
        if city.startswith(known) and (is_terminal or city.removeprefix(known) in {"东", "南", "西", "北"}):
            return known
    if is_terminal:
        raise ValueError("无法从车站或机场确认出发城市，请提供城市名")
    return city
