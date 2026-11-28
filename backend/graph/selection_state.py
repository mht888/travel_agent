"""景点初选工作流状态。

工作流接收明确的输入（city / interests）
和明确的产物（一份按兴趣排好序的 AttractionRanking）。
"""

from typing import Any

from backend.graph.nodes import ToolCallingState


class AttractionSelectionState(ToolCallingState, total=False):
    """agent ↔ tools 循环状态 + 一次性排序结果。"""

    # 输入
    city: str
    interests: list[str]

    # 产物：AttractionRanking 的 JSON 形式
    ranking: dict[str, Any] | None
    # 产物：由 ranking 组装出的 Attraction JSON 列表（坐标可能因编码失败为空）
    attractions: list[dict[str, Any]]
    restaurants: list[dict[str, Any]]
    selection_summary: str | None

    # 排序失败原因集中放在这里
    warnings: list[str]
