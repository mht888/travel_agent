"""绑定到单次行程请求的主 Agent 工具。"""

from typing import TYPE_CHECKING, Annotated

from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import Field

from backend.schemas.agent_protocol import AgentName, AssignmentInputs
from backend.tools.tool_results import error_result, handle_validation_error

if TYPE_CHECKING:
    from backend.graph.itinerary.autonomous_itinerary import ItinerarySession


def build_itinerary_lead_tools(session: "ItinerarySession") -> list[BaseTool]:
    @tool
    async def spawn_teammate(
        role: AgentName, instruction: Annotated[str, Field(max_length=1000)] = "",
        inputs: AssignmentInputs | None = None,
    ) -> dict:
        """启动队友并立即返回任务和队友 ID。attraction 搜景点，restaurant 按目的地城市搜餐厅（省略 instruction，可传 inputs.restaurant），hotel 搜酒店（inputs.selection_request_id），planner 排程（inputs.matrix_id，可选 inputs.weather_id），attraction_ticket 查景点门票（inputs.draft_id）。train_ticket 查去哪儿火车票（inputs.train_query），flight_ticket 查 KAYAK 机票（inputs.flight_query）。交通查询不传 origin 时沿用可用于该交通方式的行程出发地。每个角色只启动一次。"""
        return session.dispatch(role, inputs, instruction)

    @tool
    async def send_message(
        teammate_id: str, instruction: Annotated[str, Field(max_length=1000)] = "",
        inputs: AssignmentInputs | None = None,
    ) -> dict:
        """向同一个队友交代补查或重排，立即返回新任务 ID。餐厅补查省略 instruction，可用 inputs.restaurant 指定餐别、人均预算和候选数量；其他队友须提供 instruction。未指定的输入沿用最近一次任务。换航线、车站、日期或航班条件时传新的 flight_query 或 train_query。新查询省略 origin 时沿用行程出发地。"""
        return session.dispatch(None, inputs, instruction, teammate_id=teammate_id)

    @tool
    async def wait_for_results(
        request_ids: Annotated[list[str], Field(min_length=1, max_length=12)],
        timeout_seconds: Annotated[int, Field(ge=0, le=25)] = 15,
    ) -> dict:
        """等待任务回执。交通任务退避时会立即返回 retry_scheduled、原因和预计重试时间，请稍后使用同一任务 ID 查询。timeout_seconds=0 可查看当前状态。"""
        return await session.wait(request_ids, timeout_seconds)

    @tool
    async def query_trip_weather() -> dict:
        """查询旅行日期的天气，返回可交给排程队友的 weather_id。日期未知或暂无预报时可省略天气。"""
        return await session.get_weather()

    @tool
    async def build_route_matrix(selection_request_id: str) -> dict:
        """用已完成的景点筛选任务计算交通矩阵，返回 matrix_id。"""
        return await session.get_routes(selection_request_id)

    @tool
    async def assemble_itinerary(
        planner_request_id: str, restaurant_request_id: str | None = None,
        hotel_request_id: str | None = None, include_meals: bool = True,
    ) -> dict:
        """生成带时间轴的草稿。默认搜索每日首个景点附近的早餐，不安排晚餐。用户自理早餐时设 include_meals=false。"""
        return await session.assemble(planner_request_id, restaurant_request_id, hotel_request_id, include_meals)

    @tool
    async def calculate_trip_budget(
        draft_id: str, ticket_request_ids: Annotated[list[str] | None, Field(max_length=12)] = None,
    ) -> dict:
        """按草稿和已完成的同草稿门票任务预览预算，此操作不会提交行程。"""
        return session.budget(draft_id, ticket_request_ids or [])

    @tool
    async def submit_itinerary(
        draft_id: str, ticket_request_ids: Annotated[list[str] | None, Field(max_length=12)] = None,
        transport_request_ids: Annotated[list[str] | None, Field(max_length=12)] = None,
    ) -> dict:
        """校验并交付草稿。可指定景点门票和交通报价任务 ID。省略交通 ID 时汇总所有已派发的交通任务。终止失败的交通任务会保留手动查询链接。"""
        return session.submit(draft_id, ticket_request_ids or [], transport_request_ids)

    tools = [spawn_teammate, send_message, wait_for_results, query_trip_weather, build_route_matrix,
             assemble_itinerary, calculate_trip_budget, submit_itinerary]
    for entry in tools:
        entry.handle_tool_error = _handle_tool_error
        entry.handle_validation_error = handle_validation_error
    return tools


def _handle_tool_error(error: ToolException) -> str:
    return error_result("action_unavailable", str(error))
