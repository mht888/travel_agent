"""应用配置。

约定：
- 所有配置只从环境变量 / .env 读取，其他模块不要直接读 os.environ。
- .env 按「当前工作目录」解析，所以启动命令要在 travel_agent/ 下执行。
"""

from datetime import time
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AgentModelRole = Literal[
    "lead", "attraction", "restaurant", "hotel", "planner", "attraction_ticket", "flight_ticket",
    "trip_chat", "requirement", "fx",
]
TokenRate = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class TokenPrices(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: TokenRate
    output: TokenRate
    cached_input: TokenRate | None = None


class ModelPrices(BaseModel):
    model_config = ConfigDict(extra="forbid")

    off_peak: TokenPrices
    peak: TokenPrices | None = None
    peak_windows: list[tuple[time, time]] = Field(default_factory=list)
    timezone: str = "Asia/Shanghai"
    peak_weekdays_only: bool = False
    exclude_china_holidays: bool = False

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        if bool(self.peak_windows) != (self.peak is not None):
            raise ValueError("peak 和 peak_windows 须同时配置")
        if any(start.tzinfo or end.tzinfo or start == end for start, end in self.peak_windows):
            raise ValueError("peak_windows 须使用起止不同的本地时间")
        try:
            ZoneInfo(self.timezone)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError("timezone 须使用有效的 IANA 时区") from exc
        return self


class Settings(BaseSettings):
    """全局配置。字段名即环境变量名（大小写不敏感）。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- 应用 ---
    app_name: str = "Travel Agent"
    app_env: Literal["dev", "test", "prod"] = "dev"
    debug: bool = True
    api_prefix: str = "/api"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- 第一阶段强制 Mock；接入真实 API 后由 .env 覆盖 ---
    mock_mode: bool = True

    # --- 外部服务凭据（第一阶段留空，mock_mode=True 时不应被读取）---
    openai_api_key: str | None = None
    google_maps_api_key: str | None = None

    # --- OpenAI（第 4 阶段：需求提取）---
    # 没填 key 时 RequirementService 自动降级为规则解析，不会阻塞开发与测试
    openai_model: ModelName | None = None
    openai_base_url: str | None = None
    openai_timeout_seconds: float = 30.0
    agent_models: dict[AgentModelRole, ModelName] = Field(default_factory=dict)
    llm_model_prices: dict[ModelName, ModelPrices] = Field(default_factory=dict)

    # 单用户本地运行时可启用长期旅行偏好。
    travel_memory_enabled: bool = False
    travel_memory_path: Path = Path(".memory/travel_preferences.json")

    # --- 百度地图 Place API（景点候选池）---
    baidu_maps_ak: str | None = None
    baidu_place_timeout_seconds: float = Field(10.0, gt=0)

    # --- 博查 Web Search MCP（Streamable HTTP，只用于时效性网页信息）---
    # 未配置 key 时不会注册工具，见 tools/bocha_mcp_tools.py
    bocha_mcp_enabled: bool = True
    bocha_apikey: str | None = None
    bocha_mcp_url: str = "https://mcp.bochaai.com/mcp"
    bocha_mcp_timeout_seconds: float = Field(20.0, gt=0)
    # 一次 run 里 Agent 可能并行搜多个关键词，按 0.036 元/次控制并发
    bocha_mcp_max_concurrency: int = Field(3, ge=1, le=10)
    tavily_apikey: str | None = Field(
        None, validation_alias=AliasChoices("tavily_apikey", "TAVILY_API_KEY")
    )
    metaso_apikey: str | None = Field(
        None, validation_alias=AliasChoices("metaso_apikey", "METASO_API_KEY", "mesota_api")
    )

    # --- 高德地图 MCP Server（酒店/餐厅 POI 及全部高德能力）---
    # 未配置 GAODE_MAPS_AK 时不会注册 gaode_mcp，见 tools/gaode_mcp_tools.py
    gaode_maps_enabled: bool = True
    gaode_maps_ak: str | None = None
    # 官方托管端点，ak 以 query 参数拼接：{url}?key=<AK>
    gaode_mcp_url: str = "https://mcp.amap.com/mcp"
    gaode_mcp_timeout_seconds: float = Field(30.0, gt=0)
    gaode_mcp_startup_timeout_seconds: float = Field(30.0, gt=0)
    # MCP 会话的整体并发上限（详情逐条补齐并单独限速）
    gaode_mcp_max_concurrency: int = Field(2, ge=1, le=20)

    # --- 景点兴趣排序（只走 LLM 评分）---
    attraction_ranking_timeout_seconds: float = Field(30.0, gt=0)

    # --- 数据库（第 3 阶段接入，现在只占位，不建连接）---
    database_url: str | None = None

    # --- 汇率定时同步 ---
    # 关闭后不会注册任何定时任务，也不会执行启动补偿；测试环境默认关闭
    fx_schedule_enabled: bool = True
    fx_refresh_hour: int = Field(6, ge=0, le=23)
    fx_refresh_minute: int = Field(0, ge=0, le=59)
    fx_timezone: str = "Asia/Shanghai"
    fx_job_timeout_seconds: float = Field(180.0, gt=0)
    # 距离上次抓取不足该值时跳过，避免服务重启后重复发布
    fx_min_refresh_interval_hours: float = Field(6.0, ge=0)
    # 锁文件超过该时间视为进程异常退出，可以被接管
    fx_lock_stale_minutes: int = Field(30, ge=1)
    # 手动刷新接口的 token；为空时 POST /fx/refresh 不可用
    fx_internal_token: str | None = None
    # 覆盖默认的 data/fx 目录，测试和部署用
    fx_data_dir: str | None = None

    # --- CORS ---
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    def model_for(self, role: AgentModelRole | None = None) -> str:
        model = self.agent_models.get(role) if role is not None else None
        if model := model or self.openai_model:
            return model
        raise ValueError("请设置 OPENAI_MODEL 或在 AGENT_MODELS 中设置当前 Agent 的模型")

    @field_validator("api_prefix")
    @classmethod
    def _normalize_api_prefix(cls, value: str) -> str:
        """把前缀统一成以 '/' 开头、不以 '/' 结尾的形式。"""
        normalized = value.strip()
        if not normalized:
            raise ValueError("api_prefix 不能为空")
        if not normalized.startswith("/"):
            normalized = f"/{normalized}"
        return normalized.rstrip("/") or "/"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """单例配置。API 依赖注入与测试共享同一个实例。"""
    return Settings()
