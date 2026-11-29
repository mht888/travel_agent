"""Capture LangChain usage before structured-output parsing."""

import asyncio
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult

from backend.services.observability.usage import active_usage, model_usage_provider


class _ModelUsageCallback(BaseCallbackHandler):
    run_inline = True

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, metadata=None, **kwargs) -> None:
        if collector := active_usage.get():
            metadata = metadata or {}
            collector.start_model_call(
                f"langchain:{run_id}", metadata.get("usage_stage", "Model"),
                metadata.get("ls_model_name", "unknown"), metadata.get("usage_provider"),
            )

    def _finish(self, run_id: UUID, response: LLMResult | None, status: str) -> None:
        if collector := active_usage.get():
            output = (response.llm_output or {}) if response is not None else {}
            generations = response.generations[0] if response and response.generations else []
            generation = generations[0] if generations else None
            message = generation.message if isinstance(generation, ChatGeneration) else None
            response_metadata = getattr(message, "response_metadata", {})
            collector.finish_model_call(
                f"langchain:{run_id}",
                model=response_metadata.get("model_name") or output.get("model_name"),
                usage=output.get("token_usage") or response_metadata.get("token_usage"),
                fallback_usage=getattr(message, "usage_metadata", None),
                status=status,
            )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs) -> None:
        self._finish(run_id, response, "ok")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, response=None, **kwargs) -> None:
        status = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
        self._finish(run_id, response if isinstance(response, LLMResult) else None, status)


_callback = _ModelUsageCallback()


def model_usage_options(base_url: str | None, stage: str) -> dict:
    return {
        "callbacks": [_callback],
        "metadata": {"usage_provider": model_usage_provider(base_url), "usage_stage": stage},
    }
