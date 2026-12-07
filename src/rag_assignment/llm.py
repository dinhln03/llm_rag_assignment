"""The project's LLM: an OpenAI model as a LangChain chat model."""

from typing import Any

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

from rag_assignment.config import get_settings


def get_llm(**overrides: Any) -> ChatOpenAI:
    """Build the OpenAI chat model from Settings.

    Keyword arguments override single parameters, e.g. `get_llm(temperature=0.3)`.
    """
    settings = get_settings()
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is missing: add it to the .env file at the project root.")

    rate_limiter = None
    if settings.llm_requests_per_minute:
        rate_limiter = InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )

    params: dict[str, Any] = {
        "model": settings.llm_model,
        "api_key": settings.openai_api_key,
        "temperature": settings.llm_temperature,
        "reasoning_effort": settings.llm_reasoning_effort,
        "max_tokens": settings.llm_max_output_tokens,
        "max_retries": settings.llm_max_retries,
        "rate_limiter": rate_limiter,
    }
    params.update(overrides)
    return ChatOpenAI(**params)
