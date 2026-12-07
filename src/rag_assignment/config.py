"""Project settings, read from environment variables and the `.env` file at the project root.

Every field can be overridden in `.env` by its upper-case name, e.g. `LLM_MODEL=gpt-4.1-mini`.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM: OpenAI through langchain-openai ---
    openai_api_key: SecretStr | None = None
    llm_model: str = "gpt-5.4-mini"
    llm_temperature: float = 0.0
    # "none" turns reasoning off on GPT-5.x, which is also what lets them accept a temperature.
    # Set None for models without reasoning (gpt-4.1, gpt-4o).
    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = "none"
    llm_max_output_tokens: int = 1024
    llm_max_retries: int = 6
    # Client-side throttle for low rate limits; None = no limit.
    llm_requests_per_minute: float | None = None

    # --- Embeddings ---
    embedding_model: str = "keepitreal/vietnamese-sbert"
    embedding_device: str | None = None  # None = cuda when available, else cpu

    # --- Paths (relative values are resolved against the project root) ---
    documents_dir: Path = PROJECT_ROOT / "Dataset" / "export_1"
    qa_path: Path = PROJECT_ROOT / "RES.xlsx"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    @field_validator("documents_dir", "qa_path", "artifacts_dir")
    @classmethod
    def _resolve_relative(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @property
    def vectorstores_dir(self) -> Path:
        return self.artifacts_dir / "vectorstores"

    @property
    def results_dir(self) -> Path:
        return self.artifacts_dir / "results"


@lru_cache
def get_settings() -> Settings:
    return Settings()
