"""Application configuration (Pydantic v2, DeepSeek-first)."""

from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # DeepSeek API (default) + OpenAI-compatible override
    deepseek_api_key: Optional[str] = Field(default=None, alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        alias="DEEPSEEK_BASE_URL",
    )
    # Optional fallback env vars for generic OpenAI-compatible servers (vLLM/Ollama/etc.)
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: Optional[str] = Field(default=None, alias="OPENAI_BASE_URL")

    # Model roles
    generator_model: str = Field(default="deepseek-chat", alias="GENERATOR_MODEL")
    critic_model: str = Field(default="deepseek-chat", alias="CRITIC_MODEL")

    # Synthesis loop control
    quality_threshold: float = Field(default=8.5, ge=0.0, le=10.0)
    max_iterations: int = Field(default=3, ge=1, le=10)
    stall_patience: int = Field(default=2, ge=1, le=5)
    best_of_n: int = Field(default=2, ge=1, le=5)
    enable_evolution: bool = Field(default=True)
    enable_swap_check: bool = Field(default=True)
    include_reasoning_trace: bool = Field(default=True)

    # Preference-pair (DPO/ORPO) harvesting
    dpo_min_score_margin: float = Field(default=0.8, ge=0.0, le=10.0)

    # Concurrency, retry & sandbox limits
    max_concurrency: int = Field(default=4, ge=1, le=64)
    request_timeout: float = Field(default=90.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1, le=10)
    sandbox_timeout: float = Field(default=5.0, gt=0.0, le=30.0)
    sandbox_memory_mb: int = Field(default=256, ge=64, le=2048)

    # Approximate DeepSeek pricing (CNY per 1M tokens) for budget telemetry
    price_chat_cache_hit_cny: float = 0.2
    price_chat_cache_miss_cny: float = 2.0
    price_chat_output_cny: float = 3.0
    price_reasoner_cache_hit_cny: float = 0.2
    price_reasoner_cache_miss_cny: float = 2.0
    price_reasoner_output_cny: float = 3.0

    @property
    def api_key(self) -> Optional[str]:
        return self.deepseek_api_key or self.openai_api_key

    @property
    def base_url(self) -> str:
        if self.deepseek_api_key:
            return self.deepseek_base_url
        return self.openai_base_url or self.deepseek_base_url


settings = Settings()
