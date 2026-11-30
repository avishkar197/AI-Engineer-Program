"""Step 2 - Configuration.

Every setting is read from environment variables prefixed with ``LLM_`` (or from a
``.env`` file). Nothing is hard-coded, so the same Docker image can run in dev,
staging and prod with different env vars (12-factor app principle).
"""

from functools import lru_cache
from typing import Annotated, List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),  # allow field names starting with "model_"
    )

    # ---------------- Service ----------------
    app_name: str = "llm-inference-service"
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    cors_origins: Annotated[List[str], NoDecode] = Field(default_factory=list)

    # ---------------- Engine ----------------
    # "mock" runs anywhere (no GPU) - used for local dev and tests.
    # "vllm" loads a real model on an NVIDIA GPU (Linux / WSL2 / Docker).
    engine_backend: Literal["vllm", "mock"] = "mock"
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"  # Hugging Face model id or local path
    served_model_name: Optional[str] = None  # public name clients send in "model"
    tensor_parallel_size: int = Field(1, ge=1)  # number of GPUs to shard the model over
    gpu_memory_utilization: float = Field(0.90, gt=0, le=1)
    max_model_len: Optional[int] = 4096  # context window (prompt + completion)
    dtype: str = "auto"
    trust_remote_code: bool = False
    mock_token_delay_ms: int = Field(20, ge=0)  # simulated per-token latency (mock only)

    # ---------------- Security & traffic control ----------------
    api_keys: Annotated[List[str], NoDecode] = Field(default_factory=list)  # empty = auth off
    rate_limit_per_minute: int = Field(60, ge=0)  # per API key, 0 = disabled
    max_concurrent_requests: int = Field(64, ge=1)  # load shedding beyond this
    request_timeout_seconds: float = Field(120.0, gt=0)

    # ---------------- Generation limits ----------------
    default_max_tokens: int = Field(256, ge=1)
    max_tokens_limit: int = Field(2048, ge=1)

    @field_validator("api_keys", "cors_origins", mode="before")
    @classmethod
    def _split_comma_separated(cls, value):
        """Allow LLM_API_KEYS=key1,key2 instead of JSON lists."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def public_model_name(self) -> str:
        return self.served_model_name or self.model_id


@lru_cache
def get_settings() -> Settings:
    return Settings()
