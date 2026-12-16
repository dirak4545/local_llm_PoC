"""앱 설정. .env 파일이나 환경 변수에서 값을 읽어 온다.

사용 예:
    from app.core.config import settings
    print(settings.database_url)
"""
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "KOLAS RAG"
    env: Literal["dev", "prod"] = "dev"
    database_url: str = "postgresql+psycopg://kolas:kolas@localhost:5432/kolas"
    qdrant_url: str = "http://localhost:6333"
    embedding_device: str = "cpu"

    llm_provider: Literal["local", "openai"] = "local"
    llm_local_base_url: str = "http://127.0.0.1:11434/v1"
    llm_local_model: str = "qwen2.5:7b"
    ollama_context_length: int = Field(default=8192, ge=1024)
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-6-luna"
    openai_upper_model: str = "gpt-6.2-sol"
    openai_reasoning_effort: str = "none"
    openai_judge_model: str = ""
    openai_judge_reasoning_effort: str = "medium"
    # 운영은 반드시 false. 가상 문서 벤치마크를 실행할 때만 true.
    benchmark_allow_cloud: bool = False
    rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_concurrent_llm: int = Field(default=2, ge=1)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_queue_timeout_seconds: float = Field(default=30, gt=0)
    llm_max_output_tokens: int = Field(default=1024, ge=1)
    rate_limit_per_minute: int = Field(default=10, ge=1)


settings = Settings()
