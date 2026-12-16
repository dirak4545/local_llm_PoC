"""앱 설정. .env 파일이나 환경 변수에서 값을 읽어 온다.

사용 예:
    from app.core.config import settings
    print(settings.database_url)
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "KOLAS RAG"
    database_url: str = "postgresql+psycopg://kolas:kolas@localhost:5432/kolas"
    qdrant_url: str = "http://localhost:6333"


settings = Settings()
