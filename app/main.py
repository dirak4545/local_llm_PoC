"""앱의 시작점. uvicorn이 이 파일의 app 객체를 실행한다.

각 기능의 router를 여기서 한 번씩 등록(include_router)한다.
"""
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from app.auth.routers import router as auth_router
from app.chat.routers import router as chat_router
from app.core.config import settings
from app.ingestion.routers import router as ingestion_router

app = FastAPI(title=settings.app_name)

app.include_router(auth_router)
app.include_router(ingestion_router)
app.include_router(chat_router)

# Prometheus가 가져갈 지표를 /metrics 주소로 연다.
Instrumentator().instrument(app).expose(app)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    """서버가 살아 있는지 확인하는 주소."""
    return {"status": "ok"}
