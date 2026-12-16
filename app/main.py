"""앱의 시작점. uvicorn이 이 파일의 app 객체를 실행한다.

각 기능의 router를 여기서 한 번씩 등록(include_router)한다.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from app.auth.routers import router as auth_router
from app.chat.routers import router as chat_router
from app.core.config import Settings, settings
from app.ingestion.routers import router as ingestion_router

_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_PROXY_FORWARD_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "forwarded")


def _is_direct_local_metrics_request(request: Request) -> bool:
    """운영 환경에서 `/metrics`는 로컬 Prometheus의 직접 스크랩만 허용한다."""
    if any(request.headers.get(header) for header in _PROXY_FORWARD_HEADERS):
        return False
    host = request.client.host if request.client else ""
    return host in _LOCAL_HOSTS


def create_app(config: Settings = settings) -> FastAPI:
    """환경(`ENV=dev|prod`)에 맞춰 FastAPI 앱을 생성한다 (설계 2.1절)."""
    is_prod = config.env == "prod"
    application = FastAPI(
        title=config.app_name,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    if is_prod:
        @application.middleware("http")
        async def block_external_metrics(request: Request, call_next):
            path = request.url.path.rstrip("/") or "/"
            if (path == "/metrics" or path.startswith("/metrics/")) and not _is_direct_local_metrics_request(request):
                return JSONResponse({"detail": "Forbidden"}, status_code=403)
            return await call_next(request)

    application.include_router(auth_router)
    application.include_router(ingestion_router)
    application.include_router(chat_router)

    # Prometheus가 가져갈 지표를 /metrics 주소로 연다.
    Instrumentator().instrument(application).expose(application)

    # 개발용 비교 화면(/ui/). 배포(ENV=prod)에서는 Caddy가 frontend/를 직접 서빙한다.
    if not is_prod:
        application.mount(
            "/ui",
            StaticFiles(
                directory=Path(__file__).resolve().parents[1] / "frontend",
                html=True,
                check_dir=False,
            ),
            name="ui",
        )

    @application.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """서버가 살아 있는지 확인하는 주소."""
        return {"status": "ok"}

    return application


app = create_app()
