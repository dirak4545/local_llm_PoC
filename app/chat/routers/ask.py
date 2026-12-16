"""POST /chat/ask: 근거 기반 질의. 직위는 X-User-Role 헤더로 받는다(PoC)."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.chat.permission_filter import InvalidRoleError, resolve_role
from app.chat.routers.compare import get_qdrant_client, get_search_models
from app.chat.routers.rate_limit import RateLimiter, client_key, get_rate_limiter
from app.chat.schemas.chat import ChatAskRequest, ChatAskResponse
from app.chat.services.ask import AskContext, ask
from app.chat.services.compare import SearchModels
from app.chat.services.query_router import route_question
from app.core.database import get_db
from app.core.llm import LLMGateway, get_llm_gateway

router = APIRouter()


@router.post("/ask", response_model=ChatAskResponse)
async def ask_question(
    request: ChatAskRequest,
    http_request: Request,
    x_user_role: str = Header(default="guest"),
    session: Session = Depends(get_db),
    client: QdrantClient = Depends(get_qdrant_client),
    search_models: SearchModels = Depends(get_search_models),
    gateway: LLMGateway = Depends(get_llm_gateway),
    limiter: RateLimiter = Depends(get_rate_limiter),
):
    started = time.perf_counter()
    try:
        role = resolve_role(x_user_role)
    except InvalidRoleError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    routed = route_question(request)
    if retry_after := limiter.retry_after(client_key(http_request)):
        limited = ChatAskResponse(
            route=routed.route,
            outcome="rate_limited",
            message=f"요청이 너무 많습니다. {retry_after}초 뒤에 다시 시도해 주세요.",
        )
        return JSONResponse(
            limited.model_dump(mode="json"),
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )

    context = AskContext(session, client, search_models, gateway, role)
    try:
        response = await ask(context, routed)
    except (SQLAlchemyError, ResponseHandlingException, UnexpectedResponse) as error:
        raise HTTPException(
            status_code=503,
            detail="저장소(PostgreSQL·Qdrant) 연결이나 적재 상태를 확인해 주세요.",
        ) from error
    response.latency_ms = round((time.perf_counter() - started) * 1000)
    return response
