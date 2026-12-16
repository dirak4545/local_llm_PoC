"""POST /chat/compare: 비교 화면이 부르는 주소. 직위는 X-User-Role 헤더로 받는다(PoC)."""
from __future__ import annotations

from collections.abc import Iterator

from fastapi import APIRouter, Depends, Header, HTTPException
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.chat.permission_filter import InvalidRoleError
from app.chat.schemas.chat import ChatAskRequest
from app.chat.schemas.compare import CompareResponse
from app.chat.services.compare import SearchModels, compare_models
from app.core.config import settings
from app.core.database import get_db
from app.core.embeddings import get_embedder, get_reranker
from app.core.llm import LLMGateway, get_llm_gateway
from app.core.vector_store import get_qdrant

router = APIRouter()


def get_qdrant_client() -> Iterator[QdrantClient]:
    client = get_qdrant()
    try:
        yield client
    finally:
        client.close()


def get_search_models() -> SearchModels:
    # 직접 조회나 잘못된 요청에서는 무거운 모델을 읽지 않는다.
    return lambda: (get_embedder(), get_reranker())


@router.post("/compare", response_model=CompareResponse)
async def compare(
    request: ChatAskRequest,
    x_user_role: str = Header(default="guest"),
    session: Session = Depends(get_db),
    client: QdrantClient = Depends(get_qdrant_client),
    search_models: SearchModels = Depends(get_search_models),
    gateway: LLMGateway = Depends(get_llm_gateway),
) -> CompareResponse:
    try:
        return await compare_models(
            request,
            x_user_role,
            session=session,
            client=client,
            search_models=search_models,
            gateway=gateway,
            model_names={
                "local": settings.llm_local_model,
                "openai": settings.openai_model,
                "openai_upper": settings.openai_upper_model,
            },
        )
    except InvalidRoleError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (SQLAlchemyError, ResponseHandlingException, UnexpectedResponse) as error:
        raise HTTPException(
            status_code=503,
            detail="저장소(PostgreSQL·Qdrant) 연결이나 적재 상태를 확인해 주세요.",
        ) from error
