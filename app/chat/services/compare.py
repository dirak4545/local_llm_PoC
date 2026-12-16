"""질문 하나를 한 번 검색한 뒤 같은 후보·순서로 세 모델에 묻고 근거 게이트를 적용한다."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from qdrant_client import QdrantClient
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.chat.evidence_check import (
    build_extractive_fallback,
    filter_candidates_by_threshold,
    verify_answer_evidence,
)
from app.chat.permission_filter import resolve_role
from app.chat.schemas.chat import ChatAskRequest, RoutedQuery
from app.chat.schemas.compare import CandidateView, CompareResponse, ModelResult
from app.chat.services.query_router import execute_direct_lookup, route_question
from app.chat.services.retriever import Reranker, RetrievedSection, retrieve
from app.core.llm import (
    CloudTransferBlockedError,
    LLMBusyError,
    LLMError,
    LLMGateway,
    LLMTimeoutError,
    LLMUnavailableError,
    ModelTarget,
)
from app.core.vector_store import Embedder

TARGETS: tuple[ModelTarget, ...] = ("local", "openai", "openai_upper")

SearchModels = Callable[[], tuple[Embedder, Reranker]]


async def compare_models(
    request: ChatAskRequest,
    role: str,
    *,
    session: Session,
    client: QdrantClient,
    search_models: SearchModels,
    gateway: LLMGateway,
    model_names: dict[ModelTarget, str],
) -> CompareResponse:
    """알 수 없는 직위는 `InvalidRoleError`로 거부한다."""
    started = time.perf_counter()
    role = resolve_role(role)
    routed = route_question(request)

    def elapsed() -> int:
        return round((time.perf_counter() - started) * 1000)

    # 번호로 특정한 원문은 모델을 거치지 않는다.
    if routed.route == "direct_lookup":
        found = await run_in_threadpool(execute_direct_lookup, session, routed, role)
        return CompareResponse(
            route=routed.route,
            role=role,
            outcome="direct_lookup" if found.outcome == "answered" else found.outcome,
            message=found.message,
            sections=found.sections,
            total_ms=elapsed(),
        )

    def search() -> list[RetrievedSection]:
        embedder, reranker = search_models()
        return retrieve(session, client, embedder, reranker, routed, role)

    retrieved = await run_in_threadpool(search)
    retrieval_ms = elapsed()
    delivered = filter_candidates_by_threshold(retrieved)
    delivered_ids = {section.section_id for section in delivered}
    candidates = [
        CandidateView(
            section_id=section.section_id,
            doc_id=section.doc_id,
            version=section.version,
            section_code=section.section_code,
            content=section.content,
            security_level=section.security_level,
            score=section.score,
            passed=section.section_id in delivered_ids,
        )
        for section in retrieved
    ]

    models: list[ModelResult] = []
    if delivered:
        models = await asyncio.gather(
            *(
                _ask(gateway, routed, delivered, target, model_names[target])
                for target in TARGETS
            )
        )
    return CompareResponse(
        route=routed.route,
        role=role,
        outcome="compared" if delivered else "no_evidence",
        message=(
            "같은 후보를 같은 순서로 세 모델에 전달했습니다."
            if delivered
            else "문서에서 근거를 찾을 수 없어 모델을 호출하지 않았습니다."
        ),
        retrieval_ms=retrieval_ms,
        total_ms=elapsed(),
        candidates=candidates,
        models=models,
    )


async def _ask(
    gateway: LLMGateway,
    routed: RoutedQuery,
    delivered: list[RetrievedSection],
    target: ModelTarget,
    model: str,
) -> ModelResult:
    """모델 하나의 실패가 다른 모델 결과를 막지 않게 오류를 결과로 바꾼다."""
    started = time.perf_counter()

    def failed(status: str, message: str) -> ModelResult:
        return ModelResult(
            target=target,
            model=model,
            status=status,
            message=message,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )

    try:
        result = await gateway.generate_answer(routed, delivered, target=target)
    except CloudTransferBlockedError as error:
        return failed("blocked", str(error))
    except (LLMTimeoutError, LLMBusyError, LLMUnavailableError) as error:
        if target != "local":
            return failed("error", str(error))
        # 로컬 장애 시에는 클라우드로 우회하지 않고 원문 발췌를 보여 준다 (설계 8.2절).
        fallback = build_extractive_fallback(delivered)
        excerpt = failed("extractive_fallback", f"{fallback.message} ({error})")
        excerpt.citations = fallback.citations
        return excerpt
    except LLMError as error:
        return failed("error", str(error))

    gate = verify_answer_evidence(delivered, result)
    return ModelResult(
        target=target,
        model=result.model,
        status=gate.outcome,
        message=gate.message,
        answer=gate.answer,
        comparison=gate.comparison,
        citations=gate.citations,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
