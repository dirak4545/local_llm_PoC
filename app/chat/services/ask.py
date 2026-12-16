"""[서비스] `POST /chat/ask`의 LangChain 체인 (docs/시스템_설계.md 7절·8절).

route_question
 ├─ direct_lookup: PostgreSQL 원문 (모델 호출 없음)
 └─ reg_qa / threshold_compare: 검색·리랭크 → 임계값 → 모델 → 근거 게이트

모델 호출에 실패하면 다른 공급자로 우회하지 않고 검색한 원문 발췌를 돌려준다.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda
from langsmith.run_helpers import tracing_context
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.chat.evidence_check import (
    EvidenceGateResult,
    build_extractive_fallback,
    build_no_evidence_result,
    filter_candidates_by_threshold,
    verify_answer_evidence,
)
from app.chat.schemas.chat import ChatAskResponse, Citation, RoutedQuery
from app.chat.services.compare import SearchModels
from app.chat.services.query_router import execute_direct_lookup
from app.chat.services.retriever import RetrievedSection, retrieve
from app.core.llm import LLMError, LLMGateway


@dataclass(frozen=True)
class AskContext:
    """요청 하나가 체인 전체에서 쓰는 자원."""

    session: Session
    client: QdrantClient
    search_models: SearchModels
    gateway: LLMGateway
    role: str


@dataclass(frozen=True)
class _State:
    routed: RoutedQuery
    sections: list[RetrievedSection]


def build_ask_chain(context: AskContext) -> Runnable[RoutedQuery, ChatAskResponse]:
    async def direct_lookup(routed: RoutedQuery) -> ChatAskResponse:
        found = await run_in_threadpool(
            execute_direct_lookup, context.session, routed, context.role
        )
        answered = found.outcome == "answered"
        return ChatAskResponse(
            route=routed.route,
            outcome=found.outcome,
            answer="\n\n".join(s.content for s in found.sections) if answered else None,
            citations=[
                Citation(
                    section_id=s.section_id,
                    doc_id=s.doc_id,
                    section_code=s.section_code,
                    quote=s.content,
                )
                for s in found.sections
            ],
            message=found.message,
        )

    async def search(routed: RoutedQuery) -> _State:
        def run() -> list[RetrievedSection]:
            embedder, reranker = context.search_models()
            return retrieve(
                context.session, context.client, embedder, reranker, routed, context.role
            )

        retrieved = await run_in_threadpool(run)
        return _State(routed, filter_candidates_by_threshold(retrieved))

    def no_evidence(state: _State) -> ChatAskResponse:
        return _respond(state.routed, build_no_evidence_result())

    async def answer(state: _State) -> ChatAskResponse:
        try:
            result = await context.gateway.generate_answer(state.routed, state.sections)
        except LLMError as error:
            fallback = build_extractive_fallback(state.sections)
            fallback.message = f"모델 답변을 만들지 못해 원문 발췌를 표시합니다. ({error})"
            return _respond(state.routed, fallback)
        return _respond(state.routed, verify_answer_evidence(state.sections, result))

    searched = RunnableLambda(search) | RunnableBranch(
        (lambda state: not state.sections, RunnableLambda(no_evidence)),
        RunnableLambda(answer),
    )
    return RunnableBranch(
        (lambda routed: routed.route == "direct_lookup", RunnableLambda(direct_lookup)),
        searched,
    )


def _respond(routed: RoutedQuery, gate: EvidenceGateResult) -> ChatAskResponse:
    return ChatAskResponse(
        route=routed.route,
        outcome=gate.outcome,
        answer=gate.answer,
        comparison=gate.comparison,
        citations=gate.citations,
        message=gate.message,
    )


async def ask(context: AskContext, routed: RoutedQuery) -> ChatAskResponse:
    # LANGSMITH_TRACING이 켜진 환경에서도 질문과 규정 원문을 외부 추적 서버로 보내지 않는다.
    with tracing_context(enabled=False):
        return await build_ask_chain(context).ainvoke(routed)
