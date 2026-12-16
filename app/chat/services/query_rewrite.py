"""질문 재작성(`none` / `rewrite` / `multi`) 서비스 (docs/ai_agent_구현_참고.md).

- 기준선(`none`)은 원 질문만 사용한다.
- `rewrite`(최대 1개 추가)와 `multi`(기본 최대 3개 추가)에서도 원 질문을 항상 첫 번째 검색 문장으로 포함한다.
- 모델 호출과 클라우드 전송 정책 검증은 `app/core/llm.py`의 `LLMGateway.rewrite_queries()`를 경유한다.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol

from app.chat.schemas.chat import RoutedQuery
from app.core.llm import ModelTarget, get_llm_gateway

logger = logging.getLogger(__name__)

RewriteMode = Literal["none", "rewrite", "multi"]
DEFAULT_MULTI_MAX_QUERIES = 3


class QueryRewriter(Protocol):
    async def rewrite_queries(
        self,
        routed: RoutedQuery,
        *,
        mode: Literal["rewrite", "multi"],
        max_queries: int = DEFAULT_MULTI_MAX_QUERIES,
        target: ModelTarget | None = None,
    ) -> tuple[list[str], int]: ...


@dataclass(frozen=True)
class RewriteResult:
    """질문 재작성 결과 (원 질문 보존 및 소요 시간 포함)."""

    routed: RoutedQuery
    mode: RewriteMode
    latency_ms: int


async def expand_search_queries(
    routed: RoutedQuery,
    *,
    mode: RewriteMode = "none",
    rewriter: QueryRewriter | None = None,
    max_queries: int = DEFAULT_MULTI_MAX_QUERIES,
    target: ModelTarget | None = None,
) -> RewriteResult:
    """선택한 재작성 모드에 따라 `routed.search_queries`를 확장해 새 `RoutedQuery`를 반환한다."""
    original = routed.original_question.strip()
    if mode == "none":
        updated = routed.model_copy(update={"search_queries": [original]})
        return RewriteResult(routed=updated, mode="none", latency_ms=0)

    if mode not in ("rewrite", "multi"):
        raise ValueError(f"알 수 없는 질문 재작성 모드입니다: {mode!r}")

    gateway = rewriter or get_llm_gateway()
    limit = 1 if mode == "rewrite" else max(1, max_queries)
    generated, latency_ms = await gateway.rewrite_queries(
        routed,
        mode=mode,
        max_queries=limit,
        target=target,
    )

    merged: list[str] = [original]
    added = 0
    for candidate in generated:
        cleaned = candidate.strip()
        if not cleaned or cleaned in merged:
            continue
        merged.append(cleaned)
        added += 1
        if added >= limit:
            break

    # 질문 전문 대신 모드·후보 수·소요 시간만 로그로 남긴다.
    logger.info(
        "expand_search_queries mode=%s total_queries=%d latency_ms=%d",
        mode,
        len(merged),
        latency_ms,
    )
    updated = routed.model_copy(update={"search_queries": merged})
    return RewriteResult(routed=updated, mode=mode, latency_ms=latency_ms)
