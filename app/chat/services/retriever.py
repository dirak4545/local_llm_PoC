"""[서비스] 하이브리드 검색과 리랭크 (docs/시스템_설계.md 7.2절).

1. Qdrant 검색(`dense` / `sparse` / `hybrid` RRF)에 현행·열람 조건을 먼저 건다.
   다중 검색 문장(`routed.search_queries`)이 있으면 문장별 결과를 RRF로 합친다.
2. PostgreSQL에서 원문을 읽으면서 같은 조건을 다시 확인한다. 색인 반영이 중단돼
   Qdrant에 구판이나 이전 권한이 남아 있어도 후보에 들어가지 않는다.
3. `use_rerank=True`일 때 리랭커로 원 질문 대비 관련도를 재채점해 상위 절을 고른다.
   점수 임계값은 근거 게이트가 적용한다.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from qdrant_client import QdrantClient, models
from sqlalchemy.orm import Session

from app.chat.permission_filter import build_qdrant_permission_filter, get_read_permissions
from app.chat.schemas.chat import RoutedQuery
from app.core.vector_store import COLLECTION, Embedder
from app.ingestion.repositories.document_repository import DocumentRepository

SearchMode = Literal["dense", "sparse", "hybrid"]

CANDIDATE_LIMIT = 20
TOP_K = 5
# 질문에 문서번호가 있을 때 그 문서에 먼저 배정하는 후보 수. 나머지는 전체 검색에 남긴다.
NAMED_DOC_LIMIT = 10
RRF_K = 60


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class RetrievedSection:
    """검색·리랭크를 마친 후보. 모델 입력과 인용 검증에 필요한 값을 담는다."""

    section_id: str
    doc_id: str
    version: int
    section_code: str
    content: str
    contextualized_content: str
    security_level: str
    required_permission: str
    score: float  # 리랭크 점수(0~1) 또는 use_rerank=False일 때 1차 검색 점수


def _fuse_rrf(ranked_lists: Sequence[Sequence[str]], *, limit: int) -> list[tuple[str, float]]:
    """여러 검색 순위 목록을 Reciprocal Rank Fusion(`Σ 1 / (60 + rank)`)으로 합친다."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for ranked in ranked_lists:
        for rank, section_id in enumerate(ranked, start=1):
            scores[section_id] = scores.get(section_id, 0.0) + 1.0 / (RRF_K + rank)
            if section_id not in first_seen:
                first_seen[section_id] = order
                order += 1
    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]]),
    )
    return ordered[:limit]


def retrieve(
    session: Session,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker | None,
    routed: RoutedQuery,
    role: str,
    *,
    top_k: int = TOP_K,
    search_mode: SearchMode = "hybrid",
    use_rerank: bool = True,
) -> list[RetrievedSection]:
    """질문의 근거 후보를 최대 `top_k`개 반환한다.

    - `search_mode`: `"dense"` | `"sparse"` | `"hybrid"` (기본값 `"hybrid"`)
    - `use_rerank`: `True`이면 `reranker`로 원 질문 기준 재채점, `False`이면 1차 검색 순서 유지
    - 알 수 없는 직위는 검색 전에 `InvalidRoleError`로 거부한다.
    """
    if use_rerank and reranker is None:
        raise ValueError("use_rerank=True일 때는 reranker가 필요합니다.")

    permissions = get_read_permissions(role)
    question = routed.original_question
    queries = routed.search_queries or [question]
    ranked_candidates = search_section_ids_with_scores(
        client,
        embedder,
        queries,
        role,
        routed.doc_ids,
        search_mode=search_mode,
    )
    section_ids = [sid for sid, _ in ranked_candidates]
    score_by_id = dict(ranked_candidates)

    rows = DocumentRepository().get_searchable_sections(
        session, section_ids, allowed_permissions=permissions
    )
    if not rows:
        return []

    if use_rerank:
        assert reranker is not None
        scores = reranker.score(
            question,
            [section.contextualized_content for section, _ in rows],
        )
        ranked = sorted(
            zip(rows, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    else:
        ranked = [
            ((section, document), score_by_id.get(section.section_id, 0.0))
            for section, document in rows
        ]

    return [
        RetrievedSection(
            section_id=section.section_id,
            doc_id=section.doc_id,
            version=section.version,
            section_code=section.section_code,
            content=section.content,
            contextualized_content=section.contextualized_content,
            security_level=document.security_level,
            required_permission=document.required_read_permission,
            score=float(score),
        )
        for (section, document), score in ranked[:top_k]
    ]


def search_section_ids(
    client: QdrantClient,
    embedder: Embedder,
    question: str | Sequence[str],
    role: str,
    doc_ids: list[str],
    *,
    search_mode: SearchMode = "hybrid",
) -> list[str]:
    """선택한 검색 모드로 후보 `section_id`를 최대 `CANDIDATE_LIMIT`(20)개 가져온다."""
    queries = [question] if isinstance(question, str) else list(question)
    return [
        sid
        for sid, _ in search_section_ids_with_scores(
            client,
            embedder,
            queries,
            role,
            doc_ids,
            search_mode=search_mode,
        )
    ]


def search_section_ids_with_scores(
    client: QdrantClient,
    embedder: Embedder,
    queries: Sequence[str],
    role: str,
    doc_ids: list[str],
    *,
    search_mode: SearchMode = "hybrid",
) -> list[tuple[str, float]]:
    """1개 이상의 검색 문장으로 Qdrant 검색을 수행해 `(section_id, score)` 목록을 반환한다."""
    clean_queries = [q.strip() for q in queries if q.strip()]
    if not clean_queries:
        return []

    embeddings = embedder.encode(clean_queries)
    conditions = build_qdrant_permission_filter(role).must or []

    def query_single(
        embedding,
        extra: list[models.FieldCondition],
        limit: int,
    ) -> list[tuple[str, float]]:
        query_filter = models.Filter(must=[*conditions, *extra])
        sparse_vec = models.SparseVector(
            indices=embedding.sparse_indices,
            values=embedding.sparse_values,
        )
        if search_mode == "dense":
            response = client.query_points(
                COLLECTION,
                query=embedding.dense,
                using="dense",
                query_filter=query_filter,
                limit=limit,
                with_payload=["section_id"],
            )
        elif search_mode == "sparse":
            response = client.query_points(
                COLLECTION,
                query=sparse_vec,
                using="sparse",
                query_filter=query_filter,
                limit=limit,
                with_payload=["section_id"],
            )
        elif search_mode == "hybrid":
            vectors = {"dense": embedding.dense, "sparse": sparse_vec}
            response = client.query_points(
                COLLECTION,
                prefetch=[
                    models.Prefetch(
                        query=vector,
                        using=name,
                        filter=query_filter,
                        limit=CANDIDATE_LIMIT,
                    )
                    for name, vector in vectors.items()
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=["section_id"],
            )
        else:
            raise ValueError(f"알 수 없는 검색 모드입니다: {search_mode!r}")

        return [
            (point.payload["section_id"], float(point.score or 0.0))
            for point in response.points
            if point.payload and "section_id" in point.payload
        ]

    per_query_ranked: list[list[tuple[str, float]]] = []
    for embedding in embeddings:
        named: list[tuple[str, float]] = []
        if doc_ids:
            condition = models.FieldCondition(
                key="doc_id",
                match=models.MatchAny(any=doc_ids),
            )
            named = query_single(embedding, [condition], NAMED_DOC_LIMIT)
        broad = query_single(embedding, [], CANDIDATE_LIMIT)

        merged: list[tuple[str, float]] = []
        seen: set[str] = set()
        for sid, score in [*named, *broad]:
            if sid not in seen:
                seen.add(sid)
                merged.append((sid, score))
        per_query_ranked.append(merged[:CANDIDATE_LIMIT])

    if len(per_query_ranked) == 1:
        return per_query_ranked[0]

    return _fuse_rrf(
        [[sid for sid, _ in ranked] for ranked in per_query_ranked],
        limit=CANDIDATE_LIMIT,
    )
