"""검색 실험 및 평가 지표(`Hit@k`, `MRR`, `Recall@k`, 소요 시간, 임계값 분리도) 모듈.

`dirak4545/ai_agent`의 `evals/retrieval.py`·`step04/compare_search.py` 패턴을 KOLAS에 맞춰
구현한다.
- 동일 질문·정답 절(`gold_section_ids`)로 `dense`, `hybrid`, `hybrid+rerank`와
  질문 재작성(`none`, `rewrite`, `multi`)을 공정 비교한다.
- 검색 이력 CSV, 문항별 승패 비교 CSV, 모델 비교(`KOLAS-013`)용 고정 검색 설정 JSON을 생성한다.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.chat.evidence_check import DEFAULT_RERANK_THRESHOLD
from app.chat.permission_filter import get_read_permissions
from app.chat.services.query_rewrite import (
    DEFAULT_MULTI_MAX_QUERIES,
    QueryRewriter,
    RewriteMode,
    expand_search_queries,
)
from app.chat.services.query_router import route_question
from app.chat.services.retriever import (
    TOP_K,
    Reranker,
    SearchMode,
    retrieve,
)
from app.core.llm import ModelTarget
from app.core.vector_store import Embedder


class RetrievalEvalCase(BaseModel):
    """검색 평가 문항 1건 (`tests/fixtures/kolas/questions.json` 호환)."""

    case_id: str
    category: str
    question: str
    role: str
    route: str
    expected_outcome: str
    gold_section_ids: list[str] = Field(default_factory=list)


class RetrievalExperimentConfig(BaseModel):
    """단일 검색 실험 설정."""

    label: str
    search_mode: SearchMode = "hybrid"
    use_rerank: bool = True
    rewrite_mode: RewriteMode = "none"
    top_k: int = Field(default=TOP_K, ge=1, le=20)
    include_direct_lookup: bool = False
    multi_max_queries: int = Field(default=DEFAULT_MULTI_MAX_QUERIES, ge=1, le=5)


class RetrievalCaseResult(BaseModel):
    """문항 1건의 검색 실험 결과."""

    case_id: str
    category: str
    role: str
    route: str
    expected_outcome: str
    gold_section_ids: list[str]
    retrieved_section_ids: list[str]
    scores: list[float]
    hit: bool | None = None
    rank: int | None = None
    rr: float | None = None
    recall: float | None = None
    top_score: float | None = None
    rewrite_seconds: float = 0.0
    retrieve_seconds: float = 0.0
    total_seconds: float = 0.0
    query_count: int = 1
    forbidden_leaked: bool = False


class RetrievalSummary(BaseModel):
    """단일 검색 실험 설정의 집계 결과."""

    label: str
    search_mode: SearchMode
    use_rerank: bool
    rewrite_mode: RewriteMode
    top_k: int
    evaluated_count: int
    no_evidence_count: int
    hit_at_k: float
    mrr: float
    recall_at_k: float
    by_category_hit: dict[str, float] = Field(default_factory=dict)
    avg_seconds: float
    p50_seconds: float
    p95_seconds: float
    avg_rewrite_seconds: float
    avg_retrieve_seconds: float
    min_answerable_top_score: float | None = None
    max_no_evidence_top_score: float | None = None
    leak_count: int = 0


class FixedRetrievalConfig(BaseModel):
    """KOLAS-013 모델 비교에 고정해 사용할 검색 설정."""

    selected_label: str
    search_mode: SearchMode
    use_rerank: bool
    rewrite_mode: RewriteMode
    top_k: int
    recommended_rerank_threshold: float
    hit_at_k: float
    mrr: float
    recall_at_k: float
    avg_seconds: float
    decided_at: str
    notes: str


def load_eval_cases(path: Path | str) -> list[RetrievalEvalCase]:
    """JSON 평가 질문 파일을 로드한다."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RetrievalEvalCase.model_validate(item) for item in raw]


def score_ranking(
    retrieved_section_ids: Sequence[str],
    gold_section_ids: Sequence[str],
) -> tuple[bool, int | None, float, float]:
    """문항 1건의 `(hit, rank, rr, recall)`을 계산한다."""
    gold = list(gold_section_ids)
    if not gold:
        raise ValueError("gold_section_ids가 비어 있으면 검색 점수를 계산할 수 없습니다.")
    gold_set = set(gold)
    rank = next(
        (idx for idx, sid in enumerate(retrieved_section_ids, start=1) if sid in gold_set),
        None,
    )
    hit = rank is not None
    rr = 1.0 / rank if rank is not None else 0.0
    retrieved_set = set(retrieved_section_ids)
    recall = sum(1 for g in gold if g in retrieved_set) / len(gold)
    return hit, rank, rr, recall


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))
    return ordered[idx]


def default_experiment_matrix(
    *,
    top_k: int = TOP_K,
    include_rewrite: bool = False,
    include_direct_lookup: bool = False,
) -> list[RetrievalExperimentConfig]:
    """표준 검색 비교 설정(dense / hybrid / hybrid+rerank [+ rewrite / multi])을 만든다."""
    configs = [
        RetrievalExperimentConfig(
            label="dense",
            search_mode="dense",
            use_rerank=False,
            rewrite_mode="none",
            top_k=top_k,
            include_direct_lookup=include_direct_lookup,
        ),
        RetrievalExperimentConfig(
            label="hybrid",
            search_mode="hybrid",
            use_rerank=False,
            rewrite_mode="none",
            top_k=top_k,
            include_direct_lookup=include_direct_lookup,
        ),
        RetrievalExperimentConfig(
            label="hybrid+rerank",
            search_mode="hybrid",
            use_rerank=True,
            rewrite_mode="none",
            top_k=top_k,
            include_direct_lookup=include_direct_lookup,
        ),
    ]
    if include_rewrite:
        configs.extend(
            [
                RetrievalExperimentConfig(
                    label="hybrid+rerank+rewrite",
                    search_mode="hybrid",
                    use_rerank=True,
                    rewrite_mode="rewrite",
                    top_k=top_k,
                    include_direct_lookup=include_direct_lookup,
                ),
                RetrievalExperimentConfig(
                    label="hybrid+rerank+multi",
                    search_mode="hybrid",
                    use_rerank=True,
                    rewrite_mode="multi",
                    top_k=top_k,
                    include_direct_lookup=include_direct_lookup,
                ),
            ]
        )
    return configs


async def run_retrieval_experiment(
    cases: Sequence[RetrievalEvalCase],
    *,
    session: Session,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker | None,
    config: RetrievalExperimentConfig,
    rewriter: QueryRewriter | None = None,
    rewrite_target: ModelTarget | None = None,
) -> list[RetrievalCaseResult]:
    """단일 검색 설정으로 평가 문항을 실행하고 문항별 결과를 반환한다."""
    results: list[RetrievalCaseResult] = []
    for case in cases:
        if case.route == "direct_lookup" and not config.include_direct_lookup:
            continue

        routed = route_question(case.question)

        t_rewrite = time.perf_counter()
        expanded = await expand_search_queries(
            routed,
            mode=config.rewrite_mode,
            rewriter=rewriter,
            max_queries=config.multi_max_queries,
            target=rewrite_target,
        )
        rewrite_seconds = time.perf_counter() - t_rewrite

        t_retrieve = time.perf_counter()
        sections = retrieve(
            session,
            client,
            embedder,
            reranker if config.use_rerank else None,
            expanded.routed,
            case.role,
            top_k=config.top_k,
            search_mode=config.search_mode,
            use_rerank=config.use_rerank,
        )
        retrieve_seconds = time.perf_counter() - t_retrieve

        retrieved_ids = [s.section_id for s in sections]
        scores = [s.score for s in sections]
        allowed = set(get_read_permissions(case.role))
        forbidden_leaked = any(s.required_permission not in allowed for s in sections)

        hit: bool | None = None
        rank: int | None = None
        rr: float | None = None
        recall: float | None = None
        if case.gold_section_ids:
            hit, rank, rr, recall = score_ranking(retrieved_ids, case.gold_section_ids)

        results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                category=case.category,
                role=case.role,
                route=case.route,
                expected_outcome=case.expected_outcome,
                gold_section_ids=list(case.gold_section_ids),
                retrieved_section_ids=retrieved_ids,
                scores=scores,
                hit=hit,
                rank=rank,
                rr=rr,
                recall=recall,
                top_score=max(scores) if scores else None,
                rewrite_seconds=rewrite_seconds,
                retrieve_seconds=retrieve_seconds,
                total_seconds=rewrite_seconds + retrieve_seconds,
                query_count=len(expanded.routed.search_queries),
                forbidden_leaked=forbidden_leaked,
            )
        )
    return results


def summarize_retrieval_results(
    config: RetrievalExperimentConfig,
    results: Sequence[RetrievalCaseResult],
) -> RetrievalSummary:
    """문항별 검색 결과를 `Hit@k`, `MRR`, `Recall@k`, 시간, 점수 분리도로 집계한다."""
    scored = [r for r in results if r.hit is not None]
    no_ev = [r for r in results if r.expected_outcome == "no_evidence"]

    n = len(scored)
    hit_at_k = sum(1 for r in scored if r.hit) / n if n else 0.0
    mrr = sum(r.rr or 0.0 for r in scored) / n if n else 0.0
    recall_at_k = sum(r.recall or 0.0 for r in scored) / n if n else 0.0

    by_category_hit: dict[str, float] = {}
    for cat in dict.fromkeys(r.category for r in scored):
        group = [r for r in scored if r.category == cat]
        by_category_hit[cat] = sum(1 for r in group if r.hit) / len(group)

    all_times = [r.total_seconds for r in results]
    rewrite_times = [r.rewrite_seconds for r in results]
    retrieve_times = [r.retrieve_seconds for r in results]
    total_n = len(results)

    answerable_scores = [
        r.top_score for r in scored if r.hit and r.top_score is not None
    ]
    no_ev_scores = [r.top_score for r in no_ev if r.top_score is not None]

    return RetrievalSummary(
        label=config.label,
        search_mode=config.search_mode,
        use_rerank=config.use_rerank,
        rewrite_mode=config.rewrite_mode,
        top_k=config.top_k,
        evaluated_count=n,
        no_evidence_count=len(no_ev),
        hit_at_k=hit_at_k,
        mrr=mrr,
        recall_at_k=recall_at_k,
        by_category_hit=by_category_hit,
        avg_seconds=sum(all_times) / total_n if total_n else 0.0,
        p50_seconds=_percentile(all_times, 0.50),
        p95_seconds=_percentile(all_times, 0.95),
        avg_rewrite_seconds=sum(rewrite_times) / total_n if total_n else 0.0,
        avg_retrieve_seconds=sum(retrieve_times) / total_n if total_n else 0.0,
        min_answerable_top_score=min(answerable_scores) if answerable_scores else None,
        max_no_evidence_top_score=max(no_ev_scores) if no_ev_scores else None,
        leak_count=sum(1 for r in results if r.forbidden_leaked),
    )


def select_recommended_config(
    summaries: Sequence[RetrievalSummary],
) -> FixedRetrievalConfig:
    """실험 요약 중 모델 비교(`KOLAS-013`)에 고정할 최적 검색 설정을 선정한다.

    우선순위: 권한 유출 0건 → 높은 (Hit@k, MRR, Recall@k) → 리랭크 사용(점수 정규화) → 빠른 평균 시간.
    """
    if not summaries:
        raise ValueError("비교할 검색 요약 결과가 비어 있습니다.")

    safe = [s for s in summaries if s.leak_count == 0]
    pool = safe or list(summaries)

    # 동점일 때 리랭크가 켜져 있고(근거 게이트 1단계에 필요) 더 빠른 설정을 우선한다.
    best = max(
        pool,
        key=lambda s: (
            round(s.hit_at_k, 6),
            round(s.mrr, 6),
            round(s.recall_at_k, 6),
            1 if s.use_rerank else 0,
            -s.avg_seconds,
        ),
    )

    threshold = DEFAULT_RERANK_THRESHOLD
    notes = "기본 RERANK_THRESHOLD(0.35) 유지"
    if (
        best.use_rerank
        and best.min_answerable_top_score is not None
        and best.max_no_evidence_top_score is not None
        and best.min_answerable_top_score > best.max_no_evidence_top_score
    ):
        midpoint = (best.min_answerable_top_score + best.max_no_evidence_top_score) / 2.0
        # 0.15~0.50 사이의 보수적 구간으로 클램프해 과적합을 방지한다.
        threshold = round(max(0.15, min(0.50, midpoint)), 2)
        notes = (
            f"답변 가능 최저 점수({best.min_answerable_top_score:.3f})와 "
            f"무근거 최고 점수({best.max_no_evidence_top_score:.3f}) 분리 확인"
        )

    return FixedRetrievalConfig(
        selected_label=best.label,
        search_mode=best.search_mode,
        use_rerank=best.use_rerank,
        rewrite_mode=best.rewrite_mode,
        top_k=best.top_k,
        recommended_rerank_threshold=threshold,
        hit_at_k=best.hit_at_k,
        mrr=best.mrr,
        recall_at_k=best.recall_at_k,
        avg_seconds=best.avg_seconds,
        decided_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        notes=notes,
    )


def append_history_csv(
    path: Path | str,
    summaries: Sequence[RetrievalSummary],
) -> Path:
    """검색 평가 요약 이력을 CSV(UTF-8 BOM)에 누적 기록한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    with out.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(
                [
                    "시각",
                    "label",
                    "문항수",
                    "설정",
                    "hit",
                    "mrr",
                    "recall",
                    "평균초",
                    "p95초",
                    "답변최저점수",
                    "무근거최고점수",
                    "권한유출",
                ]
            )
        for s in summaries:
            setting = (
                f"k={s.top_k} search={s.search_mode} "
                f"rerank={str(s.use_rerank).lower()} rewrite={s.rewrite_mode}"
            )
            writer.writerow(
                [
                    timestamp,
                    s.label,
                    s.evaluated_count,
                    setting,
                    f"{s.hit_at_k:.3f}",
                    f"{s.mrr:.3f}",
                    f"{s.recall_at_k:.3f}",
                    f"{s.avg_seconds:.3f}",
                    f"{s.p95_seconds:.3f}",
                    "" if s.min_answerable_top_score is None else f"{s.min_answerable_top_score:.3f}",
                    "" if s.max_no_evidence_top_score is None else f"{s.max_no_evidence_top_score:.3f}",
                    s.leak_count,
                ]
            )
    return out


def _compare_verdict(
    baseline: RetrievalCaseResult,
    candidate: RetrievalCaseResult,
) -> Literal["좋아짐", "나빠짐", "같음", "-"]:
    if baseline.rr is None or candidate.rr is None:
        return "-"
    a = (candidate.rr, candidate.recall or 0.0)
    b = (baseline.rr, baseline.recall or 0.0)
    if a > b:
        return "좋아짐"
    if a < b:
        return "나빠짐"
    return "같음"


def write_compare_csv(
    path: Path | str,
    runs_by_label: Mapping[str, Sequence[RetrievalCaseResult]],
    *,
    baseline_label: str | None = None,
    target_label: str | None = None,
) -> Path:
    """방식별 문항 단위 정답 순위·재현율·점수 승패표를 CSV로 저장한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = list(runs_by_label.keys())
    if not labels:
        raise ValueError("비교할 실행 결과가 없습니다.")

    base = baseline_label or labels[0]
    target = target_label or labels[-1]
    by_label_and_id = {
        label: {row.case_id: row for row in rows}
        for label, rows in runs_by_label.items()
    }
    case_order = [row.case_id for row in runs_by_label[base]]

    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case_id",
                "category",
                "role",
                "expected_outcome",
                "gold_section_ids",
                *[f"{label}_rank" for label in labels],
                *[f"{label}_recall" for label in labels],
                *[f"{label}_top_score" for label in labels],
                f"{target}_vs_{base}",
            ]
        )
        for case_id in case_order:
            base_row = by_label_and_id[base][case_id]
            target_row = by_label_and_id[target][case_id]
            writer.writerow(
                [
                    base_row.case_id,
                    base_row.category,
                    base_row.role,
                    base_row.expected_outcome,
                    " ".join(base_row.gold_section_ids),
                    *[
                        by_label_and_id[lbl][case_id].rank or ("-" if not base_row.gold_section_ids else "없음")
                        for lbl in labels
                    ],
                    *[
                        "-"
                        if by_label_and_id[lbl][case_id].recall is None
                        else f"{by_label_and_id[lbl][case_id].recall:.2f}"
                        for lbl in labels
                    ],
                    *[
                        "-"
                        if by_label_and_id[lbl][case_id].top_score is None
                        else f"{by_label_and_id[lbl][case_id].top_score:.3f}"
                        for lbl in labels
                    ],
                    _compare_verdict(base_row, target_row),
                ]
            )
    return out


def write_recommended_config_json(
    path: Path | str,
    fixed: FixedRetrievalConfig,
) -> Path:
    """선정된 고정 검색 설정을 JSON 파일로 저장한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(fixed.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out
