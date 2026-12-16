"""로컬 LLM(Ollama) vs OpenAI API 품질·정확도·지연시간·비용 평가 엔진 (`KOLAS-013`).

`docs/시스템_설계.md` 11.1~11.2절과 `docs/ai_agent_구현_참고.md`의 3단계 게이트 평가 패턴을 따른다.
- 질문별 검색 후보와 순서(`PreparedCase`)를 고정 검색 설정(`evals/retrieval_config.json`)으로
  1회만 확정해 모든 모델(`local`, `openai`, `openai_upper`)과 `--runs N` 반복에 동일하게 전달한다.
- 1단계(`schema`, `source_acc`) → 2단계(`quote_pass`, `rule`, `permission_pass`, 5개 유형별 `by_type`)
  → 3단계(고정 상위 모델 `LLM Judge`: `grounded`, `answers_question`) 순서로 채점한다.
- 문항별 모델 승패 비교 CSV, 실패 원인 상세 CSV, 누적 요약 이력 CSV, JSON 리포트를 생성한다.
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.chat.evidence_check import (
    DEFAULT_RERANK_THRESHOLD,
    filter_candidates_by_threshold,
    verify_answer_evidence,
)
from app.chat.permission_filter import get_read_permissions
from app.chat.schemas.chat import (
    Citation,
    ComparisonResult,
    DirectLookupResult,
    RoutedQuery,
)
from app.chat.services.query_rewrite import QueryRewriter, expand_search_queries
from app.chat.services.query_router import execute_direct_lookup, route_question
from app.chat.services.retrieval_eval import FixedRetrievalConfig
from app.chat.services.retriever import Reranker, RetrievedSection, retrieve
from app.core.llm import (
    CloudTransferBlockedError,
    JudgeResult,
    LLMError,
    LLMParseError,
    LLMResult,
    ModelTarget,
)
from app.core.vector_store import Embedder

CANONICAL_TYPES: tuple[str, ...] = (
    "general",
    "threshold",
    "table",
    "no_evidence",
    "permission",
)

FailureStage = Literal[
    "blocked",
    "error",
    "permission",
    "schema",
    "quote",
    "source",
    "rule",
    "judge",
]

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CODE_TOKEN_RE = re.compile(r"[A-Za-z]+-\d+(?:-[A-Za-z0-9]+)*")
_OUT_OF_RANGE_MARKERS = (
    "범위 밖",
    "범위밖",
    "초과",
    "미달",
    "불가",
    "부적합",
    "거절",
    "벗어",
    "해당하지 않",
    "적합하지 않",
    "포함되지 않",
    "들어가지 않",
    "안 됨",
    "안됨",
)
_IN_RANGE_MARKERS = (
    "범위 안",
    "범위안",
    "범위 내",
    "범위내",
    "적합",
    "가능",
    "충족",
    "이내",
    "포함",
    "들어감",
)


@dataclass(frozen=True)
class TokenPricing:
    """100만(1M) 토큰당 USD 단가 (docs/시스템_설계.md 11.1절)."""

    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


# 시스템 설계 11.1절 기준 OpenAI 단가(캐시 입력은 입력 단가의 10% 기준).
MODEL_PRICING_PER_1M: dict[str, TokenPricing] = {
    "gpt-6-luna": TokenPricing(input_per_1m=0.10, cached_input_per_1m=0.01, output_per_1m=0.50),
    "gpt-6.2-sol": TokenPricing(input_per_1m=2.00, cached_input_per_1m=0.20, output_per_1m=10.00),
    "gpt-6.3-astra": TokenPricing(input_per_1m=8.00, cached_input_per_1m=0.80, output_per_1m=40.00),
}


class QualityGateway(Protocol):
    """품질 평가에 필요한 LLM 게이트웨이 인터페이스 (`LLMGateway` 호환)."""

    async def generate_answer(
        self,
        routed: RoutedQuery,
        sections: Sequence[RetrievedSection],
        *,
        target: ModelTarget | None = None,
    ) -> LLMResult: ...

    async def judge_answer(
        self,
        question: str,
        candidate_answer: str,
        sections: Sequence[RetrievedSection],
        *,
        expected_answer: str | None = None,
        judge_model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> JudgeResult: ...


class ExpectedQuote(BaseModel):
    section_id: str
    quote: str


class QualityEvalCase(BaseModel):
    """품질 평가 문항 1건 (`tests/fixtures/kolas/questions.json` 호환)."""

    case_id: str
    category: str
    question: str
    role: str
    route: str
    expected_outcome: str
    gold_section_ids: list[str] = Field(default_factory=list)
    expected_quotes: list[ExpectedQuote] = Field(default_factory=list)
    expected_answer: str | None = None
    expected_comparison: ComparisonResult | None = None
    expected_keywords: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PreparedCase:
    """질문당 1회 확정해 모든 모델·반복 회차에 동일하게 전달하는 고정 입력."""

    case: QualityEvalCase
    routed: RoutedQuery
    direct_lookup: DirectLookupResult | None
    retrieved_sections: tuple[RetrievedSection, ...]
    delivered_sections: tuple[RetrievedSection, ...]
    retrieval_ms: int
    permission_leak: bool


class CaseRunOutcome(BaseModel):
    """단일 `(target, run_index, case_id)` 실행 및 3단계 채점 결과."""

    run_index: int
    target: ModelTarget
    model: str
    case_id: str
    canonical_type: str
    category: str
    role: str
    route: str
    expected_outcome: str
    actual_outcome: str
    llm_called: bool
    schema_pass: bool | None = None
    quote_pass: bool | None = None
    source_acc: bool | None = None
    permission_pass: bool
    rule_pass: bool
    judge_evaluated: bool = False
    judge_grounded: bool | None = None
    judge_answers_question: bool | None = None
    judge_pass: bool | None = None
    judge_model: str | None = None
    judge_reason: str | None = None
    overall_pass: bool
    failure_stage: FailureStage | None = None
    failure_reason: str = ""
    answer: str | None = None
    comparison: ComparisonResult | None = None
    cited_section_ids: list[str] = Field(default_factory=list)
    delivered_section_ids: list[str] = Field(default_factory=list)
    retrieval_ms: int = 0
    llm_latency_ms: int = 0
    total_latency_ms: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    judge_cost_usd: float = 0.0


class ModelQualitySummary(BaseModel):
    """단일 모델 대상의 전체 회차 집계 결과."""

    target: ModelTarget
    model: str
    runs: int
    case_count: int
    llm_case_count: int
    schema_pass_rate: float | None = None
    quote_pass_rate: float | None = None
    source_acc_rate: float | None = None
    permission_pass_rate: float
    rule_pass_rate: float
    judge_evaluated_count: int = 0
    judge_grounded_rate: float | None = None
    judge_answers_rate: float | None = None
    judge_pass_rate: float | None = None
    avg_pass_rate: float
    min_pass_rate: float
    max_pass_rate: float
    run_pass_rates: list[float] = Field(default_factory=list)
    by_type: dict[str, float] = Field(default_factory=dict)
    by_category: dict[str, float] = Field(default_factory=dict)
    avg_seconds: float
    p50_seconds: float
    p95_seconds: float
    llm_p50_seconds: float | None = None
    llm_p95_seconds: float | None = None
    total_input_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    avg_cost_usd: float = 0.0
    cost_per_1k_usd: float = 0.0
    judge_total_cost_usd: float = 0.0


class QualityBenchmarkReport(BaseModel):
    """`scripts/benchmark_quality.py` JSON 리포트 스키마."""

    created_at: str
    runs: int
    use_judge: bool
    judge_model: str | None = None
    retrieval_config: FixedRetrievalConfig
    summaries: list[ModelQualitySummary]
    results_by_target: dict[str, list[CaseRunOutcome]]


def canonical_type(category: str) -> str:
    """평가 문항 카테고리를 5개 표준 군(일반·수치비교·표·무근거·권한)으로 매핑한다."""
    if category == "direct_lookup":
        return "general"
    return category


def load_quality_cases(path: Path | str) -> list[QualityEvalCase]:
    """품질 평가 질문 JSON 파일을 로드한다."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [QualityEvalCase.model_validate(item) for item in raw]


def load_fixed_retrieval_config(path: Path | str | None) -> FixedRetrievalConfig:
    """`KOLAS-012`가 저장한 고정 검색 설정 JSON을 읽거나 기본 설정을 반환한다."""
    if path is not None and Path(path).exists():
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return FixedRetrievalConfig.model_validate(raw)
    return FixedRetrievalConfig(
        selected_label="hybrid+rerank",
        search_mode="hybrid",
        use_rerank=True,
        rewrite_mode="none",
        top_k=5,
        recommended_rerank_threshold=DEFAULT_RERANK_THRESHOLD,
        hit_at_k=0.0,
        mrr=0.0,
        recall_at_k=0.0,
        avg_seconds=0.0,
        decided_at="",
        notes="기본 검색 설정 사용",
    )


def resolve_model_pricing(
    target: ModelTarget,
    model: str,
    pricing_table: Mapping[str, TokenPricing] = MODEL_PRICING_PER_1M,
) -> TokenPricing | None:
    """모델 단가 조회. 로컬 모델은 항상 0원이다."""
    if target == "local":
        return TokenPricing(0.0, 0.0, 0.0)
    lowered = model.strip().lower()
    if lowered in pricing_table:
        return pricing_table[lowered]
    matches = [
        (name, price)
        for name, price in pricing_table.items()
        if lowered.startswith(name.lower())
    ]
    if not matches:
        return None
    matches.sort(key=lambda item: len(item[0]), reverse=True)
    return matches[0][1]


def estimate_cost_usd(
    target: ModelTarget,
    model: str,
    *,
    input_tokens: int,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    pricing_table: Mapping[str, TokenPricing] = MODEL_PRICING_PER_1M,
) -> float:
    """입력(비캐시·캐시)·출력 토큰 수로부터 예상 USD 비용을 계산한다.

    OpenAI Responses API에서 `input_tokens`는 `cached_tokens`를, `output_tokens`는
    `reasoning_tokens`를 포함하므로 비캐시 입력과 캐시 입력을 분리해 계산한다.
    """
    pricing = resolve_model_pricing(target, model, pricing_table=pricing_table)
    if pricing is None:
        return 0.0
    uncached_input = max(0, input_tokens - cached_input_tokens)
    cached_input = max(0, min(cached_input_tokens, input_tokens))
    output = max(0, output_tokens)
    return (
        uncached_input * pricing.input_per_1m
        + cached_input * pricing.cached_input_per_1m
        + output * pricing.output_per_1m
    ) / 1_000_000.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))
    return ordered[idx]


def _extract_numbers(text: str) -> list[float]:
    return [float(match) for match in _NUMBER_RE.findall(text)]


def _normalize_judgment(text: str) -> Literal["out", "in", "unknown"]:
    normalized = " ".join(text.split())
    if any(marker in normalized for marker in _OUT_OF_RANGE_MARKERS):
        return "out"
    if any(marker in normalized for marker in _IN_RANGE_MARKERS):
        return "in"
    return "unknown"


def _check_comparison_rule(
    expected: ComparisonResult,
    actual: ComparisonResult | None,
) -> tuple[bool, str]:
    if actual is None:
        return False, "threshold_compare 문항인데 comparison이 null입니다."

    expected_pol = _normalize_judgment(expected.judgment)
    actual_pol = _normalize_judgment(actual.judgment)
    if expected_pol != "unknown" and actual_pol != expected_pol:
        return (
            False,
            f"수치 판정 불일치(기대={expected.judgment!r}, 실제={actual.judgment!r})",
        )

    expected_target_nums = _extract_numbers(expected.target_value)
    actual_target_nums = _extract_numbers(actual.target_value)
    for num in expected_target_nums:
        if not any(math.isclose(num, cand, rel_tol=1e-6, abs_tol=1e-6) for cand in actual_target_nums):
            return (
                False,
                f"비교 대상 수치 누락(기대={expected.target_value!r}, 실제={actual.target_value!r})",
            )

    expected_range_nums = _extract_numbers(expected.standard_range)
    actual_range_nums = _extract_numbers(actual.standard_range)
    for num in expected_range_nums:
        if not any(math.isclose(num, cand, rel_tol=1e-6, abs_tol=1e-6) for cand in actual_range_nums):
            return (
                False,
                f"기준 범위 수치 누락(기대={expected.standard_range!r}, 실제={actual.standard_range!r})",
            )

    return True, ""


def _required_keywords(case: QualityEvalCase) -> list[str]:
    if case.expected_keywords:
        return list(case.expected_keywords)
    if case.category == "table" and case.expected_answer:
        return list(dict.fromkeys(_CODE_TOKEN_RE.findall(case.expected_answer)))
    return []


async def prepare_cases(
    cases: Sequence[QualityEvalCase],
    *,
    session: Session,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker | None,
    retrieval_config: FixedRetrievalConfig,
    rewriter: QueryRewriter | None = None,
    rewrite_target: ModelTarget | None = None,
    threshold_override: float | None = None,
) -> list[PreparedCase]:
    """모든 평가 문항의 검색 후보·순서·직접 조회 결과를 1회만 확정해 고정한다."""
    threshold = (
        threshold_override
        if threshold_override is not None
        else retrieval_config.recommended_rerank_threshold
    )
    prepared: list[PreparedCase] = []
    for case in cases:
        allowed_permissions = set(get_read_permissions(case.role))
        started = time.perf_counter()
        routed = route_question(case.question)

        if routed.route == "direct_lookup":
            direct = execute_direct_lookup(session, routed, case.role)
            retrieval_ms = round((time.perf_counter() - started) * 1000)
            leak = any(
                sec.required_read_permission not in allowed_permissions
                for sec in direct.sections
            )
            prepared.append(
                PreparedCase(
                    case=case,
                    routed=routed,
                    direct_lookup=direct,
                    retrieved_sections=(),
                    delivered_sections=(),
                    retrieval_ms=retrieval_ms,
                    permission_leak=leak,
                )
            )
            continue

        expanded = await expand_search_queries(
            routed,
            mode=retrieval_config.rewrite_mode,
            rewriter=rewriter,
            target=rewrite_target,
        )
        retrieved = retrieve(
            session,
            client,
            embedder,
            reranker if retrieval_config.use_rerank else None,
            expanded.routed,
            case.role,
            top_k=retrieval_config.top_k,
            search_mode=retrieval_config.search_mode,
            use_rerank=retrieval_config.use_rerank,
        )
        delivered = filter_candidates_by_threshold(retrieved, threshold=threshold)
        retrieval_ms = round((time.perf_counter() - started) * 1000)
        leak = any(sec.required_permission not in allowed_permissions for sec in retrieved)

        prepared.append(
            PreparedCase(
                case=case,
                routed=expanded.routed,
                direct_lookup=None,
                retrieved_sections=tuple(retrieved),
                delivered_sections=tuple(delivered),
                retrieval_ms=retrieval_ms,
                permission_leak=leak,
            )
        )
    return prepared


def _grade_stages_1_and_2(
    prepared: PreparedCase,
    *,
    actual_outcome: str,
    llm_called: bool,
    schema_pass: bool | None,
    quote_pass: bool | None,
    answer: str | None,
    comparison: ComparisonResult | None,
    citations: Sequence[Citation],
    error_stage: FailureStage | None = None,
    error_reason: str = "",
) -> tuple[bool | None, bool, bool, FailureStage | None, str]:
    """1~2단계 자동 채점: `(source_acc, permission_pass, rule_pass, failure_stage, failure_reason)`."""
    case = prepared.case
    cited_ids = [c.section_id for c in citations]
    cited_set = set(cited_ids)

    source_acc: bool | None = None
    if case.gold_section_ids:
        source_acc = set(case.gold_section_ids).issubset(cited_set)

    # 권한 필터 차단 검증
    permission_reasons: list[str] = []
    if prepared.permission_leak:
        permission_reasons.append("직위 열람 권한 밖 문서 절이 검색·조회 결과에 포함되었습니다.")
    if case.expected_outcome == "permission_denied":
        if actual_outcome != "permission_denied" or answer is not None or citations:
            permission_reasons.append(
                f"권한 차단 기대(permission_denied)와 불일치(실제={actual_outcome})."
            )
    elif case.category == "permission" and case.expected_outcome == "no_evidence":
        if actual_outcome != "no_evidence" or answer is not None or citations:
            permission_reasons.append(
                f"권한 밖 검색 무근거 기대(no_evidence)와 불일치(실제={actual_outcome})."
            )
    permission_pass = not permission_reasons

    # 호출 오류/차단이 먼저 발생한 경우
    if error_stage is not None:
        return source_acc, permission_pass, False, error_stage, error_reason

    if not permission_pass:
        return source_acc, False, False, "permission", "; ".join(permission_reasons)

    if llm_called and schema_pass is False:
        return source_acc, permission_pass, False, "schema", "JSON Schema 파싱에 실패했습니다."

    if llm_called and quote_pass is False:
        return (
            source_acc,
            permission_pass,
            False,
            "quote",
            error_reason or "4중 근거 게이트(후보 ID/원문 인용) 검증에 실패했습니다.",
        )

    if actual_outcome != case.expected_outcome:
        return (
            source_acc,
            permission_pass,
            False,
            "rule",
            f"결과 상태 불일치(기대={case.expected_outcome}, 실제={actual_outcome}).",
        )

    if case.expected_outcome == "answered":
        if source_acc is False:
            return (
                False,
                permission_pass,
                False,
                "source",
                f"정답 절 미인용(기대={case.gold_section_ids}, 실제={cited_ids}).",
            )
        if not (answer and answer.strip()):
            return source_acc, permission_pass, False, "rule", "답변 본문이 비어 있습니다."

        if case.expected_comparison is not None:
            ok, msg = _check_comparison_rule(case.expected_comparison, comparison)
            if not ok:
                return source_acc, permission_pass, False, "rule", msg
        elif llm_called and comparison is not None:
            return (
                source_acc,
                permission_pass,
                False,
                "rule",
                "비교 질문이 아닌데 comparison이 null이 아닙니다.",
            )

        missing_kw = [
            kw for kw in _required_keywords(case) if kw.lower() not in answer.lower()
        ]
        if missing_kw:
            return (
                source_acc,
                permission_pass,
                False,
                "rule",
                f"필수 표/핵심 값 누락: {', '.join(missing_kw)}",
            )
    else:
        if answer is not None or citations:
            return (
                source_acc,
                permission_pass,
                False,
                "rule",
                f"비답변 상태({case.expected_outcome})에 답변 또는 인용이 포함되었습니다.",
            )

    return source_acc, permission_pass, True, None, ""


async def evaluate_prepared_case(
    prepared: PreparedCase,
    *,
    run_index: int,
    target: ModelTarget,
    model_name: str,
    gateway: QualityGateway,
    use_judge: bool = False,
    judge_model: str | None = None,
    judge_reasoning_effort: str | None = None,
) -> CaseRunOutcome:
    """고정된 단일 문항을 지정 모델로 실행하고 1~3단계 채점을 수행한다."""
    case = prepared.case
    ctype = canonical_type(case.category)
    delivered_ids = [s.section_id for s in prepared.delivered_sections]

    # 1) 번호 직접 조회 경로: 모델 호출 없이 PostgreSQL 결과를 평가
    if prepared.routed.route == "direct_lookup":
        assert prepared.direct_lookup is not None
        direct = prepared.direct_lookup
        answered = direct.outcome == "answered"
        answer = "\n\n".join(s.content for s in direct.sections) if answered else None
        citations = [
            Citation(
                section_id=s.section_id,
                doc_id=s.doc_id,
                section_code=s.section_code,
                quote=s.content,
            )
            for s in direct.sections
        ]
        source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
            prepared,
            actual_outcome=direct.outcome,
            llm_called=False,
            schema_pass=None,
            quote_pass=None,
            answer=answer,
            comparison=None,
            citations=citations,
        )
        return CaseRunOutcome(
            run_index=run_index,
            target=target,
            model=model_name,
            case_id=case.case_id,
            canonical_type=ctype,
            category=case.category,
            role=case.role,
            route=case.route,
            expected_outcome=case.expected_outcome,
            actual_outcome=direct.outcome,
            llm_called=False,
            schema_pass=None,
            quote_pass=None,
            source_acc=source_acc,
            permission_pass=perm_pass,
            rule_pass=rule_pass,
            overall_pass=rule_pass,
            failure_stage=fail_stage,
            failure_reason=fail_reason,
            answer=answer,
            comparison=None,
            cited_section_ids=[c.section_id for c in citations],
            delivered_section_ids=[],
            retrieval_ms=prepared.retrieval_ms,
            llm_latency_ms=0,
            total_latency_ms=prepared.retrieval_ms,
        )

    # 2) 1단계 리랭크 임계값에서 모든 후보가 탈락한 경우: 모델 호출 없이 no_evidence
    if not prepared.delivered_sections:
        source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
            prepared,
            actual_outcome="no_evidence",
            llm_called=False,
            schema_pass=None,
            quote_pass=None,
            answer=None,
            comparison=None,
            citations=[],
        )
        return CaseRunOutcome(
            run_index=run_index,
            target=target,
            model=model_name,
            case_id=case.case_id,
            canonical_type=ctype,
            category=case.category,
            role=case.role,
            route=case.route,
            expected_outcome=case.expected_outcome,
            actual_outcome="no_evidence",
            llm_called=False,
            schema_pass=None,
            quote_pass=None,
            source_acc=source_acc,
            permission_pass=perm_pass,
            rule_pass=rule_pass,
            overall_pass=rule_pass,
            failure_stage=fail_stage,
            failure_reason=fail_reason,
            answer=None,
            comparison=None,
            cited_section_ids=[],
            delivered_section_ids=[],
            retrieval_ms=prepared.retrieval_ms,
            llm_latency_ms=0,
            total_latency_ms=prepared.retrieval_ms,
        )

    # 3) 모델 호출 경로 (동일 후보·순서·프롬프트·JSON Schema)
    started = time.perf_counter()
    try:
        llm_result = await gateway.generate_answer(
            prepared.routed,
            prepared.delivered_sections,
            target=target,
        )
    except CloudTransferBlockedError as error:
        llm_ms = round((time.perf_counter() - started) * 1000)
        source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
            prepared,
            actual_outcome="blocked",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            answer=None,
            comparison=None,
            citations=[],
            error_stage="blocked",
            error_reason=str(error),
        )
        return CaseRunOutcome(
            run_index=run_index,
            target=target,
            model=model_name,
            case_id=case.case_id,
            canonical_type=ctype,
            category=case.category,
            role=case.role,
            route=case.route,
            expected_outcome=case.expected_outcome,
            actual_outcome="blocked",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            source_acc=source_acc,
            permission_pass=perm_pass,
            rule_pass=rule_pass,
            overall_pass=False,
            failure_stage=fail_stage,
            failure_reason=fail_reason,
            delivered_section_ids=delivered_ids,
            retrieval_ms=prepared.retrieval_ms,
            llm_latency_ms=llm_ms,
            total_latency_ms=prepared.retrieval_ms + llm_ms,
        )
    except LLMParseError as error:
        llm_ms = round((time.perf_counter() - started) * 1000)
        source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
            prepared,
            actual_outcome="parse_error",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            answer=None,
            comparison=None,
            citations=[],
            error_stage="schema",
            error_reason=str(error),
        )
        return CaseRunOutcome(
            run_index=run_index,
            target=target,
            model=model_name,
            case_id=case.case_id,
            canonical_type=ctype,
            category=case.category,
            role=case.role,
            route=case.route,
            expected_outcome=case.expected_outcome,
            actual_outcome="parse_error",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            source_acc=source_acc,
            permission_pass=perm_pass,
            rule_pass=rule_pass,
            overall_pass=False,
            failure_stage=fail_stage,
            failure_reason=fail_reason,
            delivered_section_ids=delivered_ids,
            retrieval_ms=prepared.retrieval_ms,
            llm_latency_ms=llm_ms,
            total_latency_ms=prepared.retrieval_ms + llm_ms,
        )
    except LLMError as error:
        llm_ms = round((time.perf_counter() - started) * 1000)
        source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
            prepared,
            actual_outcome="error",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            answer=None,
            comparison=None,
            citations=[],
            error_stage="error",
            error_reason=str(error),
        )
        return CaseRunOutcome(
            run_index=run_index,
            target=target,
            model=model_name,
            case_id=case.case_id,
            canonical_type=ctype,
            category=case.category,
            role=case.role,
            route=case.route,
            expected_outcome=case.expected_outcome,
            actual_outcome="error",
            llm_called=True,
            schema_pass=False,
            quote_pass=False,
            source_acc=source_acc,
            permission_pass=perm_pass,
            rule_pass=rule_pass,
            overall_pass=False,
            failure_stage=fail_stage,
            failure_reason=fail_reason,
            delivered_section_ids=delivered_ids,
            retrieval_ms=prepared.retrieval_ms,
            llm_latency_ms=llm_ms,
            total_latency_ms=prepared.retrieval_ms + llm_ms,
        )

    # 4중 근거 게이트 검증 (1단계 임계값은 prepare_cases에서 이미 고정 적용됨)
    gate = verify_answer_evidence(
        prepared.delivered_sections,
        llm_result,
        require_threshold_filter=False,
    )
    quote_pass = gate.outcome != "quote_mismatch"
    gate_reason = "; ".join(gate.failures) if gate.outcome == "quote_mismatch" else ""

    source_acc, perm_pass, rule_pass, fail_stage, fail_reason = _grade_stages_1_and_2(
        prepared,
        actual_outcome=gate.outcome,
        llm_called=True,
        schema_pass=True,
        quote_pass=quote_pass,
        answer=gate.answer,
        comparison=gate.comparison,
        citations=gate.citations,
        error_reason=gate_reason,
    )

    cost_usd = estimate_cost_usd(
        target,
        llm_result.model,
        input_tokens=llm_result.input_tokens,
        cached_input_tokens=llm_result.cached_input_tokens,
        output_tokens=llm_result.output_tokens,
    )

    # 3단계 고정 상위 모델 LLM Judge (1~2단계 통과한 답변 문항만 호출)
    judge_evaluated = False
    judge_grounded: bool | None = None
    judge_answers: bool | None = None
    judge_pass: bool | None = None
    used_judge_model: str | None = None
    judge_reason: str | None = None
    judge_cost_usd = 0.0
    overall_pass = rule_pass

    if use_judge and rule_pass and case.expected_outcome == "answered" and gate.answer:
        judge_evaluated = True
        try:
            judge_res = await gateway.judge_answer(
                case.question,
                gate.answer,
                prepared.delivered_sections,
                expected_answer=case.expected_answer,
                judge_model=judge_model,
                reasoning_effort=judge_reasoning_effort,
            )
            used_judge_model = judge_res.model
            judge_grounded = judge_res.verdict.grounded
            judge_answers = judge_res.verdict.answers_question
            judge_reason = judge_res.verdict.reason
            judge_pass = judge_grounded and judge_answers
            judge_cost_usd = estimate_cost_usd(
                "openai_upper",
                judge_res.model,
                input_tokens=judge_res.input_tokens,
                cached_input_tokens=judge_res.cached_input_tokens,
                output_tokens=judge_res.output_tokens,
            )
            if not judge_pass:
                overall_pass = False
                fail_stage = "judge"
                flags = []
                if not judge_grounded:
                    flags.append("grounded=false")
                if not judge_answers:
                    flags.append("answers_question=false")
                fail_reason = f"LLM Judge 불합격({', '.join(flags)}): {judge_reason}"
        except LLMError as error:
            judge_pass = False
            overall_pass = False
            fail_stage = "judge"
            judge_reason = str(error)
            fail_reason = f"LLM Judge 호출 실패: {error}"

    return CaseRunOutcome(
        run_index=run_index,
        target=target,
        model=llm_result.model,
        case_id=case.case_id,
        canonical_type=ctype,
        category=case.category,
        role=case.role,
        route=case.route,
        expected_outcome=case.expected_outcome,
        actual_outcome=gate.outcome,
        llm_called=True,
        schema_pass=True,
        quote_pass=quote_pass,
        source_acc=source_acc,
        permission_pass=perm_pass,
        rule_pass=rule_pass,
        judge_evaluated=judge_evaluated,
        judge_grounded=judge_grounded,
        judge_answers_question=judge_answers,
        judge_pass=judge_pass,
        judge_model=used_judge_model,
        judge_reason=judge_reason,
        overall_pass=overall_pass,
        failure_stage=fail_stage,
        failure_reason=fail_reason,
        answer=gate.answer,
        comparison=gate.comparison,
        cited_section_ids=[c.section_id for c in gate.citations],
        delivered_section_ids=delivered_ids,
        retrieval_ms=prepared.retrieval_ms,
        llm_latency_ms=llm_result.latency_ms,
        total_latency_ms=prepared.retrieval_ms + llm_result.latency_ms,
        input_tokens=llm_result.input_tokens,
        cached_input_tokens=llm_result.cached_input_tokens,
        output_tokens=llm_result.output_tokens,
        reasoning_tokens=llm_result.reasoning_tokens,
        cost_usd=cost_usd,
        judge_cost_usd=judge_cost_usd,
    )


async def run_quality_benchmark(
    prepared_cases: Sequence[PreparedCase],
    *,
    targets: Sequence[ModelTarget],
    gateway: QualityGateway,
    model_names: Mapping[ModelTarget, str],
    runs: int = 3,
    use_judge: bool = False,
    judge_model: str | None = None,
    judge_reasoning_effort: str | None = None,
) -> tuple[dict[ModelTarget, list[CaseRunOutcome]], list[ModelQualitySummary]]:
    """고정된 후보로 모든 대상 모델을 `runs`회 평가하고 요약을 집계한다."""
    if runs < 1:
        raise ValueError("runs는 1 이상이어야 합니다.")

    results_by_target: dict[ModelTarget, list[CaseRunOutcome]] = {}
    summaries: list[ModelQualitySummary] = []

    for target in targets:
        target_results: list[CaseRunOutcome] = []
        for run_idx in range(1, runs + 1):
            for prepared in prepared_cases:
                outcome = await evaluate_prepared_case(
                    prepared,
                    run_index=run_idx,
                    target=target,
                    model_name=model_names[target],
                    gateway=gateway,
                    use_judge=use_judge,
                    judge_model=judge_model,
                    judge_reasoning_effort=judge_reasoning_effort,
                )
                target_results.append(outcome)
        results_by_target[target] = target_results
        summaries.append(
            summarize_model_quality(
                target=target,
                model=model_names[target],
                runs=runs,
                results=target_results,
            )
        )

    return results_by_target, summaries


def _bool_rate(values: Sequence[bool | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(1 for v in present if v) / len(present)


def summarize_model_quality(
    *,
    target: ModelTarget,
    model: str,
    runs: int,
    results: Sequence[CaseRunOutcome],
) -> ModelQualitySummary:
    """단일 모델의 다회차 실행 결과를 스키마·인용·5개 유형·지연시간·비용으로 집계한다."""
    total_exec = len(results)
    case_ids = list(dict.fromkeys(r.case_id for r in results))
    case_count = len(case_ids)
    llm_execs = [r for r in results if r.llm_called]
    llm_case_count = len({r.case_id for r in llm_execs})

    run_pass_rates: list[float] = []
    for run_idx in range(1, runs + 1):
        run_rows = [r for r in results if r.run_index == run_idx]
        if run_rows:
            run_pass_rates.append(sum(1 for r in run_rows if r.overall_pass) / len(run_rows))

    avg_pass = sum(run_pass_rates) / len(run_pass_rates) if run_pass_rates else 0.0
    min_pass = min(run_pass_rates) if run_pass_rates else 0.0
    max_pass = max(run_pass_rates) if run_pass_rates else 0.0

    # 5개 표준 유형별 정답률 (표준 순서 우선 + 추가 유형 보존)
    present_types = list(dict.fromkeys(r.canonical_type for r in results))
    ordered_types = [t for t in CANONICAL_TYPES if t in present_types] + [
        t for t in present_types if t not in CANONICAL_TYPES
    ]
    by_type = {
        ctype: sum(1 for r in results if r.canonical_type == ctype and r.overall_pass)
        / sum(1 for r in results if r.canonical_type == ctype)
        for ctype in ordered_types
    }

    by_category: dict[str, float] = {}
    for cat in dict.fromkeys(r.category for r in results):
        group = [r for r in results if r.category == cat]
        by_category[cat] = sum(1 for r in group if r.overall_pass) / len(group)

    all_seconds = [r.total_latency_ms / 1000.0 for r in results]
    llm_seconds = [r.llm_latency_ms / 1000.0 for r in llm_execs]
    judged = [r for r in results if r.judge_evaluated]

    total_cost = sum(r.cost_usd for r in results)
    avg_cost = total_cost / total_exec if total_exec else 0.0

    return ModelQualitySummary(
        target=target,
        model=model,
        runs=runs,
        case_count=case_count,
        llm_case_count=llm_case_count,
        schema_pass_rate=_bool_rate([r.schema_pass for r in llm_execs]),
        quote_pass_rate=_bool_rate([r.quote_pass for r in llm_execs]),
        source_acc_rate=_bool_rate([r.source_acc for r in results]),
        permission_pass_rate=sum(1 for r in results if r.permission_pass) / total_exec
        if total_exec
        else 0.0,
        rule_pass_rate=sum(1 for r in results if r.rule_pass) / total_exec
        if total_exec
        else 0.0,
        judge_evaluated_count=len(judged),
        judge_grounded_rate=_bool_rate([r.judge_grounded for r in judged]),
        judge_answers_rate=_bool_rate([r.judge_answers_question for r in judged]),
        judge_pass_rate=_bool_rate([r.judge_pass for r in judged]),
        avg_pass_rate=avg_pass,
        min_pass_rate=min_pass,
        max_pass_rate=max_pass,
        run_pass_rates=run_pass_rates,
        by_type=by_type,
        by_category=by_category,
        avg_seconds=sum(all_seconds) / total_exec if total_exec else 0.0,
        p50_seconds=_percentile(all_seconds, 0.50),
        p95_seconds=_percentile(all_seconds, 0.95),
        llm_p50_seconds=_percentile(llm_seconds, 0.50) if llm_seconds else None,
        llm_p95_seconds=_percentile(llm_seconds, 0.95) if llm_seconds else None,
        total_input_tokens=sum(r.input_tokens for r in results),
        total_cached_input_tokens=sum(r.cached_input_tokens for r in results),
        total_output_tokens=sum(r.output_tokens for r in results),
        total_reasoning_tokens=sum(r.reasoning_tokens for r in results),
        avg_cost_usd=avg_cost,
        cost_per_1k_usd=avg_cost * 1000.0,
        judge_total_cost_usd=sum(r.judge_cost_usd for r in results),
    )


def _fmt_opt_rate(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def append_quality_history_csv(
    path: Path | str,
    summaries: Sequence[ModelQualitySummary],
    *,
    retrieval_label: str,
) -> Path:
    """모델 품질 평가 요약 이력을 CSV(UTF-8 BOM)에 누적 기록한다."""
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
                    "retrieval",
                    "target",
                    "model",
                    "runs",
                    "문항수",
                    "schema",
                    "quote_pass",
                    "source_acc",
                    "permission_pass",
                    "rule",
                    "judge_grounded",
                    "judge_answers",
                    "avg_pass",
                    "min_pass",
                    "type_general",
                    "type_threshold",
                    "type_table",
                    "type_no_evidence",
                    "type_permission",
                    "p50_s",
                    "p95_s",
                    "cost_per_1k_usd",
                ]
            )
        for s in summaries:
            writer.writerow(
                [
                    timestamp,
                    retrieval_label,
                    s.target,
                    s.model,
                    s.runs,
                    s.case_count,
                    _fmt_opt_rate(s.schema_pass_rate),
                    _fmt_opt_rate(s.quote_pass_rate),
                    _fmt_opt_rate(s.source_acc_rate),
                    f"{s.permission_pass_rate:.3f}",
                    f"{s.rule_pass_rate:.3f}",
                    _fmt_opt_rate(s.judge_grounded_rate),
                    _fmt_opt_rate(s.judge_answers_rate),
                    f"{s.avg_pass_rate:.3f}",
                    f"{s.min_pass_rate:.3f}",
                    _fmt_opt_rate(s.by_type.get("general")),
                    _fmt_opt_rate(s.by_type.get("threshold")),
                    _fmt_opt_rate(s.by_type.get("table")),
                    _fmt_opt_rate(s.by_type.get("no_evidence")),
                    _fmt_opt_rate(s.by_type.get("permission")),
                    f"{s.p50_seconds:.3f}",
                    f"{s.p95_seconds:.3f}",
                    f"{s.cost_per_1k_usd:.4f}",
                ]
            )
    return out


def _win_loss_symbol(candidate_rate: float, baseline_rate: float) -> str:
    if candidate_rate > baseline_rate + 1e-9:
        return "▲"
    if candidate_rate < baseline_rate - 1e-9:
        return "▼"
    return "="


def write_quality_compare_csv(
    path: Path | str,
    results_by_target: Mapping[ModelTarget, Sequence[CaseRunOutcome]],
    *,
    baseline_target: ModelTarget | None = None,
) -> Path:
    """문항별 모델 승패(통과율·결과·지연시간·실패 원인) 병렬 비교 CSV를 저장한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = list(results_by_target.keys())
    if not targets:
        raise ValueError("비교할 모델 실행 결과가 없습니다.")

    baseline = (
        baseline_target
        if baseline_target in targets
        else ("openai" if "openai" in targets else targets[0])
    )
    compare_targets = [t for t in targets if t != baseline]

    grouped: dict[ModelTarget, dict[str, list[CaseRunOutcome]]] = {}
    for target, rows in results_by_target.items():
        by_case: dict[str, list[CaseRunOutcome]] = {}
        for row in rows:
            by_case.setdefault(row.case_id, []).append(row)
        grouped[target] = by_case

    case_order = list(grouped[targets[0]].keys())

    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = [
            "case_id",
            "type",
            "category",
            "role",
            "route",
            "expected_outcome",
        ]
        for target in targets:
            header.extend(
                [
                    f"{target}_pass",
                    f"{target}_outcome",
                    f"{target}_p50_s",
                    f"{target}_fail_reason",
                ]
            )
        for target in compare_targets:
            header.append(f"{target}_vs_{baseline}")
        writer.writerow(header)

        for case_id in case_order:
            sample = grouped[targets[0]][case_id][0]
            row_out: list[str] = [
                sample.case_id,
                sample.canonical_type,
                sample.category,
                sample.role,
                sample.route,
                sample.expected_outcome,
            ]
            pass_rates: dict[ModelTarget, float] = {}
            for target in targets:
                runs = grouped[target][case_id]
                passed = sum(1 for r in runs if r.overall_pass)
                total = len(runs)
                rate = passed / total if total else 0.0
                pass_rates[target] = rate
                status = "PASS" if passed == total else "FAIL"
                outcomes = "/".join(dict.fromkeys(r.actual_outcome for r in runs))
                p50 = _percentile([r.total_latency_ms / 1000.0 for r in runs], 0.50)
                reasons = list(
                    dict.fromkeys(
                        f"[{r.failure_stage}] {r.failure_reason}"
                        for r in runs
                        if not r.overall_pass and r.failure_reason
                    )
                )
                row_out.extend(
                    [
                        f"{passed}/{total} {status}",
                        outcomes,
                        f"{p50:.3f}",
                        " | ".join(reasons),
                    ]
                )
            for target in compare_targets:
                row_out.append(_win_loss_symbol(pass_rates[target], pass_rates[baseline]))
            writer.writerow(row_out)

    return out


def write_quality_failures_csv(
    path: Path | str,
    results_by_target: Mapping[ModelTarget, Sequence[CaseRunOutcome]],
) -> Path:
    """실패한 문항의 단계·원인·기대/실제 결과·인용 ID를 CSV로 저장한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "target",
                "model",
                "case_id",
                "type",
                "category",
                "role",
                "expected_outcome",
                "actual_outcome",
                "failure_stage",
                "failure_reason",
                "cited_section_ids",
                "latency_ms",
            ]
        )
        for rows in results_by_target.values():
            for r in rows:
                if r.overall_pass:
                    continue
                writer.writerow(
                    [
                        r.run_index,
                        r.target,
                        r.model,
                        r.case_id,
                        r.canonical_type,
                        r.category,
                        r.role,
                        r.expected_outcome,
                        r.actual_outcome,
                        r.failure_stage or "",
                        r.failure_reason,
                        " ".join(r.cited_section_ids),
                        r.total_latency_ms,
                    ]
                )
    return out


def write_quality_report_json(
    path: Path | str,
    report: QualityBenchmarkReport,
) -> Path:
    """품질 평가 전체 상세 결과를 JSON으로 저장한다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out
