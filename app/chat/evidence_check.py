"""4중 근거 게이트 및 안전 발췌 폴백 (시스템 설계 7.3절·8.2절).

1단계: 리랭크 점수 임계값(`RERANK_THRESHOLD`) 미만 후보 제거 (0건이면 LLM 호출 없이 `no_evidence`)
2단계: 모델의 `has_sufficient_evidence` 판단 및 필수 필드 확인 (`false`이면 `no_evidence`)
3단계: 모델이 인용한 `section_id`가 실제 전달한 후보 풀에 있는지, 메타데이터가 일치하는지 대조
4단계: 인용문(`quote`, 최소 8자)이 저장된 절 원문(`content`)의 부분문자열인지 검증
       (3~4단계 실패 시 모델 답변을 전면 차단하고 `quote_mismatch` 반환)
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

from app.chat.schemas.chat import Citation, ComparisonResult, LLMAnswerSchema
from app.core.config import settings
from app.ingestion.schemas.document import normalize_newlines

DEFAULT_RERANK_THRESHOLD = 0.35
MIN_QUOTE_LENGTH = 8

NO_EVIDENCE_MESSAGE = "문서에서 근거를 찾을 수 없습니다."
QUOTE_MISMATCH_MESSAGE = (
    "모델 답변의 인용이 저장된 원문과 일치하지 않아 답변을 차단했습니다."
)
EXTRACTIVE_FALLBACK_MESSAGE = (
    "모델 응답 지연으로 검증된 원문 조항 발췌를 대신 표시합니다."
)

_WHITESPACE_RE = re.compile(r"\s+")
_PIPE_SPACING_RE = re.compile(r"\s*\|\s*")
_OUTER_QUOTES = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
)


class EvidenceCandidate(Protocol):
    """리랭크를 통과한 후보 절의 최소 인터페이스 (`RetrievedSection` 호환)."""

    section_id: str
    doc_id: str
    section_code: str
    content: str
    score: float


CandidateT = TypeVar("CandidateT", bound=EvidenceCandidate)


class EvidenceGateResult(BaseModel):
    """4중 근거 게이트 판정 결과."""

    outcome: Literal[
        "answered",
        "no_evidence",
        "quote_mismatch",
        "extractive_fallback",
    ]
    passed: bool
    answer: str | None = None
    comparison: ComparisonResult | None = None
    citations: list[Citation] = Field(default_factory=list)
    message: str
    failures: list[str] = Field(default_factory=list)
    passed_candidate_ids: list[str] = Field(default_factory=list)


def get_rerank_threshold(threshold: float | None = None) -> float:
    """명시 임계값이 없으면 설정(`settings.rerank_threshold`) 또는 기본값을 반환한다."""
    if threshold is not None:
        return threshold
    configured = getattr(settings, "rerank_threshold", DEFAULT_RERANK_THRESHOLD)
    return float(configured)


def filter_candidates_by_threshold(
    candidates: Sequence[CandidateT],
    *,
    threshold: float | None = None,
) -> list[CandidateT]:
    """[1단계] 리랭크 점수가 임계값 이상인 후보만 원래 순서를 유지해 반환한다."""
    cutoff = get_rerank_threshold(threshold)
    return [candidate for candidate in candidates if candidate.score >= cutoff]


def build_no_evidence_result(
    reason: str | None = None,
    *,
    passed_candidate_ids: Sequence[str] = (),
) -> EvidenceGateResult:
    """근거 없음(`no_evidence`) 표준 결과를 생성한다."""
    return EvidenceGateResult(
        outcome="no_evidence",
        passed=False,
        answer=None,
        comparison=None,
        citations=[],
        message=NO_EVIDENCE_MESSAGE,
        failures=[reason] if reason else [],
        passed_candidate_ids=list(passed_candidate_ids),
    )


def _strip_outer_quotes(text: str) -> str:
    stripped = text.strip()
    for left, right in _OUTER_QUOTES:
        if len(stripped) >= 2 and stripped.startswith(left) and stripped.endswith(right):
            return stripped[len(left) : len(stripped) - len(right)].strip()
    return stripped


def normalize_quote_text(text: str) -> str:
    """개행(`\r\n`→`\n`)과 연속 공백을 단일 공백으로 정규화한다."""
    lf = normalize_newlines(text)
    return _WHITESPACE_RE.sub(" ", lf).strip()


def _normalize_table_pipes(text: str) -> str:
    """마크다운 표 파이프(`|`) 주변 공백과 바깥쪽 파이프 차이를 보수적으로 정규화한다."""
    normalized = normalize_quote_text(text)
    normalized = _PIPE_SPACING_RE.sub(" | ", normalized)
    return normalized.strip(" |").strip()


def quote_matches_content(
    quote: str,
    content: str,
    *,
    min_length: int = MIN_QUOTE_LENGTH,
) -> bool:
    """[4단계] 인용문이 저장된 절 원문의 부분문자열인지 검사한다."""
    cleaned_quote = _strip_outer_quotes(quote)
    normalized_quote = normalize_quote_text(cleaned_quote)
    if len(normalized_quote) < min_length:
        return False

    normalized_content = normalize_quote_text(content)
    if normalized_quote in normalized_content:
        return True

    # 마크다운 표 행 인용 시 파이프 공백/외곽 파이프 차이만 보수적으로 허용한다.
    if "|" in cleaned_quote or "|" in content:
        table_quote = _normalize_table_pipes(cleaned_quote)
        if len(table_quote) < min_length:
            return False
        table_content = _normalize_table_pipes(content)
        return table_quote in table_content

    return False


def _section_code_matches(cited_code: str, actual_code: str) -> bool:
    cited = cited_code.strip()
    actual = actual_code.strip()
    if not cited:
        return True
    if cited == actual:
        return True
    # 분할 절(`4.2#1`)에 대해 모델이 기본 절 번호(`4.2`)를 적은 경우 허용하고 서버 값으로 정규화
    return actual.startswith(f"{cited}#")


def _block_quote_mismatch(
    failures: list[str],
    passed_candidate_ids: Sequence[str],
) -> EvidenceGateResult:
    return EvidenceGateResult(
        outcome="quote_mismatch",
        passed=False,
        answer=None,
        comparison=None,
        citations=[],
        message=QUOTE_MISMATCH_MESSAGE,
        failures=failures,
        passed_candidate_ids=list(passed_candidate_ids),
    )


def verify_answer_evidence(
    candidates: Sequence[EvidenceCandidate],
    llm_output: LLMAnswerSchema | object,
    *,
    threshold: float | None = None,
    min_quote_length: int = MIN_QUOTE_LENGTH,
    stored_contents: Mapping[str, str] | None = None,
    require_threshold_filter: bool = True,
) -> EvidenceGateResult:
    """1~4단계 근거 게이트를 순서대로 적용해 모델 답변을 허용하거나 차단한다.

    - `candidates`: 리랭크 결과(또는 1단계 필터를 거친 실제 LLM 전달 후보 목록)
    - `llm_output`: 모델의 구조화 출력 (`LLMAnswerSchema` 또는 호환 객체)
    - `stored_contents`: 별도 DB 원문 맵(`section_id -> content`)을 넘기면 해당 원문으로 대조
    """
    # 1단계: 리랭크 점수 임계값 필터링
    delivered = (
        filter_candidates_by_threshold(candidates, threshold=threshold)
        if require_threshold_filter
        else list(candidates)
    )
    passed_ids = [candidate.section_id for candidate in delivered]
    if not delivered:
        return build_no_evidence_result(
            f"임계값({get_rerank_threshold(threshold):.2f}) 이상인 후보 절이 없습니다."
        )

    # 2단계: 모델의 충분성 판단 및 필수 출력 확인
    # `LLMResult`처럼 `.answer` 속성에 `LLMAnswerSchema`를 감싼 객체도 그대로 허용한다.
    raw_output = (
        llm_output.answer
        if isinstance(getattr(llm_output, "answer", None), LLMAnswerSchema)
        else llm_output
    )
    parsed = (
        raw_output
        if isinstance(raw_output, LLMAnswerSchema)
        else LLMAnswerSchema.model_validate(raw_output)
    )
    if not parsed.has_sufficient_evidence:
        return build_no_evidence_result(
            "모델이 근거 부족(has_sufficient_evidence=false)으로 판정했습니다.",
            passed_candidate_ids=passed_ids,
        )

    answer_text = parsed.answer.strip()
    if not answer_text:
        return _block_quote_mismatch(
            ["모델이 근거 충분으로 응답했으나 답변 본문이 비어 있습니다."],
            passed_ids,
        )
    if not parsed.citations:
        return _block_quote_mismatch(
            ["모델이 근거 충분으로 응답했으나 인용 목록이 비어 있습니다."],
            passed_ids,
        )

    # 3단계(후보 ID 풀·메타데이터 대조) + 4단계(저장 원문 부분문자열 대조)
    candidate_by_id = {candidate.section_id: candidate for candidate in delivered}
    verified_citations: list[Citation] = []
    failures: list[str] = []

    for idx, citation in enumerate(parsed.citations, start=1):
        section_id = citation.section_id.strip()
        candidate = candidate_by_id.get(section_id)
        if candidate is None:
            failures.append(
                f"인용 #{idx}: 전달된 후보에 없는 section_id입니다 ({section_id!r})."
            )
            continue

        cited_doc_id = citation.doc_id.strip()
        if cited_doc_id and cited_doc_id.upper() != candidate.doc_id.upper():
            failures.append(
                f"인용 #{idx}: doc_id 불일치 "
                f"(응답 {cited_doc_id!r} != 후보 {candidate.doc_id!r})."
            )
            continue

        if not _section_code_matches(citation.section_code, candidate.section_code):
            failures.append(
                f"인용 #{idx}: section_code 불일치 "
                f"(응답 {citation.section_code!r} != 후보 {candidate.section_code!r})."
            )
            continue

        if stored_contents is not None:
            if section_id not in stored_contents:
                failures.append(
                    f"인용 #{idx}: 저장소 원문에서 section_id를 찾을 수 없습니다 ({section_id!r})."
                )
                continue
            source_content = stored_contents[section_id]
        else:
            source_content = candidate.content

        cleaned_quote = _strip_outer_quotes(citation.quote)
        if len(normalize_quote_text(cleaned_quote)) < min_quote_length:
            failures.append(
                f"인용 #{idx}: 인용문이 최소 길이({min_quote_length}자) 미만입니다 "
                f"({cleaned_quote!r})."
            )
            continue

        if not quote_matches_content(
            cleaned_quote,
            source_content,
            min_length=min_quote_length,
        ):
            failures.append(
                f"인용 #{idx}: 인용문이 {section_id}의 저장 원문과 일치하지 않습니다."
            )
            continue

        # 문서번호와 절 번호는 서버의 후보 메타데이터를 기준으로 확정한다.
        verified_citations.append(
            Citation(
                section_id=candidate.section_id,
                doc_id=candidate.doc_id,
                section_code=candidate.section_code,
                quote=normalize_newlines(cleaned_quote).strip(),
            )
        )

    if failures:
        return _block_quote_mismatch(failures, passed_ids)

    return EvidenceGateResult(
        outcome="answered",
        passed=True,
        answer=answer_text,
        comparison=parsed.comparison,
        citations=verified_citations,
        message="근거 검증을 통과했습니다.",
        failures=[],
        passed_candidate_ids=passed_ids,
    )


def build_extractive_fallback(
    candidates: Sequence[EvidenceCandidate],
    *,
    threshold: float | None = None,
    max_items: int = 3,
    excerpt_chars: int = 300,
) -> EvidenceGateResult:
    """로컬 LLM 장애·타임아웃 시 클라우드 우회 없이 검증된 원문 발췌만 반환한다."""
    delivered = filter_candidates_by_threshold(candidates, threshold=threshold)
    passed_ids = [candidate.section_id for candidate in delivered]
    if not delivered:
        return build_no_evidence_result(
            "발췌할 임계값 이상 후보 절이 없습니다.",
        )

    excerpts: list[Citation] = []
    for candidate in delivered[:max_items]:
        raw = normalize_newlines(candidate.content).strip()
        quote = raw[:excerpt_chars].rstrip()
        excerpts.append(
            Citation(
                section_id=candidate.section_id,
                doc_id=candidate.doc_id,
                section_code=candidate.section_code,
                quote=quote,
            )
        )

    return EvidenceGateResult(
        outcome="extractive_fallback",
        passed=False,
        answer=None,
        comparison=None,
        citations=excerpts,
        message=EXTRACTIVE_FALLBACK_MESSAGE,
        failures=["LLM 호출 실패로 원문 발췌 폴백을 반환했습니다."],
        passed_candidate_ids=passed_ids,
    )
