"""질문 구조화·경로 라우터 및 번호 지정 원문 직접 조회 서비스 (시스템 설계 7.1절).

경로 분기 기준:
- `direct_lookup`: 문서번호와 절 번호를 특정해 원문/조항을 요청할 때 (권한·현행 확인 후 PostgreSQL 직접 조회)
- `threshold_compare`: 수치·단위가 주어지고 기준값·허용 범위와의 비교 판단을 요청할 때
- `reg_qa`: 그 밖의 일반 규정 질의
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.chat.permission_filter import (
    can_read_permission,
    get_read_permissions,
    resolve_role,
)
from app.chat.schemas.chat import (
    ChatAskRequest,
    ComparisonTarget,
    DirectLookupResult,
    DirectLookupSection,
    RoutedQuery,
    RouteType,
)
from app.ingestion.repositories.document_repository import DocumentRepository
from app.ingestion.services.markdown_parser import DOC_ID_PATTERN

# 문서번호 체계는 파서와 같이 쓰고, 질문에서는 소문자 입력도 받는다.
_DOC_ID_RE = re.compile(DOC_ID_PATTERN, re.IGNORECASE)

# 문서번호를 마스킹한 뒤 절 번호(`4.2절`, `제4.2절`, `4.2#1절`, `Section 4.2`)를 추출한다.
_SECTION_CODE_RE = re.compile(
    r"(?:(?:제\s*)?(?P<ko>\d+(?:\.\d+)*(?:#\d+)?)\s*절)"
    r"|(?:\b(?:section|sec\.?)\s*(?P<en>\d+(?:\.\d+)*(?:#\d+)?)\b)",
    re.IGNORECASE,
)

# 날짜(2026-01-15) 및 4자리 연도(2026년)는 측정/비교값에서 제외한다.
_DATE_OR_YEAR_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\s*년")

# 물리/측정 단위 + 기간 단위 (긴 단위를 먼저 배치)
_MEASUREMENT_UNIT_PATTERN = (
    r"%RH|%|°C|℃|°F|℉"
    r"|μm|µm|um|nm|mm|cm|km|m(?![A-Za-z0-9])"
    r"|ppm|ppb"
    r"|MPa|kPa|hPa|Pa|mbar|bar"
    r"|mg/L|μg/L|µg/L|ug/L"
    r"|kg|mg|μg|µg|ug|g(?![A-Za-z0-9])"
    r"|kN|N(?![A-Za-z0-9])"
    r"|mL|ml|L(?![A-Za-z0-9])"
    r"|MHz|kHz|Hz|kV|mV|V(?![A-Za-z0-9])|mA|A(?![A-Za-z0-9])|MΩ|kΩ|Ω|ohm"
    r"|시간|개월|분|초|일|주|년|회"
)
_VALUE_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(?P<value>[+-]?\d+(?:,\d{{3}})*(?:\.\d+)?)\s*"
    rf"(?P<unit>{_MEASUREMENT_UNIT_PATTERN})"
)

# 물리 측정 단위는 비교 단서어가 약해도 기준값 비교 질문일 가능성이 높다.
_DURATION_OR_COUNT_UNITS = frozenset({"시간", "개월", "분", "초", "일", "주", "년", "회"})

# 기준값 비교·판정 의도를 나타내는 표현
_THRESHOLD_CUE_RE = re.compile(
    r"범위|기준|허용|상한|하한|초과|미만|이상|이하|넘|적합|부적합|합격|불합격|판정"
    r"|접수|받아도|가능|되나|돼|될까|괜찮|맞나|맞는|인데\??$|일\s*때"
)

_UNIT_NORMALIZATION = {
    "µm": "μm",
    "µg": "μg",
    "µg/L": "μg/L",
}


def _mask_spans(text: str, pattern: re.Pattern[str]) -> str:
    """정규식에 일치한 구간을 같은 길이의 공백으로 가려 후속 추출 오탐을 막는다."""
    return pattern.sub(lambda m: " " * (m.end() - m.start()), text)


def _extract_doc_ids(question: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for match in _DOC_ID_RE.finditer(question):
        normalized = match.group(0).upper()
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _extract_section_code(masked_without_doc_ids: str) -> str | None:
    match = _SECTION_CODE_RE.search(masked_without_doc_ids)
    if not match:
        return None
    return match.group("ko") or match.group("en")


def _extract_comparison_targets(question: str) -> list[ComparisonTarget]:
    masked = _mask_spans(question, _DOC_ID_RE)
    masked = _mask_spans(masked, _SECTION_CODE_RE)
    masked = _mask_spans(masked, _DATE_OR_YEAR_RE)

    has_cue = bool(_THRESHOLD_CUE_RE.search(masked))
    targets: list[ComparisonTarget] = []
    for match in _VALUE_UNIT_RE.finditer(masked):
        raw_unit = match.group("unit")
        if raw_unit in _DURATION_OR_COUNT_UNITS and not has_cue:
            continue
        raw_value = match.group("value").replace(",", "")
        unit = _UNIT_NORMALIZATION.get(raw_unit, raw_unit)
        targets.append(
            ComparisonTarget(
                raw_text=match.group(0).strip(),
                value=float(raw_value),
                unit=unit,
            )
        )
    return targets


def route_question(
    question: str | ChatAskRequest,
    *,
    extra_search_queries: Sequence[str] = (),
) -> RoutedQuery:
    """질문 원문을 검증·구조화해 검색 문장, 문서/절 번호, 비교값·단위, 처리 경로를 반환한다."""
    request = (
        question
        if isinstance(question, ChatAskRequest)
        else ChatAskRequest(question=question)
    )
    original = request.question

    doc_ids = _extract_doc_ids(original)
    masked_no_docs = _mask_spans(original, _DOC_ID_RE)
    section_code = _extract_section_code(masked_no_docs)
    comparison_targets = _extract_comparison_targets(original)
    has_threshold_cue = bool(_THRESHOLD_CUE_RE.search(masked_no_docs))

    route: RouteType
    if comparison_targets and (
        has_threshold_cue
        or any(t.unit not in _DURATION_OR_COUNT_UNITS for t in comparison_targets)
    ):
        route = "threshold_compare"
    elif doc_ids and section_code:
        route = "direct_lookup"
    else:
        route = "reg_qa"

    # 기준선은 원 질문으로 검색하며, 재작성 문장이 주어져도 원 질문을 맨 앞에 유지한다.
    search_queries: list[str] = [original]
    for candidate in extra_search_queries:
        cleaned = candidate.strip()
        if cleaned and cleaned not in search_queries:
            search_queries.append(cleaned)

    return RoutedQuery(
        original_question=original,
        search_queries=search_queries,
        route=route,
        doc_id=doc_ids[0] if doc_ids else None,
        doc_ids=doc_ids,
        section_code=section_code,
        comparison_target=comparison_targets[0] if comparison_targets else None,
        comparison_targets=comparison_targets,
    )


def execute_direct_lookup(
    session: Session,
    routed: RoutedQuery,
    role: str,
    *,
    repository: DocumentRepository | None = None,
) -> DirectLookupResult:
    """번호로 특정된 현행 절 원문을 직위 권한 확인 후 PostgreSQL에서 조회한다.

    - 대상 문서의 현행본이 존재하지만 열람 권한이 없으면 절 존재 여부나 원문을 노출하지 않고
      `permission_denied`를 반환한다.
    - 권한이 확인되면 분할 절(`4.2#1`, `4.2#2`)까지 포함해 현행 절 원문을 반환한다.
    """
    normalized_role = resolve_role(role)
    read_permissions = get_read_permissions(normalized_role)
    repo = repository or DocumentRepository()

    doc_id = routed.doc_id or ""
    section_code = routed.section_code
    if not doc_id or not section_code:
        return DirectLookupResult(
            outcome="no_evidence",
            doc_id=doc_id,
            section_code=section_code,
            sections=[],
            message="문서번호와 절 번호를 확인할 수 없습니다.",
        )

    current_doc = repo.get_current_document(session, doc_id)
    if current_doc is None:
        return DirectLookupResult(
            outcome="no_evidence",
            doc_id=doc_id,
            section_code=section_code,
            sections=[],
            message="문서에서 근거를 찾을 수 없습니다.",
        )

    if not can_read_permission(normalized_role, current_doc.required_read_permission):
        return DirectLookupResult(
            outcome="permission_denied",
            doc_id=current_doc.doc_id,
            section_code=section_code,
            sections=[],
            message=(
                f"현재 직위({normalized_role})에는 {current_doc.doc_id} 문서를 "
                "열람할 권한이 없습니다."
            ),
        )

    matched_sections = repo.get_current_sections_by_code(
        session,
        current_doc.doc_id,
        section_code,
        allowed_permissions=read_permissions,
    )
    if not matched_sections:
        return DirectLookupResult(
            outcome="no_evidence",
            doc_id=current_doc.doc_id,
            section_code=section_code,
            sections=[],
            message="문서에서 근거를 찾을 수 없습니다.",
        )

    lookup_sections = [
        DirectLookupSection(
            section_id=sec.section_id,
            doc_id=sec.doc_id,
            version=sec.version,
            section_code=sec.section_code,
            section_title=sec.section_title,
            heading_path=sec.heading_path,
            content=sec.content,
            has_table=sec.has_table,
            security_level=current_doc.security_level,
            required_read_permission=current_doc.required_read_permission,
        )
        for sec in matched_sections
    ]
    return DirectLookupResult(
        outcome="answered",
        doc_id=current_doc.doc_id,
        section_code=section_code,
        sections=lookup_sections,
        message="현행 문서 원문을 조회했습니다.",
    )
