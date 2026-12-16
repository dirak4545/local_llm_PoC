"""질의 요청·라우팅·직접 조회·근거 기반 응답 Pydantic 스키마."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RoleCode = Literal[
    "guest",
    "tester",
    "tech_manager_sub",
    "tech_manager_main",
    "quality_manager_sub",
    "quality_manager_main",
    "admin",
]
RouteType = Literal["direct_lookup", "threshold_compare", "reg_qa"]
ChatOutcome = Literal[
    "answered",
    "no_evidence",
    "quote_mismatch",
    "permission_denied",
    "extractive_fallback",
    "rate_limited",
]


class ChatAskRequest(BaseModel):
    """POST /chat/ask 요청 스키마 (시스템 설계 8.3절)."""

    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("질문을 입력해 주세요.")
        if len(stripped) > 500:
            raise ValueError("질문은 500자 이하로 입력해 주세요.")
        return stripped


class ComparisonTarget(BaseModel):
    """질문에서 추출된 수치 비교 대상 값과 단위."""

    raw_text: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)


class RoutedQuery(BaseModel):
    """질문 구조화 및 라우팅 결과.

    원 질문, 검색 문장 목록, 문서번호·절 번호, 비교값·단위를 명확히 구분해 보관한다.
    """

    original_question: str = Field(min_length=1)
    search_queries: list[str] = Field(min_length=1)
    route: RouteType
    doc_id: str | None = None
    doc_ids: list[str] = Field(default_factory=list)
    section_code: str | None = None
    comparison_target: ComparisonTarget | None = None
    comparison_targets: list[ComparisonTarget] = Field(default_factory=list)


class DirectLookupSection(BaseModel):
    """번호 직접 조회로 PostgreSQL에서 가져온 현행 절 원문."""

    model_config = ConfigDict(from_attributes=True)

    section_id: str
    doc_id: str
    version: int
    section_code: str
    section_title: str
    heading_path: str
    content: str
    has_table: bool = False
    security_level: str
    required_read_permission: str


class DirectLookupResult(BaseModel):
    """direct_lookup 경로의 권한·현행 확인 및 원문 조회 결과."""

    outcome: Literal["answered", "permission_denied", "no_evidence"]
    doc_id: str
    section_code: str | None = None
    sections: list[DirectLookupSection] = Field(default_factory=list)
    message: str


class ComparisonResult(BaseModel):
    """threshold_compare 응답의 기준값 비교 결과 (시스템 설계 7.3절)."""

    model_config = ConfigDict(extra="forbid")

    target_value: str
    standard_range: str
    judgment: str


class Citation(BaseModel):
    """검증 대상/완료 인용 절 정보 (시스템 설계 7.3절)."""

    model_config = ConfigDict(extra="forbid")

    section_id: str
    doc_id: str
    section_code: str
    quote: str


class LLMAnswerSchema(BaseModel):
    """Ollama와 OpenAI가 공통으로 따르는 구조화 출력 JSON Schema (시스템 설계 7.3절).

    OpenAI strict 모드에 맞춰 모든 필드가 필수이고 추가 필드를 금지한다.
    `comparison`은 생략하지 않고 `null`로 보낸다.
    """

    model_config = ConfigDict(extra="forbid")

    has_sufficient_evidence: bool
    answer: str
    comparison: ComparisonResult | None
    citations: list[Citation]


class ChatAskResponse(BaseModel):
    """POST /chat/ask 최종 응답 스키마."""

    route: RouteType
    outcome: ChatOutcome
    answer: str | None = None
    comparison: ComparisonResult | None = None
    citations: list[Citation] = Field(default_factory=list)
    message: str = ""
    latency_ms: int = Field(default=0, ge=0)
