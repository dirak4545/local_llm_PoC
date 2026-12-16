"""POST /chat/compare 응답 형식 (비교 화면용). 요청은 ChatAskRequest를 함께 쓴다."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.chat.schemas.chat import (
    Citation,
    ComparisonResult,
    DirectLookupSection,
    RouteType,
)

CompareOutcome = Literal["compared", "direct_lookup", "permission_denied", "no_evidence"]
ModelStatus = Literal[
    "answered",
    "no_evidence",
    "quote_mismatch",
    "extractive_fallback",
    "blocked",  # 클라우드 전송 조건 미충족
    "error",
]


class CandidateView(BaseModel):
    """한 번 검색한 후보. 목록 순서가 리랭크 순위다."""

    section_id: str
    doc_id: str
    version: int
    section_code: str
    content: str
    security_level: str
    score: float
    passed: bool  # 임계값을 넘어 모델에 전달됐는지


class ModelResult(BaseModel):
    target: Literal["local", "openai", "openai_upper"]
    model: str
    status: ModelStatus
    message: str
    answer: str | None = None
    comparison: ComparisonResult | None = None
    citations: list[Citation] = Field(default_factory=list)  # 원문 대조를 통과한 것만
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class CompareResponse(BaseModel):
    route: RouteType
    role: str
    outcome: CompareOutcome
    message: str
    retrieval_ms: int = 0  # 검색·리랭크 (첫 요청은 모델 로딩 포함)
    total_ms: int = 0
    candidates: list[CandidateView] = Field(default_factory=list)
    models: list[ModelResult] = Field(default_factory=list)
    sections: list[DirectLookupSection] = Field(default_factory=list)  # 직접 조회 원문
