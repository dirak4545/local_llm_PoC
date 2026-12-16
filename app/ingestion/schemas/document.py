"""문서·절·참조 적재용 Pydantic 스키마 및 결정적 키/해시 유틸리티."""
from __future__ import annotations

import hashlib
import uuid
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DocType = Literal["M", "MP", "MPI", "MPIR", "EXT"]
SecurityLevel = Literal["public", "internal", "confidential"]
SaveStatus = Literal["created", "updated", "unchanged"]


def normalize_newlines(text: str) -> str:
    """Windows(CRLF) 및 구형 Mac(CR) 줄바꿈을 LF(\n)로 통일한다."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def compute_content_hash(raw_markdown: str) -> str:
    """개행 정규화된 Markdown 원문의 SHA-256 해시(64자)를 계산한다."""
    normalized = normalize_newlines(raw_markdown)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_section_id(doc_id: str, version: int, section_code: str) -> str:
    """결정적 절 식별자(`{doc_id}:v{version}:{section_code}`)를 생성한다."""
    return f"{doc_id}:v{version}:{section_code}"


def build_qdrant_point_id(section_id: str) -> uuid.UUID:
    """절 식별자로부터 멱등적인 Qdrant UUID(v5)를 생성한다."""
    return uuid.uuid5(uuid.NAMESPACE_URL, section_id)


class ParsedReferenceInput(BaseModel):
    """절 본문에서 추출된 단일 참조 항목."""

    model_config = ConfigDict(from_attributes=True)

    target_doc_id: str = Field(min_length=1, max_length=64)
    target_section_code: str | None = Field(default=None, max_length=64)
    raw_match: str = Field(min_length=1, max_length=128)

    @field_validator("target_doc_id", "raw_match")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("target_section_code")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ParsedSectionInput(BaseModel):
    """파서가 생성한 절(Section) 단위 입력 스키마."""

    model_config = ConfigDict(from_attributes=True)

    section_code: str = Field(min_length=1, max_length=64)
    section_title: str = Field(min_length=1, max_length=255)
    heading_path: str = Field(min_length=1)
    content: str
    contextualized_content: str | None = None
    has_table: bool = False
    section_id: str | None = Field(default=None, max_length=128)
    qdrant_point_id: uuid.UUID | None = None
    references: list[ParsedReferenceInput] = Field(default_factory=list)

    @field_validator("section_code", "section_title", "heading_path")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("content", "contextualized_content")
    @classmethod
    def _normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_newlines(value)

    @model_validator(mode="after")
    def _fill_contextualized(self) -> ParsedSectionInput:
        if self.contextualized_content is None:
            self.contextualized_content = f"[{self.heading_path}]\n{self.content}"
        return self


class ParsedDocumentInput(BaseModel):
    """파서가 생성한 문서 1개 버전 전체 입력 스키마."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=255)
    doc_type: DocType
    iso_clause: str | None = Field(default=None, max_length=32)
    security_level: SecurityLevel
    required_read_permission: str = Field(min_length=1, max_length=60)
    raw_markdown: str
    content_hash: str | None = Field(default=None, min_length=64, max_length=64)
    effective_date: date | None = None
    sections: list[ParsedSectionInput] = Field(default_factory=list)

    @field_validator("doc_id", "title", "required_read_permission")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("iso_clause")
    @classmethod
    def _strip_iso_clause(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("raw_markdown")
    @classmethod
    def _normalize_markdown(cls, value: str) -> str:
        return normalize_newlines(value)

    @model_validator(mode="after")
    def _finalize_ids_and_hash(self) -> ParsedDocumentInput:
        if self.content_hash is None:
            self.content_hash = compute_content_hash(self.raw_markdown)

        seen_section_ids: set[str] = set()
        for section in self.sections:
            expected_id = build_section_id(
                self.doc_id, self.version, section.section_code
            )
            if section.section_id is None:
                section.section_id = expected_id
            elif section.section_id != expected_id:
                raise ValueError(
                    f"section_id mismatch: got {section.section_id!r}, "
                    f"expected {expected_id!r}"
                )

            if section.section_id in seen_section_ids:
                raise ValueError(f"duplicate section_id in document: {section.section_id}")
            seen_section_ids.add(section.section_id)

            expected_point_id = build_qdrant_point_id(section.section_id)
            if section.qdrant_point_id is None:
                section.qdrant_point_id = expected_point_id
            elif section.qdrant_point_id != expected_point_id:
                raise ValueError(
                    f"qdrant_point_id mismatch for {section.section_id}: "
                    f"got {section.qdrant_point_id}, expected {expected_point_id}"
                )
        return self


class SaveDocumentResult(BaseModel):
    """문서 저장 트랜잭션 완료 결과."""

    document_pk: int
    doc_id: str
    version: int
    status: SaveStatus
    is_current: bool
    demoted_versions: list[int] = Field(default_factory=list)
    section_ids: list[str] = Field(default_factory=list)
    reference_count: int = 0
