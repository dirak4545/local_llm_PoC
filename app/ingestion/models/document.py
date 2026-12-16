"""KOLAS 문서·절·참조 PostgreSQL SQLAlchemy ORM 모델.

시스템 설계서 6.1절 스키마를 따른다:
- documents: 문서 버전 원문 및 메타데이터 (UNIQUE(doc_id, version), 현행판 부분 유니크 인덱스)
- document_sections: 절 단위 원문 및 Qdrant 포인트 매핑 (section_id PK)
- document_references: 절 내부의 타 문서/규격 참조
"""
from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

BIGINT_PK = BigInteger().with_variant(Integer, "sqlite")


class Document(Base):
    """KOLAS 규정 문서의 특정 버전(개정본) 원문과 메타데이터."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("doc_id", "version", name="uq_documents_doc_id_version"),
        Index(
            "uq_documents_current_doc_id",
            "doc_id",
            unique=True,
            postgresql_where=text("is_current = true"),
            sqlite_where=text("is_current = 1"),
        ),
    )

    id: Mapped[int] = mapped_column(BIGINT_PK, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(16), nullable=False)
    iso_clause: Mapped[str | None] = mapped_column(String(32), nullable=True)
    security_level: Mapped[str] = mapped_column(String(20), nullable=False)
    required_read_permission: Mapped[str] = mapped_column(String(60), nullable=False)
    is_current: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    raw_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    effective_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    sections: Mapped[list[DocumentSection]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentSection.section_id",
    )


class DocumentSection(Base):
    """문서 버전을 절(Section) 단위로 분할한 원문 레코드."""

    __tablename__ = "document_sections"
    __table_args__ = (
        Index(
            "ix_document_sections_doc_version_code",
            "doc_id",
            "version",
            "section_code",
        ),
    )

    section_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_pk: Mapped[int] = mapped_column(
        BIGINT_PK,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    section_code: Mapped[str] = mapped_column(String(64), nullable=False)
    section_title: Mapped[str] = mapped_column(String(255), nullable=False)
    heading_path: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    contextualized_content: Mapped[str] = mapped_column(Text, nullable=False)
    has_table: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    qdrant_point_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
        unique=True,
    )

    document: Mapped[Document] = relationship(back_populates="sections")
    references: Mapped[list[DocumentReference]] = relationship(
        back_populates="source_section",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentReference.id",
    )


class DocumentReference(Base):
    """절 본문에 포함된 타 문서 또는 외부 규격 참조."""

    __tablename__ = "document_references"
    __table_args__ = (
        Index("ix_document_references_target", "target_doc_id", "target_section_code"),
    )

    id: Mapped[int] = mapped_column(BIGINT_PK, primary_key=True, autoincrement=True)
    source_section_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("document_sections.section_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_doc_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_section_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_match: Mapped[str] = mapped_column(String(128), nullable=False)

    source_section: Mapped[DocumentSection] = relationship(back_populates="references")
