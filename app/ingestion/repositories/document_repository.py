"""KOLAS 문서·절·참조 PostgreSQL 저장소(Repository) 레이어.

핵심 불변식:
1. 문서·절·참조는 하나의 트랜잭션으로 원자적 저장(실패 시 전체 롤백).
2. 동일 `(doc_id, version)` 재적재 시 중복 없이 멱등 처리하며 구판·현행판을 모두 보존.
3. 적재 파일 순서(v1→v2 또는 v2→v1)와 무관하게 `doc_id`당 최고 버전 1건만 `is_current=True`.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from sqlalchemy import Engine, delete, func, or_, select
from sqlalchemy.orm import Session

from app.core.database import Base
from app.ingestion.models.document import Document, DocumentReference, DocumentSection
from app.ingestion.schemas.document import (
    ParsedDocumentInput,
    SaveDocumentResult,
    SaveStatus,
)


def create_ingestion_tables(bind: Engine) -> None:
    """문서·절·참조 테이블과 인덱스를 생성한다 (이미 있으면 유지)."""
    Base.metadata.create_all(
        bind=bind,
        tables=[
            Document.__table__,
            DocumentSection.__table__,
            DocumentReference.__table__,
        ],
    )


class DocumentRepository:
    """PostgreSQL 문서·절·참조 읽기/쓰기 저장소."""

    def save_document(
        self,
        session: Session,
        payload: ParsedDocumentInput | object,
        *,
        commit: bool = True,
    ) -> SaveDocumentResult:
        """문서 1개 버전과 하위 절·참조를 단일 트랜잭션으로 저장한다.

        - `commit=True` (기본값): 저장 성공 시 commit, 실패 시 전체 rollback.
        - `commit=False`: 호출자가 바깥 트랜잭션을 제어할 때 SAVEPOINT로 원자성 보장.
        """
        doc_in = (
            payload
            if isinstance(payload, ParsedDocumentInput)
            else ParsedDocumentInput.model_validate(payload)
        )

        if commit:
            try:
                result = self._save_document_in_tx(session, doc_in)
                session.commit()
                return result
            except Exception:
                session.rollback()
                raise

        with session.begin_nested():
            return self._save_document_in_tx(session, doc_in)

    def _save_document_in_tx(
        self,
        session: Session,
        doc_in: ParsedDocumentInput,
    ) -> SaveDocumentResult:
        stmt = (
            select(Document)
            .where(Document.doc_id == doc_in.doc_id)
            .order_by(Document.version.asc())
        )
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            stmt = stmt.with_for_update()

        existing_docs = list(session.scalars(stmt).all())
        existing_same_version = next(
            (doc for doc in existing_docs if doc.version == doc_in.version),
            None,
        )

        max_version = max(
            [doc.version for doc in existing_docs] + [doc_in.version],
        )
        should_be_current = doc_in.version == max_version

        # 부분 유니크 인덱스(UNIQUE(doc_id) WHERE is_current = true) 충돌을 막기 위해
        # 새 현행판을 삽입/승격하기 전에 반드시 구판의 is_current=False를 먼저 flush한다.
        demoted_versions: list[int] = []
        for existing in existing_docs:
            if existing.is_current and existing.version != max_version:
                existing.is_current = False
                demoted_versions.append(existing.version)
        if demoted_versions:
            session.flush()

        status: SaveStatus
        if existing_same_version is not None:
            same_content = existing_same_version.content_hash == doc_in.content_hash
            same_metadata = (
                existing_same_version.title == doc_in.title
                and existing_same_version.doc_type == doc_in.doc_type
                and existing_same_version.iso_clause == doc_in.iso_clause
                and existing_same_version.security_level == doc_in.security_level
                and existing_same_version.required_read_permission
                == doc_in.required_read_permission
                and existing_same_version.effective_date == doc_in.effective_date
            )

            if same_content and same_metadata:
                if existing_same_version.is_current != should_be_current:
                    existing_same_version.is_current = should_be_current
                    session.flush()
                self._ensure_highest_version_is_current(existing_docs, max_version, session)

                section_ids = list(
                    session.scalars(
                        select(DocumentSection.section_id)
                        .where(DocumentSection.document_pk == existing_same_version.id)
                        .order_by(DocumentSection.section_id.asc())
                    ).all()
                )
                ref_count = int(
                    session.scalar(
                        select(func.count(DocumentReference.id))
                        .join(
                            DocumentSection,
                            DocumentReference.source_section_id
                            == DocumentSection.section_id,
                        )
                        .where(DocumentSection.document_pk == existing_same_version.id)
                    )
                    or 0
                )
                return SaveDocumentResult(
                    document_pk=existing_same_version.id,
                    doc_id=existing_same_version.doc_id,
                    version=existing_same_version.version,
                    status="unchanged",
                    is_current=existing_same_version.is_current,
                    demoted_versions=demoted_versions,
                    section_ids=section_ids,
                    reference_count=ref_count,
                )

            # 동일 (doc_id, version)의 원문이나 메타데이터가 바뀐 재적재:
            # 문서 행을 갱신하고 하위 절·참조를 원자적으로 교체한다.
            existing_same_version.title = doc_in.title
            existing_same_version.doc_type = doc_in.doc_type
            existing_same_version.iso_clause = doc_in.iso_clause
            existing_same_version.security_level = doc_in.security_level
            existing_same_version.required_read_permission = (
                doc_in.required_read_permission
            )
            existing_same_version.is_current = should_be_current
            existing_same_version.raw_markdown = doc_in.raw_markdown
            existing_same_version.content_hash = doc_in.content_hash or ""
            existing_same_version.effective_date = doc_in.effective_date
            session.flush()

            old_section_ids = list(
                session.scalars(
                    select(DocumentSection.section_id).where(
                        DocumentSection.document_pk == existing_same_version.id
                    )
                ).all()
            )
            if old_section_ids:
                session.execute(
                    delete(DocumentReference).where(
                        DocumentReference.source_section_id.in_(old_section_ids)
                    )
                )
                session.execute(
                    delete(DocumentSection).where(
                        DocumentSection.document_pk == existing_same_version.id
                    )
                )
                session.flush()

            doc_row = existing_same_version
            status = "updated"
        else:
            doc_row = Document(
                doc_id=doc_in.doc_id,
                version=doc_in.version,
                title=doc_in.title,
                doc_type=doc_in.doc_type,
                iso_clause=doc_in.iso_clause,
                security_level=doc_in.security_level,
                required_read_permission=doc_in.required_read_permission,
                is_current=should_be_current,
                raw_markdown=doc_in.raw_markdown,
                content_hash=doc_in.content_hash or "",
                effective_date=doc_in.effective_date,
            )
            session.add(doc_row)
            session.flush()
            status = "created"

        section_ids, ref_count = self._insert_sections_and_references(
            session,
            doc_row=doc_row,
            doc_in=doc_in,
        )
        self._ensure_highest_version_is_current(existing_docs, max_version, session)

        return SaveDocumentResult(
            document_pk=doc_row.id,
            doc_id=doc_row.doc_id,
            version=doc_row.version,
            status=status,
            is_current=doc_row.is_current,
            demoted_versions=demoted_versions,
            section_ids=section_ids,
            reference_count=ref_count,
        )

    @staticmethod
    def _ensure_highest_version_is_current(
        existing_docs: list[Document],
        max_version: int,
        session: Session,
    ) -> None:
        """구판이 나중에 적재되더라도 최고 버전 행이 반드시 현행본으로 유지되도록 보정한다."""
        for existing in existing_docs:
            if existing.version == max_version and not existing.is_current:
                existing.is_current = True
                session.flush()

    @staticmethod
    def _insert_sections_and_references(
        session: Session,
        *,
        doc_row: Document,
        doc_in: ParsedDocumentInput,
    ) -> tuple[list[str], int]:
        section_rows: list[DocumentSection] = []
        reference_rows: list[DocumentReference] = []

        for section in doc_in.sections:
            assert section.section_id is not None
            assert section.qdrant_point_id is not None
            assert section.contextualized_content is not None

            section_rows.append(
                DocumentSection(
                    section_id=section.section_id,
                    document_pk=doc_row.id,
                    doc_id=doc_in.doc_id,
                    version=doc_in.version,
                    section_code=section.section_code,
                    section_title=section.section_title,
                    heading_path=section.heading_path,
                    content=section.content,
                    contextualized_content=section.contextualized_content,
                    has_table=section.has_table,
                    qdrant_point_id=section.qdrant_point_id,
                )
            )
            for ref in section.references:
                reference_rows.append(
                    DocumentReference(
                        source_section_id=section.section_id,
                        target_doc_id=ref.target_doc_id,
                        target_section_code=ref.target_section_code,
                        raw_match=ref.raw_match,
                    )
                )

        if section_rows:
            session.add_all(section_rows)
            session.flush()
        if reference_rows:
            session.add_all(reference_rows)
            session.flush()

        return [row.section_id for row in section_rows], len(reference_rows)

    def get_document(
        self,
        session: Session,
        doc_id: str,
        version: int,
    ) -> Document | None:
        return session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.version == version,
            )
        )

    def get_current_document(
        self,
        session: Session,
        doc_id: str,
    ) -> Document | None:
        return session.scalar(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.is_current.is_(True),
            )
        )

    def list_documents(
        self,
        session: Session,
        doc_id: str | None = None,
        *,
        current_only: bool = False,
    ) -> list[Document]:
        stmt = select(Document)
        if doc_id is not None:
            stmt = stmt.where(Document.doc_id == doc_id)
        if current_only:
            stmt = stmt.where(Document.is_current.is_(True))
        stmt = stmt.order_by(Document.doc_id.asc(), Document.version.asc())
        return list(session.scalars(stmt).all())

    def get_section(
        self,
        session: Session,
        section_id: str,
    ) -> DocumentSection | None:
        return session.get(DocumentSection, section_id)

    def get_sections_by_ids(
        self,
        session: Session,
        section_ids: Sequence[str],
    ) -> list[DocumentSection]:
        """요청한 `section_ids` 순서를 보존해 절 원문을 조회한다."""
        if not section_ids:
            return []
        rows = session.scalars(
            select(DocumentSection).where(DocumentSection.section_id.in_(section_ids))
        ).all()
        by_id = {row.section_id: row for row in rows}
        return [by_id[sid] for sid in section_ids if sid in by_id]

    def get_searchable_sections(
        self,
        session: Session,
        section_ids: Sequence[str],
        *,
        allowed_permissions: Iterable[str],
    ) -> list[tuple[DocumentSection, Document]]:
        """검색 후보 중 현행본이면서 열람 가능한 절만 `section_ids` 순서로 조회한다."""
        permissions = list(allowed_permissions)
        if not section_ids or not permissions:
            return []
        rows = session.execute(
            select(DocumentSection, Document)
            .join(Document, DocumentSection.document_pk == Document.id)
            .where(
                DocumentSection.section_id.in_(section_ids),
                Document.is_current.is_(True),
                Document.required_read_permission.in_(permissions),
            )
        )
        by_id = {section.section_id: (section, document) for section, document in rows}
        return [by_id[sid] for sid in section_ids if sid in by_id]

    def get_current_section(
        self,
        session: Session,
        doc_id: str,
        section_code: str,
        *,
        allowed_permissions: Iterable[str] | None = None,
    ) -> DocumentSection | None:
        """현행본 문서의 특정 절을 (선택적 열람 권한과 함께) 직접 조회한다."""
        stmt = (
            select(DocumentSection)
            .join(Document, DocumentSection.document_pk == Document.id)
            .where(
                Document.doc_id == doc_id,
                Document.is_current.is_(True),
                DocumentSection.section_code == section_code,
            )
        )
        if allowed_permissions is not None:
            perms = list(allowed_permissions)
            if not perms:
                return None
            stmt = stmt.where(Document.required_read_permission.in_(perms))
        return session.scalar(stmt)

    def get_current_sections_by_code(
        self,
        session: Session,
        doc_id: str,
        section_code: str,
        *,
        allowed_permissions: Iterable[str] | None = None,
    ) -> list[DocumentSection]:
        """현행본 문서의 특정 절(1,500자 초과로 분할된 `#1`, `#2` 조각 포함)을 순서대로 조회한다."""
        if "#" in section_code:
            code_cond = DocumentSection.section_code == section_code
        else:
            code_cond = or_(
                DocumentSection.section_code == section_code,
                DocumentSection.section_code.like(f"{section_code}#%"),
            )

        stmt = (
            select(DocumentSection)
            .join(Document, DocumentSection.document_pk == Document.id)
            .where(
                Document.doc_id == doc_id,
                Document.is_current.is_(True),
                code_cond,
            )
        )
        if allowed_permissions is not None:
            perms = list(allowed_permissions)
            if not perms:
                return []
            stmt = stmt.where(Document.required_read_permission.in_(perms))

        sections = list(session.scalars(stmt).all())

        def _sort_key(sec: DocumentSection) -> tuple[int, int, str]:
            if sec.section_code == section_code:
                return (0, 0, sec.section_code)
            _, _, suffix = sec.section_code.partition("#")
            if suffix.isdigit():
                return (1, int(suffix), sec.section_code)
            return (2, 0, sec.section_code)

        sections.sort(key=_sort_key)
        return sections

    def list_current_sections_by_doc(
        self,
        session: Session,
        doc_id: str,
        *,
        allowed_permissions: Iterable[str] | None = None,
    ) -> list[DocumentSection]:
        """현행본 문서의 모든 절을 (선택적 열람 권한과 함께) 조회한다."""
        stmt = (
            select(DocumentSection)
            .join(Document, DocumentSection.document_pk == Document.id)
            .where(
                Document.doc_id == doc_id,
                Document.is_current.is_(True),
            )
            .order_by(DocumentSection.section_id.asc())
        )
        if allowed_permissions is not None:
            perms = list(allowed_permissions)
            if not perms:
                return []
            stmt = stmt.where(Document.required_read_permission.in_(perms))
        return list(session.scalars(stmt).all())

    def list_sections_with_document(
        self,
        session: Session,
        *,
        current_only: bool = False,
    ) -> list[tuple[DocumentSection, Document]]:
        """Qdrant 재구축(`--rebuild-qdrant`) 등을 위해 절과 부모 문서 메타데이터를 함께 조회한다."""
        stmt = (
            select(DocumentSection, Document)
            .join(Document, DocumentSection.document_pk == Document.id)
            .order_by(
                Document.doc_id.asc(),
                Document.version.asc(),
                DocumentSection.section_id.asc(),
            )
        )
        if current_only:
            stmt = stmt.where(Document.is_current.is_(True))
        return [(section, doc) for section, doc in session.execute(stmt).all()]

    def list_references_by_section(
        self,
        session: Session,
        source_section_id: str,
    ) -> list[DocumentReference]:
        return list(
            session.scalars(
                select(DocumentReference)
                .where(DocumentReference.source_section_id == source_section_id)
                .order_by(DocumentReference.id.asc())
            ).all()
        )

    def list_references_to_doc(
        self,
        session: Session,
        target_doc_id: str,
        *,
        current_only: bool = True,
    ) -> list[DocumentReference]:
        stmt = (
            select(DocumentReference)
            .join(
                DocumentSection,
                DocumentReference.source_section_id == DocumentSection.section_id,
            )
            .join(Document, DocumentSection.document_pk == Document.id)
            .where(DocumentReference.target_doc_id == target_doc_id)
            .order_by(DocumentReference.id.asc())
        )
        if current_only:
            stmt = stmt.where(Document.is_current.is_(True))
        return list(session.scalars(stmt).all())
