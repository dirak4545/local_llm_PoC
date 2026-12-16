"""KOLAS-003 PostgreSQL 원문 저장소 단위 및 통합 테스트.

기본 실행 시 인메모리 SQLite로 빠르게 검증하며,
`TEST_DATABASE_URL` 환경변수를 주면 실제 PostgreSQL 엔진에서도 동일 테스트 전체를 실행한다.
"""
from __future__ import annotations

import os
import unittest
import uuid
from datetime import date
from unittest.mock import patch

from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base
from app.ingestion.models import Document, DocumentReference, DocumentSection
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from app.ingestion.schemas import (
    ParsedDocumentInput,
    ParsedReferenceInput,
    ParsedSectionInput,
    build_qdrant_point_id,
    build_section_id,
)


def _make_public_doc(
    version: int,
    *,
    upper_limit: str = "10 μm",
    use_crlf: bool = False,
) -> ParsedDocumentInput:
    newline = "\r\n" if use_crlf else "\n"
    sec_4_2 = (
        f"인정범위: 0.3 ~ {upper_limit}{newline}"
        "세부 절차는 MP-7.1-01 3.1절 및 ISO/IEC 17025를 따른다."
    )
    sec_table = (
        "| 항목 | 기준값 |" + newline +
        "|---|---|" + newline +
        f"| 상한 | {upper_limit} |"
    )
    raw = f"# MPIR-7.1-01-03 접수 기준표 (v{version}){newline}{newline}## 4.2 허용 범위{newline}{sec_4_2}{newline}{newline}## 5.1 기준표{newline}{sec_table}"
    return ParsedDocumentInput(
        doc_id="MPIR-7.1-01-03",
        version=version,
        title="접수 기준표",
        doc_type="MPIR",
        iso_clause="7.1",
        security_level="public",
        required_read_permission="doc:read:public",
        raw_markdown=raw,
        effective_date=date(2026, 1, version),
        sections=[
            ParsedSectionInput(
                section_code="4.2",
                section_title="허용 범위",
                heading_path="MPIR-7.1-01-03 > 4. 기준 > 4.2 허용 범위",
                content=sec_4_2,
                has_table=False,
                references=[
                    ParsedReferenceInput(
                        target_doc_id="MP-7.1-01",
                        target_section_code="3.1",
                        raw_match="MP-7.1-01 3.1절",
                    ),
                    ParsedReferenceInput(
                        target_doc_id="ISO/IEC 17025",
                        target_section_code=None,
                        raw_match="ISO/IEC 17025",
                    ),
                ],
            ),
            ParsedSectionInput(
                section_code="5.1",
                section_title="기준표",
                heading_path="MPIR-7.1-01-03 > 5. 요약 > 5.1 기준표",
                content=sec_table,
                has_table=True,
                references=[],
            ),
        ],
    )


def _make_internal_doc(version: int = 1) -> ParsedDocumentInput:
    content = "내부 장비 점검은 월 1회 실시하고 M-00 6.4절에 따라 기록한다."
    return ParsedDocumentInput(
        doc_id="MP-6.4-01",
        version=version,
        title="장비 점검 절차서",
        doc_type="MP",
        iso_clause="6.4",
        security_level="internal",
        required_read_permission="doc:read:internal",
        raw_markdown=f"# MP-6.4-01 장비 점검 절차서\n\n## 4.2 점검 주기\n{content}",
        effective_date=date(2026, 2, 1),
        sections=[
            ParsedSectionInput(
                section_code="4.2",
                section_title="점검 주기",
                heading_path="MP-6.4-01 > 4. 점검 > 4.2 점검 주기",
                content=content,
                has_table=False,
                references=[
                    ParsedReferenceInput(
                        target_doc_id="M-00",
                        target_section_code="6.4",
                        raw_match="M-00 6.4절",
                    )
                ],
            )
        ],
    )


class TestDocumentRepository(unittest.TestCase):
    def setUp(self) -> None:
        db_url = os.getenv("TEST_DATABASE_URL", "sqlite+pysqlite:///:memory:")
        self.engine = create_engine(db_url)
        if self.engine.dialect.name == "sqlite":
            @event.listens_for(self.engine, "connect")
            def _enable_fk_and_tx(dbapi_connection, _connection_record) -> None:
                # pysqlite에서 SAVEPOINT와 외부 트랜잭션 롤백이 PostgreSQL과 동일하게 동작하도록 설정
                dbapi_connection.isolation_level = None
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

            @event.listens_for(self.engine, "begin")
            def _do_begin(conn) -> None:
                conn.exec_driver_sql("BEGIN")

        Base.metadata.drop_all(self.engine)
        create_ingestion_tables(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False)
        self.repo = DocumentRepository()

    def tearDown(self) -> None:
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def _new_session(self) -> Session:
        return self.SessionLocal()

    def test_save_document_persists_document_sections_and_references(self) -> None:
        doc_in = _make_public_doc(version=1, upper_limit="20 μm", use_crlf=True)
        with self._new_session() as session:
            result = self.repo.save_document(session, doc_in)

        self.assertEqual(result.status, "created")
        self.assertTrue(result.is_current)
        self.assertEqual(result.demoted_versions, [])
        self.assertEqual(
            result.section_ids,
            ["MPIR-7.1-01-03:v1:4.2", "MPIR-7.1-01-03:v1:5.1"],
        )
        self.assertEqual(result.reference_count, 2)

        with self._new_session() as session:
            saved = self.repo.get_document(session, "MPIR-7.1-01-03", 1)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertNotIn("\r", saved.raw_markdown)
            self.assertEqual(len(saved.content_hash), 64)

            sec = self.repo.get_section(session, "MPIR-7.1-01-03:v1:4.2")
            self.assertIsNotNone(sec)
            assert sec is not None
            self.assertNotIn("\r", sec.content)
            self.assertEqual(
                sec.qdrant_point_id,
                uuid.uuid5(uuid.NAMESPACE_URL, "MPIR-7.1-01-03:v1:4.2"),
            )
            self.assertTrue(
                sec.contextualized_content.startswith(
                    "[MPIR-7.1-01-03 > 4. 기준 > 4.2 허용 범위]\n"
                )
            )

            refs = self.repo.list_references_by_section(session, sec.section_id)
            self.assertEqual(len(refs), 2)
            self.assertEqual(refs[0].target_doc_id, "MP-7.1-01")
            self.assertEqual(refs[0].target_section_code, "3.1")
            self.assertEqual(refs[1].target_doc_id, "ISO/IEC 17025")
            self.assertIsNone(refs[1].target_section_code)

    def test_single_transaction_rollback_restores_previous_state_on_error(self) -> None:
        with self._new_session() as session:
            self.repo.save_document(session, _make_public_doc(version=1, upper_limit="20 μm"))

        with self._new_session() as session:
            with patch.object(
                DocumentRepository,
                "_insert_sections_and_references",
                side_effect=RuntimeError("simulated mid-transaction failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated mid-transaction failure"):
                    self.repo.save_document(
                        session,
                        _make_public_doc(version=2, upper_limit="10 μm"),
                    )

        with self._new_session() as session:
            docs = self.repo.list_documents(session, "MPIR-7.1-01-03")
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].version, 1)
            self.assertTrue(docs[0].is_current)

            sec_count = session.scalar(select(func.count(DocumentSection.section_id)))
            ref_count = session.scalar(select(func.count(DocumentReference.id)))
            self.assertEqual(sec_count, 2)
            self.assertEqual(ref_count, 2)

    def test_reingest_same_version_is_idempotent_across_crlf_and_lf(self) -> None:
        with self._new_session() as session:
            first = self.repo.save_document(
                session, _make_public_doc(version=1, upper_limit="20 μm", use_crlf=True)
            )
            second = self.repo.save_document(
                session, _make_public_doc(version=1, upper_limit="20 μm", use_crlf=False)
            )

        self.assertEqual(first.status, "created")
        self.assertEqual(second.status, "unchanged")
        self.assertEqual(first.document_pk, second.document_pk)
        self.assertEqual(second.section_ids, first.section_ids)
        self.assertEqual(second.reference_count, 2)

        with self._new_session() as session:
            self.assertEqual(session.scalar(select(func.count(Document.id))), 1)
            self.assertEqual(session.scalar(select(func.count(DocumentSection.section_id))), 2)
            self.assertEqual(session.scalar(select(func.count(DocumentReference.id))), 2)

    def test_reingest_same_version_with_modified_content_updates_without_duplicates(self) -> None:
        with self._new_session() as session:
            first = self.repo.save_document(
                session, _make_public_doc(version=1, upper_limit="20 μm")
            )
            updated = self.repo.save_document(
                session, _make_public_doc(version=1, upper_limit="18 μm")
            )

        self.assertEqual(updated.status, "updated")
        self.assertEqual(updated.document_pk, first.document_pk)
        self.assertTrue(updated.is_current)

        with self._new_session() as session:
            self.assertEqual(session.scalar(select(func.count(Document.id))), 1)
            self.assertEqual(session.scalar(select(func.count(DocumentSection.section_id))), 2)
            self.assertEqual(session.scalar(select(func.count(DocumentReference.id))), 2)
            sec = self.repo.get_section(session, "MPIR-7.1-01-03:v1:4.2")
            assert sec is not None
            self.assertIn("18 μm", sec.content)

    def test_version_order_v1_then_v2_preserves_both_and_sets_v2_current(self) -> None:
        with self._new_session() as session:
            r1 = self.repo.save_document(session, _make_public_doc(version=1, upper_limit="20 μm"))
            r2 = self.repo.save_document(session, _make_public_doc(version=2, upper_limit="10 μm"))

        self.assertTrue(r1.is_current)
        self.assertTrue(r2.is_current)
        self.assertEqual(r2.demoted_versions, [1])

        with self._new_session() as session:
            docs = self.repo.list_documents(session, "MPIR-7.1-01-03")
            self.assertEqual([(d.version, d.is_current) for d in docs], [(1, False), (2, True)])

            v1_sec = self.repo.get_section(session, "MPIR-7.1-01-03:v1:4.2")
            v2_sec = self.repo.get_section(session, "MPIR-7.1-01-03:v2:4.2")
            assert v1_sec is not None and v2_sec is not None
            self.assertIn("20 μm", v1_sec.content)
            self.assertIn("10 μm", v2_sec.content)

    def test_version_order_v2_then_v1_keeps_v2_as_sole_current(self) -> None:
        with self._new_session() as session:
            r2 = self.repo.save_document(session, _make_public_doc(version=2, upper_limit="10 μm"))
            r1 = self.repo.save_document(session, _make_public_doc(version=1, upper_limit="20 μm"))

        self.assertTrue(r2.is_current)
        self.assertFalse(r1.is_current)
        self.assertEqual(r1.demoted_versions, [])

        with self._new_session() as session:
            docs = self.repo.list_documents(session, "MPIR-7.1-01-03")
            self.assertEqual([(d.version, d.is_current) for d in docs], [(1, False), (2, True)])

            current = self.repo.get_current_document(session, "MPIR-7.1-01-03")
            assert current is not None
            self.assertEqual(current.version, 2)

    def test_out_of_order_multiple_versions_and_reingests_keep_single_current(self) -> None:
        sequence = [
            (2, "10 μm", 2),
            (1, "20 μm", 2),
            (3, "8 μm", 3),
            (1, "20 μm", 3),
            (2, "12 μm", 3),
        ]
        with self._new_session() as session:
            for version, limit, expected_current in sequence:
                self.repo.save_document(
                    session, _make_public_doc(version=version, upper_limit=limit)
                )
                docs = self.repo.list_documents(session, "MPIR-7.1-01-03")
                current_docs = [d for d in docs if d.is_current]
                self.assertEqual(len(current_docs), 1)
                self.assertEqual(current_docs[0].version, expected_current)

            all_docs = self.repo.list_documents(session, "MPIR-7.1-01-03")
            self.assertEqual(
                [(d.version, d.is_current) for d in all_docs],
                [(1, False), (2, False), (3, True)],
            )

    def test_partial_unique_index_blocks_two_current_rows_at_db_level(self) -> None:
        with self._new_session() as session:
            session.add(
                Document(
                    doc_id="MP-9.9-01",
                    version=1,
                    title="테스트",
                    doc_type="MP",
                    iso_clause="9.9",
                    security_level="internal",
                    required_read_permission="doc:read:internal",
                    is_current=True,
                    raw_markdown="# v1",
                    content_hash="a" * 64,
                )
            )
            session.flush()
            session.add(
                Document(
                    doc_id="MP-9.9-01",
                    version=2,
                    title="테스트",
                    doc_type="MP",
                    iso_clause="9.9",
                    security_level="internal",
                    required_read_permission="doc:read:internal",
                    is_current=True,
                    raw_markdown="# v2",
                    content_hash="b" * 64,
                )
            )
            with self.assertRaises(IntegrityError):
                session.flush()
            session.rollback()

    def test_lookup_helpers_respect_current_version_permissions_and_order(self) -> None:
        with self._new_session() as session:
            self.repo.save_document(session, _make_public_doc(version=1, upper_limit="20 μm"))
            self.repo.save_document(session, _make_public_doc(version=2, upper_limit="10 μm"))
            self.repo.save_document(session, _make_internal_doc(version=1))

            # 같은 절 번호(4.2)를 가진 공개·내부 문서를 직위별 권한으로 구분 조회
            pub_for_guest = self.repo.get_current_section(
                session,
                "MPIR-7.1-01-03",
                "4.2",
                allowed_permissions=["doc:read:public"],
            )
            self.assertIsNotNone(pub_for_guest)
            assert pub_for_guest is not None
            self.assertEqual(pub_for_guest.section_id, "MPIR-7.1-01-03:v2:4.2")
            self.assertIn("10 μm", pub_for_guest.content)

            internal_for_guest = self.repo.get_current_section(
                session,
                "MP-6.4-01",
                "4.2",
                allowed_permissions=["doc:read:public"],
            )
            self.assertIsNone(internal_for_guest)

            internal_for_tester = self.repo.get_current_section(
                session,
                "MP-6.4-01",
                "4.2",
                allowed_permissions=["doc:read:public", "doc:read:internal"],
            )
            self.assertIsNotNone(internal_for_tester)
            assert internal_for_tester is not None
            self.assertEqual(internal_for_tester.section_id, "MP-6.4-01:v1:4.2")

            # 요청한 section_id 순서 유지 확인
            requested = [
                "MP-6.4-01:v1:4.2",
                "MPIR-7.1-01-03:v2:5.1",
                "NON-EXISTENT:v1:1.0",
                "MPIR-7.1-01-03:v2:4.2",
            ]
            ordered = self.repo.get_sections_by_ids(session, requested)
            self.assertEqual(
                [s.section_id for s in ordered],
                [
                    "MP-6.4-01:v1:4.2",
                    "MPIR-7.1-01-03:v2:5.1",
                    "MPIR-7.1-01-03:v2:4.2",
                ],
            )

            all_pairs = self.repo.list_sections_with_document(session, current_only=False)
            current_pairs = self.repo.list_sections_with_document(session, current_only=True)
            self.assertEqual(len(all_pairs), 5)
            self.assertEqual(len(current_pairs), 3)

            refs_to_m00 = self.repo.list_references_to_doc(session, "M-00", current_only=True)
            self.assertEqual(len(refs_to_m00), 1)
            self.assertEqual(refs_to_m00[0].source_section_id, "MP-6.4-01:v1:4.2")

    def test_commit_false_rolls_back_with_outer_transaction(self) -> None:
        with self._new_session() as session:
            with self.assertRaises(RuntimeError):
                with session.begin():
                    self.repo.save_document(
                        session,
                        _make_public_doc(version=1, upper_limit="20 μm"),
                        commit=False,
                    )
                    raise RuntimeError("abort outer transaction")

        with self._new_session() as session:
            self.assertEqual(session.scalar(select(func.count(Document.id))), 0)
            self.assertEqual(session.scalar(select(func.count(DocumentSection.section_id))), 0)

    def test_deterministic_helpers(self) -> None:
        sid = build_section_id("MP-6.4-01", 3, "4.2#1")
        self.assertEqual(sid, "MP-6.4-01:v3:4.2#1")
        self.assertEqual(
            build_qdrant_point_id(sid),
            build_qdrant_point_id("MP-6.4-01:v3:4.2#1"),
        )


if __name__ == "__main__":
    unittest.main()
