"""KOLAS-006 질문 라우팅·열람 권한 필터·번호 직접 조회 통합 테스트."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from pydantic import ValidationError
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.chat.permission_filter import (
    InvalidRoleError,
    build_qdrant_permission_filter,
    can_read_permission,
    get_action_permissions,
    get_read_permissions,
    resolve_role,
)
from app.chat.schemas import ChatAskRequest
from app.chat.services.query_router import execute_direct_lookup, route_question
from app.core.database import Base
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.vector_store import (
    COLLECTION,
    SectionRecord,
    ensure_collection,
    index_sections,
)
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from app.ingestion.services.markdown_parser import parse_markdown, parse_markdown_file

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "kolas"
DOCUMENTS_DIR = FIXTURE_DIR / "documents"
QUESTIONS_PATH = FIXTURE_DIR / "questions.json"


class _DummyEmbedder:
    def encode(self, texts: list[str]) -> list[Embedding]:
        return [
            Embedding(
                dense=[0.1] * DENSE_SIZE,
                sparse_indices=[1, 2],
                sparse_values=[1.0, 0.5],
            )
            for _ in texts
        ]


class TestQueryRouter(unittest.TestCase):
    def test_all_kolas_fixture_questions_route_as_expected(self) -> None:
        cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case_id=case["case_id"]):
                routed = route_question(case["question"])
                self.assertEqual(routed.route, case["route"])
                self.assertEqual(routed.original_question, case["question"].strip())
                self.assertEqual(routed.search_queries[0], case["question"].strip())

    def test_distinguishes_original_search_doc_section_and_comparison(self) -> None:
        routed = route_question("  MPIR-7.1-01-03 4.2절 원문을 보여줘.  ")
        self.assertEqual(routed.original_question, "MPIR-7.1-01-03 4.2절 원문을 보여줘.")
        self.assertEqual(routed.route, "direct_lookup")
        self.assertEqual(routed.doc_id, "MPIR-7.1-01-03")
        self.assertEqual(routed.section_code, "4.2")
        self.assertIsNone(routed.comparison_target)

        threshold = route_question(
            "코팅 두께가 15 μm인 모의 코팅편은 지금 접수 범위에 들어가나요?"
        )
        self.assertEqual(threshold.route, "threshold_compare")
        self.assertIsNone(threshold.doc_id)
        self.assertIsNone(threshold.section_code)
        self.assertIsNotNone(threshold.comparison_target)
        assert threshold.comparison_target is not None
        self.assertEqual(threshold.comparison_target.raw_text, "15 μm")
        self.assertEqual(threshold.comparison_target.value, 15.0)
        self.assertEqual(threshold.comparison_target.unit, "μm")

        humidity = route_question("습도 72%인데?")
        self.assertEqual(humidity.route, "threshold_compare")
        assert humidity.comparison_target is not None
        self.assertEqual(humidity.comparison_target.value, 72.0)
        self.assertEqual(humidity.comparison_target.unit, "%")

        mixed = route_question("MPIR-7.1-01-03 4.2절 기준으로 15 µm 접수 가능해?")
        self.assertEqual(mixed.route, "threshold_compare")
        self.assertEqual(mixed.doc_id, "MPIR-7.1-01-03")
        self.assertEqual(mixed.section_code, "4.2")
        assert mixed.comparison_target is not None
        self.assertEqual(mixed.comparison_target.value, 15.0)
        self.assertEqual(mixed.comparison_target.unit, "μm")

    def test_kolas_accreditation_document_number(self) -> None:
        for question in ["MP-K-01 6.10절 보여줘.", "mp-k-01의 6.10절 원문"]:
            with self.subTest(question=question):
                routed = route_question(question)
                self.assertEqual(
                    (routed.route, routed.doc_id, routed.section_code),
                    ("direct_lookup", "MP-K-01", "6.10"),
                )

    def test_avoids_false_positive_threshold_on_years_dates_and_non_comparison_counts(
        self,
    ) -> None:
        for question in [
            "2026년 개정된 장비 점검 규정은 무엇인가요?",
            "2026-01-15 시행 문서에서 보관 기간은 몇 년인가요?",
            "월 1회 점검은 어떤 절차서에 나와 있나요?",
        ]:
            with self.subTest(question=question):
                routed = route_question(question)
                self.assertEqual(routed.route, "reg_qa")
                self.assertIsNone(routed.comparison_target)

    def test_preserves_original_question_first_when_extra_queries_added(self) -> None:
        routed = route_question(
            "장비 점검 기록 항목은?",
            extra_search_queries=[
                "장비 점검 기록 항목은?",
                "모의 측정기 점검 장비 대장 기록",
                "   ",
            ],
        )
        self.assertEqual(
            routed.search_queries,
            ["장비 점검 기록 항목은?", "모의 측정기 점검 장비 대장 기록"],
        )

    def test_rejects_blank_and_overlong_questions(self) -> None:
        with self.assertRaises(ValidationError):
            ChatAskRequest(question="   \n\t ")
        with self.assertRaises(ValidationError):
            route_question("   ")
        with self.assertRaises(ValidationError):
            ChatAskRequest(question="가" * 501)


class TestPermissionFilterAndDirectLookup(unittest.TestCase):
    def setUp(self) -> None:
        db_url = os.getenv("TEST_DATABASE_URL", "sqlite+pysqlite:///:memory:")
        self.engine = create_engine(db_url)
        if self.engine.dialect.name == "sqlite":
            @event.listens_for(self.engine, "connect")
            def _enable_fk(dbapi_connection, _connection_record) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        Base.metadata.drop_all(self.engine)
        create_ingestion_tables(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False)
        self.repo = DocumentRepository()

        with self.SessionLocal() as session:
            for path in sorted(DOCUMENTS_DIR.glob("*.md")):
                self.repo.save_document(session, parse_markdown_file(path))

    def tearDown(self) -> None:
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def test_role_permissions_and_fail_closed_validation(self) -> None:
        self.assertEqual(get_read_permissions("guest"), ("doc:read:public",))
        self.assertEqual(
            get_read_permissions("tester"),
            ("doc:read:public", "doc:read:internal"),
        )
        self.assertEqual(get_action_permissions("guest"), ())
        self.assertIn("report:approve:tech", get_action_permissions("tech_manager_sub"))
        self.assertTrue(can_read_permission("tester", "doc:read:internal"))
        self.assertFalse(can_read_permission("guest", "doc:read:internal"))
        self.assertEqual(resolve_role(None, default="guest"), "guest")
        self.assertEqual(resolve_role(" TESTER "), "tester")

        with self.assertRaises(InvalidRoleError):
            get_read_permissions("unknown_role")
        with self.assertRaises(InvalidRoleError):
            resolve_role("")

    def test_direct_lookup_same_question_for_guest_and_tester(self) -> None:
        # Q-006 (tester) vs Q-007 (guest): 내부 문서 MP-6.4-01 4.2절
        internal_query = route_question("MP-6.4-01 4.2절 원문을 보여줘.")
        self.assertEqual(internal_query.route, "direct_lookup")

        with self.SessionLocal() as session:
            tester_res = execute_direct_lookup(session, internal_query, "tester")
            guest_res = execute_direct_lookup(session, internal_query, "guest")

        self.assertEqual(tester_res.outcome, "answered")
        self.assertEqual(
            [s.section_id for s in tester_res.sections],
            ["MP-6.4-01:v1:4.2"],
        )
        self.assertIn(
            "시험원은 점검을 마친 날 장비 대장에\n관리번호와 점검 일자를 함께 기록한다.",
            tester_res.sections[0].content,
        )

        self.assertEqual(guest_res.outcome, "permission_denied")
        self.assertEqual(guest_res.sections, [])
        self.assertNotIn("장비 대장", guest_res.message)

        # Q-001: 같은 절 번호(4.2)를 가진 공개 문서 MPIR-7.1-01-03은 현행 v2만 반환
        public_query = route_question("MPIR-7.1-01-03 4.2절 원문을 보여줘.")
        with self.SessionLocal() as session:
            pub_guest = execute_direct_lookup(session, public_query, "guest")
            pub_tester = execute_direct_lookup(session, public_query, "tester")

        for res in (pub_guest, pub_tester):
            self.assertEqual(res.outcome, "answered")
            self.assertEqual(
                [s.section_id for s in res.sections],
                ["MPIR-7.1-01-03:v2:4.2"],
            )
            self.assertIn("0.3 μm 이상 10 μm 이하", res.sections[0].content)
            self.assertNotIn("20 μm", res.sections[0].content)

    def test_direct_lookup_hides_missing_section_on_restricted_doc(self) -> None:
        missing_section_query = route_question("MP-6.4-01 9.9절 보여줘.")
        missing_doc_query = route_question("MP-9.9-99 1.1절 보여줘.")

        with self.SessionLocal() as session:
            guest_res = execute_direct_lookup(session, missing_section_query, "guest")
            tester_res = execute_direct_lookup(session, missing_section_query, "tester")
            no_doc_res = execute_direct_lookup(session, missing_doc_query, "tester")

        self.assertEqual(guest_res.outcome, "permission_denied")
        self.assertEqual(tester_res.outcome, "no_evidence")
        self.assertEqual(no_doc_res.outcome, "no_evidence")

    def test_direct_lookup_returns_all_split_parts_in_order(self) -> None:
        p1 = "첫 번째 문단 내용입니다. " * 45
        p2 = "두 번째 문단 내용입니다. " * 45
        p3 = "세 번째 문단 내용입니다. " * 45
        long_md = (
            "---\n"
            "doc_id: MP-7.7-01\n"
            "title: 장문 시험 절차서\n"
            "version: 1\n"
            "security_level: internal\n"
            "required_permission: doc:read:internal\n"
            "---\n\n"
            "# MP-7.7-01 장문 시험 절차서\n\n"
            "## 4.2 상세 절차\n\n"
            f"{p1.strip()}\n\n{p2.strip()}\n\n{p3.strip()}\n"
        )
        parsed = parse_markdown(long_md, filename="MP-7.7-01_v1.md")
        self.assertGreaterEqual(len(parsed.sections), 2)
        self.assertTrue(all(s.section_code.startswith("4.2#") for s in parsed.sections))

        with self.SessionLocal() as session:
            self.repo.save_document(session, parsed)
            routed_all = route_question("MP-7.7-01 4.2절 원문 보여줘.")
            res_all = execute_direct_lookup(session, routed_all, "tester")
            res_guest = execute_direct_lookup(session, routed_all, "guest")

            routed_part2 = route_question("MP-7.7-01 4.2#2절 보여줘.")
            res_part2 = execute_direct_lookup(session, routed_part2, "tester")

        self.assertEqual(res_all.outcome, "answered")
        self.assertEqual(
            [s.section_code for s in res_all.sections],
            [s.section_code for s in parsed.sections],
        )
        self.assertEqual(res_guest.outcome, "permission_denied")
        self.assertEqual(res_part2.outcome, "answered")
        self.assertEqual([s.section_code for s in res_part2.sections], ["4.2#2"])

    def test_qdrant_permission_filter_enforces_current_and_role(self) -> None:
        client = QdrantClient(":memory:")
        ensure_collection(client)

        with self.SessionLocal() as session:
            pairs = self.repo.list_sections_with_document(session, current_only=False)
            records = [
                SectionRecord(
                    section_id=sec.section_id,
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    iso_clause=doc.iso_clause,
                    section_code=sec.section_code,
                    version=doc.version,
                    is_current=doc.is_current,
                    security_level=doc.security_level,
                    required_permission=doc.required_read_permission,
                    contextualized_content=sec.contextualized_content,
                )
                for sec, doc in pairs
            ]
        index_sections(client, _DummyEmbedder(), records)

        guest_points, _ = client.scroll(
            COLLECTION,
            scroll_filter=build_qdrant_permission_filter("guest"),
            limit=50,
        )
        tester_points, _ = client.scroll(
            COLLECTION,
            scroll_filter=build_qdrant_permission_filter("tester"),
            limit=50,
        )

        guest_ids = {p.payload["section_id"] for p in guest_points if p.payload}
        tester_ids = {p.payload["section_id"] for p in tester_points if p.payload}

        # guest: 공개 문서 현행(v2)만 허용, 구판(v1)과 내부 문서(MP-6.4-01) 모두 제외
        self.assertTrue(guest_ids)
        self.assertTrue(all(sid.startswith("MPIR-7.1-01-03:v2:") for sid in guest_ids))
        self.assertNotIn("MPIR-7.1-01-03:v1:4.2", guest_ids)
        self.assertNotIn("MP-6.4-01:v1:4.2", guest_ids)

        # tester: 공개 현행(v2) + 내부 현행(v1) 허용, 구판(v1)은 제외
        self.assertIn("MPIR-7.1-01-03:v2:4.2", tester_ids)
        self.assertIn("MP-6.4-01:v1:4.2", tester_ids)
        self.assertNotIn("MPIR-7.1-01-03:v1:4.2", tester_ids)


if __name__ == "__main__":
    unittest.main()
