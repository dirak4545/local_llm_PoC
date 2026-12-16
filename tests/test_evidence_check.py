"""KOLAS-009 4중 근거 게이트 및 발췌 폴백 단위·통합 테스트."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.chat.evidence_check import (
    EXTRACTIVE_FALLBACK_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    QUOTE_MISMATCH_MESSAGE,
    build_extractive_fallback,
    filter_candidates_by_threshold,
    quote_matches_content,
    verify_answer_evidence,
)
from app.chat.schemas import Citation, ComparisonResult, LLMAnswerSchema
from app.chat.services.retriever import RetrievedSection
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from app.ingestion.services.markdown_parser import parse_markdown_file

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "kolas"
DOCUMENTS_DIR = FIXTURE_DIR / "documents"
QUESTIONS_PATH = FIXTURE_DIR / "questions.json"


def _candidate(
    *,
    section_id: str = "MPIR-7.1-01-03:v2:4.2",
    doc_id: str = "MPIR-7.1-01-03",
    version: int = 2,
    section_code: str = "4.2",
    content: str = "모의 코팅편은 코팅 두께가 0.3 μm 이상 10 μm 이하일 때 접수한다.",
    score: float = 0.85,
) -> RetrievedSection:
    return RetrievedSection(
        section_id=section_id,
        doc_id=doc_id,
        version=version,
        section_code=section_code,
        content=content,
        contextualized_content=f"[{doc_id} > {section_code}]\n{content}",
        security_level="public",
        required_permission="doc:read:public",
        score=score,
    )


class TestEvidenceGate(unittest.TestCase):
    def test_stage1_filters_below_threshold_and_stops_when_empty(self) -> None:
        high = _candidate(section_id="MPIR-7.1-01-03:v2:4.2", score=0.72)
        border = _candidate(section_id="MPIR-7.1-01-03:v2:4.1", section_code="4.1", score=0.35)
        low = _candidate(section_id="MPIR-7.1-01-03:v2:5.1", section_code="5.1", score=0.34)

        passed = filter_candidates_by_threshold([high, low, border], threshold=0.35)
        self.assertEqual([c.section_id for c in passed], [high.section_id, border.section_id])

        llm_out = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="접수 범위는 0.3~10 μm입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=low.section_id,
                    doc_id=low.doc_id,
                    section_code=low.section_code,
                    quote=low.content,
                )
            ],
        )
        result = verify_answer_evidence([low], llm_out, threshold=0.35)
        self.assertEqual(result.outcome, "no_evidence")
        self.assertFalse(result.passed)
        self.assertIsNone(result.answer)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.message, NO_EVIDENCE_MESSAGE)

    def test_stage2_blocks_insufficient_or_uncited_answers(self) -> None:
        cand = _candidate()

        # has_sufficient_evidence=False → 모델이 답변 텍스트를 채웠더라도 버리고 no_evidence 반환
        insufficient = LLMAnswerSchema(
            has_sufficient_evidence=False,
            answer="추측컨대 5년 보관입니다.",
            comparison=None,
            citations=[],
        )
        res_no_ev = verify_answer_evidence([cand], insufficient, threshold=0.35)
        self.assertEqual(res_no_ev.outcome, "no_evidence")
        self.assertIsNone(res_no_ev.answer)
        self.assertEqual(res_no_ev.message, NO_EVIDENCE_MESSAGE)

        # has_sufficient_evidence=True인데 citations가 비어 있으면 차단
        uncited = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="0.3~10 μm 범위입니다.",
            comparison=None,
            citations=[],
        )
        res_uncited = verify_answer_evidence([cand], uncited, threshold=0.35)
        self.assertEqual(res_uncited.outcome, "quote_mismatch")
        self.assertIsNone(res_uncited.answer)
        self.assertEqual(res_uncited.message, QUOTE_MISMATCH_MESSAGE)

        # has_sufficient_evidence=True인데 answer가 공백이면 차단
        blank_answer = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="   ",
            comparison=None,
            citations=[
                Citation(
                    section_id=cand.section_id,
                    doc_id=cand.doc_id,
                    section_code=cand.section_code,
                    quote=cand.content,
                )
            ],
        )
        res_blank = verify_answer_evidence([cand], blank_answer, threshold=0.35)
        self.assertEqual(res_blank.outcome, "quote_mismatch")
        self.assertIsNone(res_blank.answer)

    def test_stage3_blocks_unknown_or_filtered_out_candidate_id_and_metadata_mismatch(
        self,
    ) -> None:
        delivered = _candidate(section_id="MPIR-7.1-01-03:v2:4.2", score=0.80)
        dropped = _candidate(
            section_id="MPIR-7.1-01-03:v2:5.1",
            section_code="5.1",
            content="| 줄무늬 | L-24 |",
            score=0.20,
        )

        # 1단계에서 탈락한 후보(dropped)를 인용한 경우 → 차단
        cite_dropped = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="줄무늬 코드는 L-24입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=dropped.section_id,
                    doc_id=dropped.doc_id,
                    section_code=dropped.section_code,
                    quote="| 줄무늬 | L-24 |",
                )
            ],
        )
        res_dropped = verify_answer_evidence([delivered, dropped], cite_dropped, threshold=0.35)
        self.assertEqual(res_dropped.outcome, "quote_mismatch")
        self.assertIsNone(res_dropped.answer)
        self.assertEqual(res_dropped.citations, [])

        # 아예 없는 지어낸 section_id 인용 → 차단
        cite_fake = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="지어낸 답변입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id="MP-9.9-99:v1:9.9",
                    doc_id="MP-9.9-99",
                    section_code="9.9",
                    quote=delivered.content,
                )
            ],
        )
        res_fake = verify_answer_evidence([delivered], cite_fake, threshold=0.35)
        self.assertEqual(res_fake.outcome, "quote_mismatch")
        self.assertIsNone(res_fake.answer)

        # doc_id 불일치 → 차단
        wrong_doc = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="범위는 0.3~10 μm입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=delivered.section_id,
                    doc_id="MP-6.4-01",
                    section_code="4.2",
                    quote=delivered.content,
                )
            ],
        )
        res_wrong_doc = verify_answer_evidence([delivered], wrong_doc, threshold=0.35)
        self.assertEqual(res_wrong_doc.outcome, "quote_mismatch")
        self.assertIsNone(res_wrong_doc.answer)

        # 분할 절(4.2#1)에 대해 모델이 기본 절 번호(4.2)로 적은 경우 서버 메타데이터(4.2#1)로 정규화 통과
        split_cand = _candidate(
            section_id="MP-7.7-01:v1:4.2#1",
            doc_id="MP-7.7-01",
            version=1,
            section_code="4.2#1",
            content="분할 절 첫 번째 조각의 원문 내용입니다.",
        )
        cite_split = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="분할 절 내용입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=split_cand.section_id,
                    doc_id="MP-7.7-01",
                    section_code="4.2",
                    quote="분할 절 첫 번째 조각의 원문 내용입니다.",
                )
            ],
        )
        res_split = verify_answer_evidence([split_cand], cite_split, threshold=0.35)
        self.assertEqual(res_split.outcome, "answered")
        self.assertEqual(res_split.citations[0].section_code, "4.2#1")

    def test_stage4_quote_substring_crlf_table_and_hallucination_blocking(self) -> None:
        # 개행(\r\n vs \n) 및 연속 공백 정규화 일치
        multiline_content = (
            "시험원은 점검을 마친 날 장비 대장에\n"
            "관리번호와 점검 일자를 함께 기록한다."
        )
        self.assertTrue(
            quote_matches_content(
                "시험원은 점검을 마친 날 장비 대장에\r\n관리번호와   점검 일자를 함께 기록한다.",
                multiline_content,
            )
        )
        self.assertTrue(
            quote_matches_content(
                '"관리번호와 점검 일자를 함께 기록한다."',
                multiline_content,
            )
        )

        # 마크다운 표 파이프 공백 차이는 보수적 허용, 값 조작은 차단
        table_content = "| 표면 무늬 | 접수 코드 |\n|---|---|\n| 줄무늬 | L-24 |"
        self.assertTrue(quote_matches_content("| 줄무늬 | L-24 |", table_content))
        self.assertTrue(quote_matches_content("|줄무늬|L-24|", table_content))
        self.assertTrue(quote_matches_content("줄무늬 | L-24", table_content))
        self.assertFalse(quote_matches_content("| 줄무늬 | L-99 |", table_content))

        # 최소 8자 미만 인용 차단
        self.assertFalse(quote_matches_content("L-24", table_content))
        self.assertFalse(quote_matches_content("10 μm", "상한 10 μm 이하"))

        # 구판 수치(20 μm)로 환각 인용한 경우 전면 차단
        cand_v2 = _candidate(
            content="모의 코팅편은 코팅 두께가 0.3 μm 이상 10 μm 이하일 때 접수한다."
        )
        hallucinated = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="15 μm는 상한 20 μm 이내라 접수 가능합니다.",
            comparison=ComparisonResult(
                target_value="15 μm",
                standard_range="0.3 ~ 20 μm",
                judgment="범위 내",
            ),
            citations=[
                Citation(
                    section_id=cand_v2.section_id,
                    doc_id=cand_v2.doc_id,
                    section_code=cand_v2.section_code,
                    quote="모의 코팅편은 코팅 두께가 0.3 μm 이상 20 μm 이하일 때 접수한다.",
                )
            ],
        )
        res = verify_answer_evidence([cand_v2], hallucinated, threshold=0.35)
        self.assertEqual(res.outcome, "quote_mismatch")
        self.assertFalse(res.passed)
        self.assertIsNone(res.answer)
        self.assertIsNone(res.comparison)
        self.assertEqual(res.citations, [])
        self.assertEqual(res.message, QUOTE_MISMATCH_MESSAGE)

    def test_stage4_blocks_entire_answer_if_any_citation_fails_or_db_differs(self) -> None:
        c1 = _candidate(
            section_id="MPIR-7.1-01-03:v2:4.2",
            content="모의 코팅편은 코팅 두께가 0.3 μm 이상 10 μm 이하일 때 접수한다.",
        )
        c2 = _candidate(
            section_id="MPIR-7.1-01-03:v2:5.1",
            section_code="5.1",
            content="| 표면 무늬 | 접수 코드 |\n|---|---|\n| 줄무늬 | L-24 |",
        )

        partial_bad = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="두께는 0.3~10 μm이고 줄무늬 코드는 L-99입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=c1.section_id,
                    doc_id=c1.doc_id,
                    section_code=c1.section_code,
                    quote=c1.content,
                ),
                Citation(
                    section_id=c2.section_id,
                    doc_id=c2.doc_id,
                    section_code=c2.section_code,
                    quote="| 줄무늬 | L-99 |",
                ),
            ],
        )
        res = verify_answer_evidence([c1, c2], partial_bad, threshold=0.35)
        self.assertEqual(res.outcome, "quote_mismatch")
        self.assertIsNone(res.answer)
        self.assertEqual(res.citations, [])

        # stored_contents가 별도로 주어지면 저장 원문을 최우선 대조 대상으로 사용
        valid_against_c1 = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="접수 범위는 0.3~10 μm입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=c1.section_id,
                    doc_id=c1.doc_id,
                    section_code=c1.section_code,
                    quote=c1.content,
                )
            ],
        )
        res_stale = verify_answer_evidence(
            [c1],
            valid_against_c1,
            threshold=0.35,
            stored_contents={c1.section_id: "전혀 다른 저장 원문입니다."},
        )
        self.assertEqual(res_stale.outcome, "quote_mismatch")
        self.assertIsNone(res_stale.answer)

    def test_all_answerable_kolas_fixture_cases_pass_four_stage_gate(self) -> None:
        engine = create_engine("sqlite://")
        create_ingestion_tables(engine)
        repo = DocumentRepository()

        with Session(engine) as session:
            for path in sorted(DOCUMENTS_DIR.glob("*.md")):
                repo.save_document(session, parse_markdown_file(path))

            cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
            answerable = [c for c in cases if c["expected_outcome"] == "answered"]
            self.assertEqual(len(answerable), 6)

            for case in answerable:
                with self.subTest(case_id=case["case_id"]):
                    sections = repo.get_sections_by_ids(session, case["gold_section_ids"])
                    candidates = [
                        RetrievedSection(
                            section_id=sec.section_id,
                            doc_id=sec.doc_id,
                            version=sec.version,
                            section_code=sec.section_code,
                            content=sec.content,
                            contextualized_content=sec.contextualized_content,
                            security_level="public",
                            required_permission="doc:read:public",
                            score=0.92,
                        )
                        for sec in sections
                    ]
                    sec_by_id = {sec.section_id: sec for sec in sections}
                    comparison = (
                        ComparisonResult(**case["expected_comparison"])
                        if case["expected_comparison"] is not None
                        else None
                    )
                    llm_out = LLMAnswerSchema(
                        has_sufficient_evidence=True,
                        answer=case["expected_answer"],
                        comparison=comparison,
                        citations=[
                            Citation(
                                section_id=q["section_id"],
                                doc_id=sec_by_id[q["section_id"]].doc_id,
                                section_code=sec_by_id[q["section_id"]].section_code,
                                quote=q["quote"],
                            )
                            for q in case["expected_quotes"]
                        ],
                    )
                    stored_map = {sec.section_id: sec.content for sec in sections}
                    result = verify_answer_evidence(
                        candidates,
                        llm_out,
                        threshold=0.35,
                        stored_contents=stored_map,
                    )
                    self.assertEqual(result.outcome, "answered")
                    self.assertTrue(result.passed)
                    self.assertEqual(result.answer, case["expected_answer"])
                    self.assertEqual(result.comparison, comparison)
                    self.assertEqual(
                        [c.section_id for c in result.citations],
                        case["gold_section_ids"],
                    )

        engine.dispose()

    def test_extractive_fallback_returns_verified_excerpts_or_no_evidence(self) -> None:
        high = _candidate(score=0.88)
        low = _candidate(section_id="MPIR-7.1-01-03:v2:5.1", section_code="5.1", score=0.10)

        fallback = build_extractive_fallback([high, low], threshold=0.35)
        self.assertEqual(fallback.outcome, "extractive_fallback")
        self.assertFalse(fallback.passed)
        self.assertIsNone(fallback.answer)
        self.assertEqual(fallback.message, EXTRACTIVE_FALLBACK_MESSAGE)
        self.assertEqual([c.section_id for c in fallback.citations], [high.section_id])

        empty_fallback = build_extractive_fallback([low], threshold=0.35)
        self.assertEqual(empty_fallback.outcome, "no_evidence")
        self.assertEqual(empty_fallback.citations, [])


if __name__ == "__main__":
    unittest.main()
