"""`POST /chat/ask` 통합 검증. 메모리 Qdrant·SQLite와 가짜 모델을 쓴다."""
import json
import unittest
import warnings
from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.chat.routers.compare import get_qdrant_client, get_search_models
from app.chat.routers.rate_limit import RateLimiter, get_rate_limiter
from app.chat.schemas.chat import Citation, LLMAnswerSchema
from app.core.database import get_db
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.llm import LLMResult, LLMTimeoutError, get_llm_gateway
from app.core.vector_store import ensure_collection, index_sections
from app.ingestion.repositories.document_repository import (
    DocumentRepository,
    create_ingestion_tables,
)
from app.ingestion.services.markdown_parser import parse_markdown_file
from app.main import app
from scripts.ingest_dir import load_section_records

FIXTURES = Path(__file__).parent / "fixtures" / "kolas"
CASES = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))


class FakeEmbedder:
    def encode(self, texts):
        return [Embedding([1.0] * DENSE_SIZE, [1], [1.0]) for _ in texts]


class FakeReranker:
    """정답 인용문이 든 절만 높게 채점한다."""

    def score(self, query, passages):
        quotes = [
            item["quote"]
            for case in CASES if case["question"] == query
            for item in case["expected_quotes"]
        ]
        return [0.9 if any(q in p for q in quotes) else 0.01 for p in passages]


class FakeGateway:
    def __init__(self):
        self.calls = 0
        self.error = None
        self.quote = None

    async def generate_answer(self, routed, sections, *, target=None):
        self.calls += 1
        if self.error:
            raise self.error
        case = next(c for c in CASES if c["question"] == routed.original_question)
        section = sections[0]
        answer = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer=case["expected_answer"],
            comparison=case["expected_comparison"],
            citations=[
                Citation(
                    section_id=section.section_id,
                    doc_id=section.doc_id,
                    section_code=section.section_code,
                    quote=self.quote or case["expected_quotes"][0]["quote"],
                )
            ],
        )
        return LLMResult(answer, "fake", "local", 1, 0, 0, 0, 0)


class AskApiTest(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        create_ingestion_tables(engine)
        session = Session(engine)
        self.addCleanup(session.close)
        qdrant = QdrantClient(":memory:")
        self.addCleanup(qdrant.close)
        ensure_collection(qdrant)
        for path in sorted((FIXTURES / "documents").glob("*.md")):
            DocumentRepository().save_document(session, parse_markdown_file(path))
        index_sections(qdrant, FakeEmbedder(), load_section_records(session))

        self.gateway = FakeGateway()
        limiter = RateLimiter(100)
        app.dependency_overrides = {
            get_db: lambda: session,
            get_qdrant_client: lambda: qdrant,
            get_search_models: lambda: lambda: (FakeEmbedder(), FakeReranker()),
            get_llm_gateway: lambda: self.gateway,
            get_rate_limiter: lambda: limiter,
        }
        self.addCleanup(app.dependency_overrides.clear)
        self.limiter = limiter
        self.client = TestClient(app)

    def ask(self, question, role="guest", **headers):
        return self.client.post(
            "/chat/ask", json={"question": question}, headers={"X-User-Role": role, **headers}
        )

    def case(self, case_id):
        return next(c for c in CASES if c["case_id"] == case_id)

    def test_all_fixture_questions(self):
        for case in CASES:
            with self.subTest(case["case_id"]):
                body = self.ask(case["question"], case["role"]).json()
                self.assertEqual(body["route"], case["route"])
                self.assertEqual(body["outcome"], case["expected_outcome"])
                self.assertEqual(
                    [c["section_id"] for c in body["citations"]], case["gold_section_ids"]
                )
                if case["expected_outcome"] != "answered":
                    self.assertIsNone(body["answer"])

    def test_model_is_skipped_for_direct_lookup_and_no_evidence(self):
        for case_id in ("Q-001", "Q-005", "Q-007", "Q-009"):
            case = self.case(case_id)
            self.ask(case["question"], case["role"])
        self.assertEqual(self.gateway.calls, 0)

    def test_fabricated_quote_is_blocked(self):
        self.gateway.quote = "원문에 존재하지 않는 인용문입니다"
        body = self.ask(self.case("Q-003")["question"]).json()
        self.assertEqual(body["outcome"], "quote_mismatch")
        self.assertEqual((body["answer"], body["citations"]), (None, []))

    def test_model_failure_returns_excerpt(self):
        self.gateway.error = LLMTimeoutError("응답 시간 초과")
        body = self.ask(self.case("Q-003")["question"]).json()
        self.assertEqual(body["outcome"], "extractive_fallback")
        self.assertIsNone(body["answer"])
        self.assertIn("10 μm 이하", body["citations"][0]["quote"])

    def test_invalid_requests(self):
        self.assertEqual(self.ask("   ").status_code, 422)
        self.assertEqual(self.ask("가" * 501).status_code, 422)
        self.assertEqual(self.ask("질문", role="visitor").status_code, 400)

    def test_rate_limit(self):
        self.limiter.limit = 1
        question = self.case("Q-001")["question"]
        self.assertEqual(self.ask(question, "tester").status_code, 200)
        blocked = self.ask(question, "tester")
        self.assertEqual(blocked.status_code, 429)
        self.assertEqual(blocked.json()["outcome"], "rate_limited")
        self.assertIn("retry-after", blocked.headers)


class RateLimiterTest(unittest.TestCase):
    def test_window_expires(self):
        now = [0.0]
        limiter = RateLimiter(2, clock=lambda: now[0])
        self.assertEqual([limiter.retry_after("a") for _ in range(2)], [0, 0])
        self.assertGreater(limiter.retry_after("a"), 0)
        self.assertEqual(limiter.retry_after("b"), 0)
        now[0] = 61
        self.assertEqual(limiter.retry_after("a"), 0)


if __name__ == "__main__":
    unittest.main()
