"""POST /chat/compare 통합 테스트. 모델·임베딩·리랭커는 가짜, DB와 Qdrant는 메모리를 쓴다."""
import unittest
import warnings

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.chat.routers.compare import get_qdrant_client, get_search_models
from app.chat.schemas.chat import Citation, LLMAnswerSchema
from app.core.database import get_db
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.llm import (
    CloudTransferBlockedError,
    LLMResult,
    LLMUnavailableError,
    get_llm_gateway,
)
from app.core.vector_store import SectionRecord, ensure_collection, index_sections
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from app.ingestion.services.markdown_parser import parse_markdown
from app.main import app

QUOTE = "점검 일자를 장비 대장에 기록한다."
DOCUMENT = f"## 4. 점검\n\n### 4.2 점검 기록\n\n{QUOTE}\n"


class FakeEmbedder:
    def encode(self, texts):
        return [Embedding([1.0] + [0.0] * (DENSE_SIZE - 1), [1], [1.0]) for _ in texts]


class FakeReranker:
    value = 0.9

    def score(self, query, passages):
        return [self.value for _ in passages]


class FakeGateway:
    """대상별로 정상 답변(`quote` 인용) 또는 예외를 돌려준다."""

    def __init__(self, **behaviors):
        self.behaviors = behaviors
        self.calls = {}

    async def generate_answer(self, routed, sections, *, target):
        self.calls[target] = [section.section_id for section in sections]
        behavior = self.behaviors.get(target, QUOTE)
        if isinstance(behavior, Exception):
            raise behavior
        first = sections[0]
        answer = LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="장비 대장에 적습니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=first.section_id,
                    doc_id=first.doc_id,
                    section_code=first.section_code,
                    quote=behavior,
                )
            ],
        )
        return LLMResult(answer, f"fake-{target}", target, 12, 100, 0, 20, 0)


class CompareApiTest(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        create_ingestion_tables(engine)
        self.sessions = sessionmaker(bind=engine)
        self.qdrant = QdrantClient(":memory:")
        ensure_collection(self.qdrant)

        document = parse_markdown(DOCUMENT, filename="MP-6.4-01.md")
        with self.sessions() as session:
            DocumentRepository().save_document(session, document)
        index_sections(
            self.qdrant,
            FakeEmbedder(),
            [
                SectionRecord(
                    section.section_id,
                    document.doc_id,
                    document.doc_type,
                    document.iso_clause,
                    section.section_code,
                    document.version,
                    True,
                    document.security_level,
                    document.required_read_permission,
                    section.contextualized_content,
                )
                for section in document.sections
            ],
        )

        self.gateway = FakeGateway()
        self.reranker = FakeReranker()

        def get_session():
            with self.sessions() as session:
                yield session

        app.dependency_overrides = {
            get_db: get_session,
            get_qdrant_client: lambda: self.qdrant,
            get_search_models: lambda: lambda: (FakeEmbedder(), self.reranker),
            get_llm_gateway: lambda: self.gateway,
        }
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides = {}
        self.qdrant.close()

    def ask(self, question="점검 일자는 어디에 기록하나요?", role="tester"):
        return self.client.post(
            "/chat/compare", json={"question": question}, headers={"X-User-Role": role}
        )

    def by_target(self, data):
        return {result["target"]: result for result in data["models"]}

    def test_models_receive_same_candidates_in_same_order(self):
        data = self.ask().json()

        order = [candidate["section_id"] for candidate in data["candidates"]]
        self.assertEqual(order, ["MP-6.4-01:v1:4.2"])
        self.assertEqual(self.gateway.calls, dict.fromkeys(["local", "openai", "openai_upper"], order))
        for result in data["models"]:
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["citations"][0]["quote"], QUOTE)
            self.assertEqual(result["latency_ms"], 12)

    def test_failures_stay_per_model(self):
        self.gateway.behaviors = {
            "local": LLMUnavailableError("Ollama 꺼짐"),
            "openai": CloudTransferBlockedError("허용되지 않음"),
            "openai_upper": "문서에 없는 지어낸 문장입니다.",
        }
        results = self.by_target(self.ask().json())

        self.assertEqual(results["local"]["status"], "extractive_fallback")
        self.assertIn(QUOTE, results["local"]["citations"][0]["quote"])
        self.assertEqual(results["openai"]["status"], "blocked")
        self.assertEqual(results["openai_upper"]["status"], "quote_mismatch")
        self.assertIsNone(results["openai_upper"]["answer"])
        self.assertEqual(results["openai_upper"]["citations"], [])

    def test_below_threshold_calls_no_model(self):
        self.reranker.value = 0.1
        data = self.ask().json()

        self.assertEqual(data["outcome"], "no_evidence")
        self.assertEqual(data["models"], [])
        self.assertFalse(data["candidates"][0]["passed"])
        self.assertEqual(self.gateway.calls, {})

    def test_guest_sees_no_internal_candidates(self):
        data = self.ask(role="guest").json()

        self.assertEqual(data["candidates"], [])
        self.assertEqual(data["outcome"], "no_evidence")
        self.assertEqual(self.gateway.calls, {})

    def test_direct_lookup_skips_models_and_checks_role(self):
        question = "MP-6.4-01 4.2절 원문을 보여줘."
        allowed = self.ask(question).json()
        denied = self.ask(question, role="guest").json()

        self.assertEqual(allowed["outcome"], "direct_lookup")
        self.assertEqual(allowed["sections"][0]["content"], QUOTE)
        self.assertEqual(denied["outcome"], "permission_denied")
        self.assertEqual(denied["sections"], [])
        self.assertEqual(self.gateway.calls, {})

    def test_rejects_unknown_role_and_blank_question(self):
        self.assertEqual(self.ask(role="ceo").status_code, 400)
        self.assertEqual(self.ask(question="   ").status_code, 422)

    def test_serves_frontend(self):
        page = self.client.get("/ui/")

        self.assertEqual(page.status_code, 200)
        self.assertIn("app.js", page.text)


if __name__ == "__main__":
    unittest.main()
