"""메모리 Qdrant·SQLite와 가짜 모델로 검색 조건을 확인한다."""
import unittest
import warnings
from pathlib import Path

from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.chat.permission_filter import InvalidRoleError
from app.chat.services.query_router import route_question
from app.chat.services.retriever import CANDIDATE_LIMIT, retrieve
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.vector_store import SectionRecord, ensure_collection, index_sections
from app.ingestion.repositories.document_repository import (
    DocumentRepository,
    create_ingestion_tables,
)
from app.ingestion.services.markdown_parser import parse_markdown, parse_markdown_file

DOCUMENTS = Path(__file__).parent / "fixtures" / "kolas" / "documents"


class FakeEmbedder:
    def encode(self, texts):
        return [Embedding([1.0] * DENSE_SIZE, [1], [1.0]) for _ in texts]


class FakeReranker:
    """`target`이 든 본문만 높게 채점하고 받은 본문을 기록한다."""

    def __init__(self, target="없음"):
        self.target = target
        self.passages = []

    def score(self, query, passages):
        self.passages = passages
        return [0.9 if self.target in passage else 0.1 for passage in passages]


class RetrieverTest(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        engine = create_engine("sqlite://")
        create_ingestion_tables(engine)
        self.session = Session(engine)
        self.addCleanup(self.session.close)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        ensure_collection(self.client)
        for path in sorted(DOCUMENTS.glob("*.md")):
            self.save(parse_markdown_file(path))
        self.reindex()

    def save(self, document):
        DocumentRepository().save_document(self.session, document)

    def reindex(self):
        records = [
            SectionRecord(
                section.section_id, doc.doc_id, doc.doc_type, doc.iso_clause,
                section.section_code, doc.version, doc.is_current, doc.security_level,
                doc.required_read_permission, section.contextualized_content,
            )
            for section, doc in DocumentRepository().list_sections_with_document(self.session)
        ]
        index_sections(self.client, FakeEmbedder(), records)

    def search(self, question="코팅 두께", role="tester", reranker=None, **kwargs):
        return retrieve(
            self.session, self.client, FakeEmbedder(), reranker or FakeReranker(),
            route_question(question), role, **kwargs,
        )

    def test_excludes_old_versions_and_forbidden_documents(self):
        reranker = FakeReranker()
        results = self.search(role="guest", reranker=reranker, top_k=20)
        self.assertEqual({(r.doc_id, r.version) for r in results}, {("MPIR-7.1-01-03", 2)})
        # 권한 밖·구판 본문은 리랭커에도 전달되지 않는다.
        self.assertFalse(any("MP-6.4-01 >" in p or "20 μm" in p for p in reranker.passages))
        self.assertIn("MP-6.4-01", {r.doc_id for r in self.search(top_k=20)})
        with self.assertRaises(InvalidRoleError):
            self.search(role="visitor")

    def test_reranker_decides_order_and_top_k(self):
        results = self.search(reranker=FakeReranker("10 μm 이하"))
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0].section_id, "MPIR-7.1-01-03:v2:4.2")
        self.assertEqual(results[0].score, 0.9)

    def test_stale_index_is_rechecked_against_database(self):
        # DB만 개정하고 색인은 그대로 둔다.
        self.save(parse_markdown(
            "---\nversion: 3\nsecurity_level: public\n---\n## 4.2 두께\n새 기준\n",
            filename="MPIR-7.1-01-03.md",
        ))
        self.assertEqual(self.search(role="guest"), [])

    def test_named_document_is_not_crowded_out(self):
        body = "".join(f"## {n}. 항목\n본문 {n}\n\n" for n in range(1, 41))
        self.save(parse_markdown(body, filename="MP-7.1-01.md"))
        self.reindex()
        reranker = FakeReranker()
        self.search("mp-6.4-01의 점검 방법", reranker=reranker)
        self.assertEqual(len(reranker.passages), CANDIDATE_LIMIT)
        self.assertEqual(sum(p.startswith("[MP-6.4-01") for p in reranker.passages), 3)


if __name__ == "__main__":
    unittest.main()
