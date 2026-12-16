"""Qdrant 메모리 모드와 가짜 임베딩으로 색인 규칙을 확인한다. 모델과 서버가 필요 없다."""
import unittest
import uuid
import warnings
from dataclasses import replace

from qdrant_client import QdrantClient

from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.vector_store import (
    COLLECTION,
    SectionRecord,
    ensure_collection,
    index_sections,
    point_id,
)


class FakeEmbedder:
    def encode(self, texts):
        return [
            Embedding([1.0] + [0.0] * (DENSE_SIZE - 1), [1, 2], [0.5, 0.25]) for _ in texts
        ]


SECTION = SectionRecord(
    section_id="MP-6.4-01:v1:4.2",
    doc_id="MP-6.4-01",
    doc_type="MP",
    iso_clause="6.4",
    section_code="4.2",
    version=1,
    is_current=True,
    security_level="internal",
    required_permission="doc:read:internal",
    contextualized_content="[MP-6.4-01 > 4.2 점검 기록]\n점검 일자를 기록한다.",
)


class VectorStoreTest(unittest.TestCase):
    def setUp(self):
        # 메모리 모드는 payload 인덱스를 지원하지 않아 경고를 낸다.
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        self.client = QdrantClient(":memory:")
        ensure_collection(self.client)

    def tearDown(self):
        self.client.close()

    def count(self):
        return self.client.count(COLLECTION, exact=True).count

    def test_indexing_twice_keeps_one_point(self):
        ensure_collection(self.client)
        index_sections(self.client, FakeEmbedder(), [SECTION])
        index_sections(self.client, FakeEmbedder(), [SECTION])

        self.assertEqual(self.count(), 1)
        [point] = self.client.retrieve(
            COLLECTION, [point_id(SECTION.section_id)], with_vectors=True
        )
        self.assertEqual(str(point.id), str(uuid.uuid5(uuid.NAMESPACE_URL, SECTION.section_id)))
        self.assertEqual(set(point.vector), {"dense", "sparse"})
        self.assertEqual(point.vector["sparse"].indices, [1, 2])

    def test_payload_has_filter_fields_but_no_text(self):
        index_sections(self.client, FakeEmbedder(), [SECTION])

        [point] = self.client.retrieve(COLLECTION, [point_id(SECTION.section_id)])
        self.assertEqual(
            point.payload,
            {
                "section_id": "MP-6.4-01:v1:4.2",
                "doc_id": "MP-6.4-01",
                "doc_type": "MP",
                "iso_clause": "6.4",
                "section_code": "4.2",
                "version": 1,
                "is_current": True,
                "security_level": "internal",
                "required_permission": "doc:read:internal",
            },
        )

    def test_versions_are_separate_points(self):
        newer = replace(SECTION, section_id="MP-6.4-01:v2:4.2", version=2)
        index_sections(self.client, FakeEmbedder(), [SECTION, newer])

        self.assertEqual(self.count(), 2)

    def test_empty_input_is_ignored(self):
        index_sections(self.client, FakeEmbedder(), [])

        self.assertEqual(self.count(), 0)


if __name__ == "__main__":
    unittest.main()
