"""Qdrant(벡터 DB) 연결과 절 색인.

Qdrant에는 벡터와 필터·식별용 메타데이터만 둔다. 원문은 PostgreSQL이 원본이다.
(docs/시스템_설계.md 6.2절)
"""
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.core.embeddings import DENSE_SIZE, Embedding

COLLECTION = "kolas_sections"

# 검색 전에 거르는 데 쓰는 필드
PAYLOAD_INDEXES = {
    "is_current": models.PayloadSchemaType.BOOL,
    "required_permission": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "iso_clause": models.PayloadSchemaType.KEYWORD,
    "security_level": models.PayloadSchemaType.KEYWORD,
}


@dataclass
class SectionRecord:
    """색인할 절 하나."""

    section_id: str  # "{doc_id}:v{version}:{section_code}"
    doc_id: str
    doc_type: str
    iso_clause: str | None
    section_code: str
    version: int
    is_current: bool
    security_level: str
    required_permission: str
    contextualized_content: str  # 임베딩에만 쓰고 Qdrant에는 저장하지 않는다.


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[Embedding]: ...


def get_qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def point_id(section_id: str) -> str:
    """같은 절은 항상 같은 UUID. 다시 색인하면 덮어쓴다."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, section_id))


def ensure_collection(client: QdrantClient) -> None:
    """컬렉션과 payload 인덱스가 없으면 만든다. 여러 번 불러도 된다."""
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema)


def index_sections(
    client: QdrantClient, embedder: Embedder, sections: Sequence[SectionRecord]
) -> None:
    """절을 임베딩해 저장한다. 컬렉션은 ensure_collection()으로 먼저 만든다."""
    if not sections:
        return
    embeddings = embedder.encode([section.contextualized_content for section in sections])
    points = []
    for section, embedding in zip(sections, embeddings, strict=True):
        payload = asdict(section)
        del payload["contextualized_content"]
        points.append(
            models.PointStruct(
                id=point_id(section.section_id),
                vector={
                    "dense": embedding.dense,
                    "sparse": models.SparseVector(
                        indices=embedding.sparse_indices, values=embedding.sparse_values
                    ),
                },
                payload=payload,
            )
        )
    client.upload_points(COLLECTION, points, batch_size=64, wait=True)
