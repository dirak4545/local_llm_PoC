"""Qdrant(벡터 DB) 연결.

컬렉션 이름, 벡터 크기 등은 임베딩 모델이 정해지면 추가한다.
"""
from qdrant_client import QdrantClient

from app.core.config import settings


def get_qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)
