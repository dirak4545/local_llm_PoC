"""[저장소 레이어] 관리자 문서 업로드, 조항 단위 분할, 임베딩 저장 관련 DB(PostgreSQL) 읽기/쓰기만 담당한다."""
from app.ingestion.repositories.document_repository import (
    DocumentRepository,
    create_ingestion_tables,
)

__all__ = ["DocumentRepository", "create_ingestion_tables"]
