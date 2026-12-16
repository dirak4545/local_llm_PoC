"""[모델] 관리자 문서 업로드, 조항 단위 분할, 임베딩 저장 관련 DB 테이블(SQLAlchemy 모델)을 정의한다.

테이블 클래스는 app.core.database.Base 를 상속한다.
"""
from app.ingestion.models.document import Document, DocumentReference, DocumentSection

__all__ = ["Document", "DocumentReference", "DocumentSection"]
