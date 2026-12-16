"""PostgreSQL 연결 (SQLAlchemy).

- engine: DB와의 연결 통로. 실제 연결은 처음 쿼리할 때 만들어진다.
- SessionLocal: 요청마다 하나씩 여는 "대화 창구".
- Base: 모든 테이블 모델(models/)이 상속하는 부모 클래스.
- get_db: routers/에서 Depends(get_db)로 받아 쓰는 함수.
"""
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
