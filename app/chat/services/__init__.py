"""[서비스 레이어] 질문을 받아 근거 조항을 찾고 답변하는 실제 처리 로직(비즈니스 로직)을 둔다.

DB가 필요하면 직접 쿼리하지 말고 repositories의 함수를 부른다.
"""
from app.chat.services.query_router import execute_direct_lookup, route_question

__all__ = ["execute_direct_lookup", "route_question"]
