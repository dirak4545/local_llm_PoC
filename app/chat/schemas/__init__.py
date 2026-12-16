"""[스키마] 질문을 받아 근거 조항을 찾고 답변 API의 요청/응답 형식(Pydantic 모델)을 정의한다."""
from app.chat.schemas.chat import (
    ChatAskRequest,
    ChatAskResponse,
    ChatOutcome,
    Citation,
    ComparisonResult,
    ComparisonTarget,
    DirectLookupResult,
    DirectLookupSection,
    LLMAnswerSchema,
    RoleCode,
    RoutedQuery,
    RouteType,
)

__all__ = [
    "ChatAskRequest",
    "ChatAskResponse",
    "ChatOutcome",
    "Citation",
    "ComparisonResult",
    "ComparisonTarget",
    "DirectLookupResult",
    "DirectLookupSection",
    "LLMAnswerSchema",
    "RoleCode",
    "RouteType",
    "RoutedQuery",
]
