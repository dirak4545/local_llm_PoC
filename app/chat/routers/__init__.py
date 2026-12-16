"""[API 레이어] 질문을 받아 근거 조항을 찾고 답변하는 주소(URL)를 정의한다.

요청을 받아 services에 넘기고, 결과를 응답으로 돌려주는 일만 한다.
비즈니스 로직은 여기에 쓰지 않는다.
라우터 파일이 여러 개로 늘어나면 이 폴더에 파일을 추가하고 아래 router에 include_router로 묶는다.
"""
from fastapi import APIRouter

from app.chat.routers.ask import router as ask_router
from app.chat.routers.compare import router as compare_router

router = APIRouter(prefix="/chat", tags=["chat"])
router.include_router(ask_router)
router.include_router(compare_router)
