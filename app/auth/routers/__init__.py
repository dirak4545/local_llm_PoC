"""[API 레이어] 로그인과 사용자(직위·권한) 관리의 주소(URL)를 정의한다.

요청을 받아 services에 넘기고, 결과를 응답으로 돌려주는 일만 한다.
비즈니스 로직은 여기에 쓰지 않는다.
라우터 파일이 여러 개로 늘어나면 이 폴더에 파일을 추가하고 아래 router에 include_router로 묶는다.
"""
from fastapi import APIRouter

router = APIRouter(prefix="/auth", tags=["auth"])
