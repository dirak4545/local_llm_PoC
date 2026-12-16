# KOLAS RAG

KOLAS 규정 문서를 근거로 답하는 RAG 시스템의 FastAPI 서버입니다.
기획 내용은 [docs/KOLAS_RAG_기획.md](docs/KOLAS_RAG_기획.md), 구현 구상은 [docs/RAG_구현_구상.md](docs/RAG_구현_구상.md), 상세 아키텍처와 Mac 개발·Windows 배포 설계는 [docs/시스템_설계.md](docs/시스템_설계.md)를 보세요.
질문·답변 구조화, LangChain, 하이브리드 검색과 평가의 적용 기준은 [ai_agent 구현 참고](docs/ai_agent_구현_참고.md)에 정리했습니다.

> [!IMPORTANT]
> **이 저장소(`local_llm_PoC`)의 1차 목표는 최종 상용 서비스 완성이 아니라, 로컬 LLM(Ollama)의 실제 성능·한계를 체감하고 OpenAI API와 품질·내구도를 비교해 프로젝트의 어떤 기능까지 로컬 LLM으로 처리할지 결정하는 것입니다.**
> 회원가입/JWT, 정교한 어드민 CRUD, 무거운 운영 인프라 등 본 프로젝트 수준의 요구사항을 이 단계에서 본격 구현하려 하면 **오버엔지니어링으로 판단하고 제동을 걸어야 합니다.** (세부 기준은 [시스템 설계 1.0절](docs/시스템_설계.md#10-poc-스코프-가드레일--오버엔지니어링-방지-원칙) 참고)

> 지금은 **폴더 구조(뼈대)만** 있습니다. 동작하는 API는 `/health`와 `/metrics`뿐입니다.

## 실행 방법

```bash
uv sync                                   # 의존성 설치 (.venv 폴더가 생김)
cp .env.example .env                      # 설정 파일 만들기 (선택)
uv run uvicorn app.main:app --reload      # 서버 실행
```

- http://localhost:8000/health → `{"status": "ok"}`
- http://localhost:8000/docs → 자동 생성되는 API 문서(Swagger)

패키지 추가는 `uv add 패키지이름`으로 합니다. (`pip install` 대신)

## 폴더 구조

```
kolas-rag/
├── pyproject.toml        # 프로젝트 정보와 의존성 목록 (uv가 관리)
├── uv.lock               # 설치된 버전을 고정한 파일 (직접 수정 X)
├── .env.example          # 설정 값 예시
├── docs/
│   ├── KOLAS_RAG_기획.md  # 기획 문서
│   ├── RAG_구현_구상.md   # 구현 구상안
│   └── 시스템_설계.md     # 상세 설계 및 개발/배포 아키텍처
├── tests/                # 테스트 코드
└── app/
    ├── main.py           # 앱 시작점. 각 기능의 router를 등록
    ├── core/             # 공통 코드
    │   ├── config.py         # 설정 (.env 읽기)
    │   ├── database.py       # PostgreSQL 연결
    │   └── vector_store.py   # Qdrant 연결
    ├── auth/             # [1차] 로그인, 사용자 직위·권한
    │   ├── routers/      #   API 주소 (파일이 여러 개면 routers/__init__.py에 묶음)
    │   ├── services/     #   비즈니스 로직
    │   ├── repositories/ #   DB 읽기/쓰기
    │   ├── schemas/      #   요청/응답 형식 (Pydantic)
    │   └── models/       #   DB 테이블 (SQLAlchemy)
    ├── ingestion/        # [1차] 관리자 문서 업로드 → 조항 분할 → 임베딩 저장 (동일 5개 폴더)
    ├── chat/             # [1차] 질문 → 근거 조항 검색 → 답변 (동일 5개 폴더)
    │   ├── permission_filter.py  # 권한 기반 거부 (방식 미정, 자리만)
    │   └── evidence_check.py     # 근거 충분성 검증 (방식 미정, 자리만)
    ├── change_detection/ # [2차] 규정 변경 감지·요약 (자리만, 동일 5개 폴더)
    └── report/           # [3차] 보고서 출력 (자리만, 동일 5개 폴더)
```

## 기능 폴더 안의 하위 폴더 (레이어)

`auth`, `ingestion`, `chat`, `change_detection`, `report`는 모두 같은 다섯 폴더로 나뉩니다.
기능이 커져서 파일이 여러 개가 되어도 각 레이어 폴더 안에 기능별로 파일을 나눠 담을 수 있습니다.
요청은 **routers → services → repositories → DB** 순서로 흘러갑니다.

| 폴더 | 하는 일 | 한 줄 규칙 |
|------|---------|-----------|
| `routers/` | API 주소(URL) 정의 | 요청 받고 응답만. 로직은 `services/`로 |
| `services/` | 실제 처리 로직 | DB는 직접 만지지 않고 `repositories/` 호출 |
| `repositories/` | DB 읽기/쓰기 | SQL·쿼리는 여기에만 |
| `schemas/` | 요청/응답 형식 (Pydantic) | API로 주고받는 모양 |
| `models/` | DB 테이블 (SQLAlchemy) | DB에 저장되는 모양 |

> `schemas`와 `models`가 헷갈리면: **schemas = API 모양**, **models = DB 모양**입니다.

새 기능을 추가할 때는 폴더를 하나 만들고 위 다섯 하위 폴더를 구성한 뒤, `app/main.py`에 `routers`의 `router`를 등록하면 됩니다.

## 아직 정하지 않은 것

- 권한 필터링 방식 (기획 문서 2.1) → `app/chat/permission_filter.py`
- 근거 검증 방식, 리랭크 등 (기획 문서 2.2) → `app/chat/evidence_check.py`
- LLM, 임베딩 모델 → 정해지면 `app/core/`에 연결 코드를 추가
