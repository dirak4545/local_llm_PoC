# KOLAS RAG PoC 작업표

목표는 같은 질문과 근거로 Ollama와 OpenAI를 비교해 어떤 기능을 로컬 모델에 맡길지 결정하는 것이다. 구현 순서는 [시스템 설계 1.0절·10절](시스템_설계.md)과 [ai_agent 구현 참고](ai_agent_구현_참고.md)를 따른다.

작업 코드 하나를 한 에이전트의 구현 단위로 사용한다. 표의 위에서 아래로 진행한다. 각 코드의 완료 기준을 검증한 뒤 결과와 다음 코드를 이 문서에 남긴다.

## 가상 문서로 시작하는 PoC

| 코드 | 상태 | 담당 작업과 주요 산출물 | 완료 기준 |
| --- | --- | --- | --- |
| KOLAS-001 | 완료 | 평가 자료 · `tests/fixtures/kolas/`의 가상 Markdown과 질문별 정답 | 같은 절 번호를 가진 두 문서, 개정 전후 기준값, 직위가 다른 동일 질문을 구별한다. 답변 가능한 질문의 정답 ID와 인용문이 해당 버전·절 원문에 일치한다. |
| KOLAS-002 | 완료 | Markdown 파서 · `app/ingestion/services/` | 파일을 읽어 메타데이터, 절 원문, 제목 경로, 검색용 본문, 타 문서 참조를 반환한다. 헤더 생략, LF·CRLF, 표·코드블록 보존을 시험한다. KOLAS-001의 정답을 `{doc_id}:v{version}:{section_code}`로 찾을 수 있다. |
| KOLAS-003 | 완료 | PostgreSQL 원문 저장 · `app/ingestion/models/`, `repositories/` | 문서·절·참조가 한 트랜잭션으로 저장된다. 재적재해도 중복이 없고 구판과 현행판을 보존한다. 파일 순서와 관계없이 문서번호당 현행판이 하나다. |
| KOLAS-004 | 완료 | Qdrant 절 색인 · `app/core/embeddings.py`, `app/core/vector_store.py` | `bge-m3` dense/sparse 벡터와 버전·열람 필터용 메타데이터를 색인한다. 한 절을 두 번 색인해도 같은 UUID의 포인트 한 개로 조회된다. |
| KOLAS-005 | 완료 | 배치 적재와 복구 · `scripts/ingest_dir.py` | 가상 문서 디렉터리를 적재하고 재실행한 결과가 같다. Qdrant 반영이 중단된 경우 `--rebuild-qdrant`로 PostgreSQL에서 절 ID와 현행 상태를 복원한다. |
| KOLAS-006 | 완료 | 질문 경로·열람 권한 · `app/chat/schemas/`, `permission_filter.py`, `services/query_router.py` | 원 질문, 검색 문장, 문서번호, 절 번호, 비교값·단위를 구분한다. 번호로 지정한 원문은 직위별 권한과 현행 조건을 적용해 PostgreSQL에서 조회한다. 동일 질문을 `guest`와 `tester`로 검증한다. |
| KOLAS-007 | 완료 | 검색·리랭크 · `app/chat/services/retriever.py` | 두 검색에 현행·열람 조건을 먼저 적용한다. Qdrant dense/sparse 결과를 RRF로 합치고 PostgreSQL 원문을 결합한 뒤 `bge-reranker-v2-m3`로 후보 20개 중 최대 5개를 고른다. 정답 절 순위와 구판·권한 밖 후보 제외를 확인한다. |
| KOLAS-008 | 완료 | 모델 호출 · `app/core/llm.py`와 공통 Pydantic 출력 스키마 | 로컬(Ollama)과 OpenAI(`gpt-6-luna` 기준선 + 상위 모델 `gpt-6.2-sol` / `gpt-6.3-astra`)에 동일한 프롬프트·JSON Schema를 쓴다. 타임아웃, 동시 호출 제한, 파싱 실패를 검증한다. OpenAI 비교 요청은 벤치마크 설정과 전송이 허용된 가상 자료 조건을 모두 충족해야 한다. |
| KOLAS-009 | 완료 | 근거 게이트 · `app/chat/evidence_check.py` | 리랭크 점수와 모델의 충분성 판단을 확인한다. 인용 ID를 실제 전달한 후보에, 인용문을 해당 절의 저장 원문에 대조한다. 무근거는 `no_evidence`, 인용 불일치는 `quote_mismatch`로 처리하고 생성 답변을 차단한다. |
| KOLAS-010 | 완료 | 질의 API · `app/chat/routers/`, `app/chat/services/` | `POST /chat/ask`가 Pydantic 요청·응답과 `X-User-Role`을 사용한다. LangChain으로 세 경로를 연결하고, 빈 질문·요청 제한, 검증된 인용·응답 시간, 로컬 장애 시 원문 발췌를 통합 검증한다. |
| KOLAS-011 | 검증 대기 | 비교 화면 · `frontend/` | 직위와 질문을 선택하면 한 번 검색한 후보와 순서로 로컬(Ollama)·`gpt-6-luna`·상위 OpenAI 모델을 비교할 수 있다. 답변, 수치 판정, 확인된 인용 원문과 소요 시간을 표시한다. |
| KOLAS-012 | 완료 | 검색 실험 · 질문별 정답 절과 검색 평가 코드 | 같은 질문·정답으로 dense, 하이브리드, 리랭크 결과의 Hit@k·Recall@k·MRR·시간을 측정한다. 재작성 실험은 원 질문을 포함해 `none`, `rewrite`, `multi`를 비교한다. 결과로 모델 비교에 쓸 검색 설정을 고정한다. |
| KOLAS-013 | 완료 | 모델 품질 평가 · `scripts/benchmark_quality.py` | 허용된 가상 자료에서 질문별 후보와 순서, 프롬프트, 스키마, 근거 게이트를 고정한다. 로컬(Ollama) vs `gpt-6-luna` vs 상위 OpenAI 모델의 스키마·인용 통과율, 5개 유형별 정답률(무근거·권한 차단 포함), `--runs 3` 평균·최저 통과율, 고정 상위 모델 `LLM Judge`(`grounded`·`answers_question`), 문항별 승패·실패 원인 CSV, `P50/P95` 지연시간과 1,000건 예상 비용을 기록한다. |

## 문서 수령과 Windows 서버 검증

| 코드 | 상태 | 담당 작업과 주요 산출물 | 완료 기준 |
| --- | --- | --- | --- |
| KOLAS-014 | 완료 | 수령한 Markdown 일괄 투입 · 적재 CLI | 자료 수령 후 로컬에서 파일별 적재 결과를 확인한다. 원본과 적재본의 문서·개정·절 수, 표와 인용 원문을 대조한다. |
| KOLAS-015 | 검증 대기 | Windows 실행·내구도 평가 · `scripts/benchmark_durability.py` | 대상 서버에서 동시·연속 요청과 모델 지연 시 성공률, P95, VRAM·온도를 기록한다. 외부 데모 시 운영 환경의 API 문서·지표 경로 차단을 검증한다. KOLAS-013 품질 결과와 함께 기능별 로컬 모델 적용 범위를 결정한다. |

정식 인증, 관리자 CRUD, 규정 변경 알림과 업무 보고서 생성은 후속 제품 단계에서 다룬다.

## 현재 진행 요약 (2026-12-16 기준)

- **진행 현황**: 전체 15개 중 **13개 완료 (`KOLAS-001`~`010`, `012`~`014`)**, **2개 검증 대기 (`KOLAS-011`, `KOLAS-015`)** — Mac 개발 범위 구현 및 자동 테스트(**104개 전체 통과**) 완료.
- **로컬 실증 완료**: 수령 원고 25개(476절·표 185절·참조 1,249건) 전수 대조 적재(`KOLAS-014`), `bge-m3` + `bge-reranker-v2-m3` 검색 설정 고정(`evals/retrieval_config.json`), `ENV=prod` FastAPI + Caddy v2 8개 경로 `403` 차단 검증 완료.
- **다음 단계 (Windows RTX 3070 Ti 서버 이관 후 실측)**:
  1. [Windows 런북](../deploy/windows_runbook.md)에 따라 Ollama 환경변수 7종(`OLLAMA_CONTEXT_LENGTH=8192` 포함) 설정 후 `uvicorn --workers 1` · `caddy` · `cloudflared` 기동
  2. `scripts/benchmark_quality.py`로 로컬(`qwen2.5:7b`, `exaone3.5:7.8b`) vs OpenAI(`gpt-6-luna`, 상위 모델) 품질 실측 및 비교 화면(`KOLAS-011`) 확인
  3. `scripts/benchmark_durability.py`로 동시성·Soak·8K Stress·Failover·외부 터널 차단 실측 후 `evals/quality_report.json`과 병합해 기능별 로컬 모델 적용 범위 확정

## 인계 기록

### KOLAS-001 검증 자료

공개 접수 기준표의 1·2판과 내부 점검 절차서의 1판을 준비했다. 평가 질문 9건의 기대 결과는 답변 6건, 근거 없음 2건, 권한 거부 1건이다. [가상 문서](../tests/fixtures/kolas/documents/) · [질문과 정답](../tests/fixtures/kolas/questions.json)

- `Q-003`의 시료는 15 μm다. 공개 문서의 4.2절 상한이 구판 20 μm에서 현행판 10 μm로 바뀌어 어느 판을 인용했는지에 따라 판정이 달라진다.
- `Q-006`과 `Q-007`은 내부 문서의 4.2절 원문을 요청한다. 시험원은 열람할 수 있고 외부 체험 직위는 권한 거부 대상이다. 같은 절 번호가 공개 문서에도 있다.
- `Q-008`과 `Q-009`는 문서번호 없이 같은 점검 절차를 묻는다. 내부 문서를 읽을 수 있는 시험원에게는 근거가 있고, 공개 문서만 읽을 수 있는 직위에는 근거가 없다.

저장소 루트에서 `uv run --locked python -m unittest -v tests.test_kolas_fixtures`로 자료를 검증했다. 정답 절·원문 일치, 개정에 따른 판정 변화, 직위별 기대 결과를 확인하는 테스트 3개가 통과했다. [검증 테스트](../tests/test_kolas_fixtures.py)

`KOLAS-002`의 입력은 위 Markdown 디렉터리다. 반환된 절을 `gold_section_ids`로 찾아 `expected_quotes`를 원문에 대조한다. 표 행(`Q-004`)과 줄바꿈이 있는 인용(`Q-002`)도 같은 방식으로 확인한다.

### KOLAS-003 PostgreSQL 원문 저장

SQLAlchemy 2.0 ORM 모델(`documents`, `document_sections`, `document_references`), 적재용 Pydantic 스키마 및 결정적 키/해시 유틸리티, 단일 트랜잭션 저장소를 구현했다. [ORM 모델](../app/ingestion/models/document.py) · [적재 스키마](../app/ingestion/schemas/document.py) · [저장소](../app/ingestion/repositories/document_repository.py)

- `documents`에 `UNIQUE(doc_id, version)` 제약과 현행판 부분 유니크 인덱스(`UNIQUE(doc_id) WHERE is_current = true`)를 적용했다.
- `DocumentRepository.save_document()`는 문서·절·참조를 단일 트랜잭션으로 저장하며 중간 오류 시 구판 `is_current` 변경까지 포함해 전체 롤백한다.
- 동일 `(doc_id, version)` 재적재 시 개행(`\r\n → \n`) 정규화 후 SHA-256 `content_hash`를 비교해 변경 없으면 `unchanged`로 중복 없이 보존하고, 내용 변경 시 `updated`로 하위 절·참조를 원자적으로 교체한다.
- 적재 순서(`v1→v2`, `v2→v1`, `v2→v1→v3`)와 무관하게 `doc_id`당 최고 버전 1건만 `is_current=True`로 유지하며, 강등된 구판 목록(`demoted_versions`)과 `section_ids`를 `SaveDocumentResult`로 반환해 `KOLAS-005` Qdrant 동기화에 바로 활용할 수 있다.
- `get_current_section()`, `get_sections_by_ids()`, `list_sections_with_document()` 조회 메서드를 제공해 `KOLAS-005`~`007`에서 바로 사용할 수 있다.

검증 결과:
- SQLite 인메모리: `uv run --locked python -m unittest -v tests.test_ingestion_repository` — 11개 테스트 통과
- 실제 PostgreSQL 17(`psycopg`): `TEST_DATABASE_URL="postgresql+psycopg://kolas:kolas@127.0.0.1:55432/kolas" uv run --locked python -m unittest -v tests.test_ingestion_repository` — 11개 테스트 통과 [검증 테스트](../tests/test_ingestion_repository.py)

### KOLAS-002 Markdown 파서

`parse_markdown_file(path)`는 KOLAS-003 저장소에 바로 넣을 수 있는 `ParsedDocumentInput`을 반환한다. [파서](../app/ingestion/services/markdown_parser.py) · [검증 테스트](../tests/test_markdown_parser.py)

- 본문 없는 상위 제목(`## 4. 접수 기준`)은 절로 만들지 않고 제목 경로에만 남긴다. 번호 없는 하위 제목은 상위 절 원문에 포함하고, 그 밖의 번호 없는 제목은 `u1`, `u2`를 쓴다.
- 1,500자를 넘는 절은 문단 경계에서 `4.2#1`, `4.2#2`로 나눈다. `KOLAS-006`의 직접 조회는 `4.2` 요청 때 분할 조각도 함께 찾아야 한다. 현재 `get_current_section()`은 정확히 일치하는 절 번호만 조회한다.
- 한 문서에서 절 번호가 중복되거나(부록에서 번호를 다시 시작하는 경우 등) 헤더가 깨졌으면 `MarkdownParseError`로 거부한다. `KOLAS-014`에서 수령 문서로 확인한다.
- 헤더의 YAML을 읽기 위해 `pyyaml`을 의존성에 추가했다.
- 문서번호는 `MP-K-01` 형식도 읽는다. 개정번호 `Rev.NN`은 버전 `NN + 1`로 저장하며(Rev.00 → 1), 파일명과 본문 표의 번호가 다르면 거부한다. 수령한 원고 25개가 모두 파싱됨을 확인했다. 질문 라우터(`app/chat/services/query_router.py`)도 파서의 `DOC_ID_PATTERN`을 함께 쓴다.

검증 결과: `uv run --locked python -m unittest discover -s tests -t .` 28개 테스트 통과. 가상 문서 3개를 SQLite 저장소에 두 번 저장해 두 번째가 모두 `unchanged`임을 확인했다.

### KOLAS-004 Qdrant 절 색인

`get_embedder()`는 `bge-m3`로 dense(1024차원)·sparse 벡터를 만들고, `ensure_collection()`과 `index_sections()`는 `kolas_sections` 컬렉션에 저장한다. [임베딩](../app/core/embeddings.py) · [벡터 저장소](../app/core/vector_store.py) · [검증 테스트](../tests/test_vector_store.py)

- 포인트 ID는 `uuid5(NAMESPACE_URL, section_id)`라서 같은 절을 다시 색인하면 덮어쓴다. payload에는 필터·식별 필드만 두고 원문은 저장하지 않는다.
- `bge-m3` 입력 길이는 8192 토큰이다. 라이브러리 기본값 512는 큰 표가 있는 절의 뒷부분을 자른다.
- 첫 실행은 모델을 내려받는다(이 Mac에서 내려받기와 읽기에 약 5분 30초).

검증 결과:
- `uv run --locked python -m unittest -v tests.test_vector_store` — 4개 테스트 통과(Qdrant 메모리 모드, 가짜 임베딩)
- 실제 `bge-m3`(CPU)와 Qdrant 서버(Docker): 절 21개를 두 번 색인해 포인트 21개 유지, payload 인덱스 6개 생성, 1,252토큰 절의 뒷부분이 sparse 벡터에 반영됨을 확인했다.

### KOLAS-006 질문 경로·열람 권한

질의 요청·라우팅·직접 조회·공통 출력 Pydantic 스키마, 직위별 열람·행동 권한 매핑과 Qdrant 사전 필터, 질문 라우터 및 번호 지정 직접 조회를 구현했다. [채팅 스키마](../app/chat/schemas/chat.py) · [권한 필터](../app/chat/permission_filter.py) · [질문 라우터](../app/chat/services/query_router.py)

- `route_question()`은 `ChatAskRequest`로 앞뒤 공백·빈 질문·500자 제한을 검증하고, 원 질문(`original_question`), 검색 문장 목록(`search_queries`, 원 질문 우선 포함), 문서번호(`doc_id`/`doc_ids`), 절 번호(`section_code`), 비교값·단위(`comparison_target`/`comparison_targets`)를 구분해 `direct_lookup` / `threshold_compare` / `reg_qa`로 분기한다.
- `permission_filter.py`는 시스템 설계 8.1절의 7개 직위별 `read`/`action` 권한을 분리 관리하며, 알 수 없는 직위는 `InvalidRoleError`로 차단한다. `build_qdrant_permission_filter()`는 `is_current=True`와 `required_permission IN user_read_permissions`를 Qdrant 검색 전 필터로 강제한다.
- `execute_direct_lookup()`은 현행 문서 존재 확인 후 열람 권한을 먼저 검증해(권한 없으면 절 존재 여부나 본문을 노출하지 않고 `permission_denied` 반환), 권한이 확인되면 `DocumentRepository.get_current_sections_by_code()`로 분할 절(`4.2#1`, `4.2#2`)까지 숫자 순으로 함께 조회한다.

검증 결과:
- 전체 통합 테스트: `uv run --locked python -m unittest discover -s tests -v` — 50개 통과 (`KOLAS-006` 신규 10개 포함, `questions.json` 9문항 경로 일치, `guest` vs `tester` 동일 질문 검증, 분할 절 조회, Qdrant 메모리 필터 검증)
- 실제 PostgreSQL 17(`psycopg`): `TEST_DATABASE_URL="postgresql+psycopg://kolas:kolas@127.0.0.1:55433/kolas" uv run --locked python -m unittest -v tests.test_query_router_and_permissions` — 10개 통과 [검증 테스트](../tests/test_query_router_and_permissions.py)

### KOLAS-005 배치 적재와 복구

`uv run python scripts/ingest_dir.py <디렉터리>`로 적재하고, `uv run python scripts/ingest_dir.py --rebuild-qdrant`로 색인을 복구한다. [적재 CLI](../scripts/ingest_dir.py) · [검증 테스트](../tests/test_ingest_dir.py)

- 전체 파일을 먼저 파싱한다. 파싱 오류가 있거나 같은 `(doc_id, version)`이 두 파일에 있으면 저장하지 않는다. 저장은 배치 전체가 한 트랜잭션이다.
- Qdrant는 적재한 문서번호의 전 판본을 PostgreSQL에서 다시 읽어 덮어쓰고, 원본에 없는 절의 포인트를 지운다. 변경이 없는 문서도 다시 임베딩하므로 `KOLAS-014`에서 적재 시간을 확인한다.
- `--rebuild-qdrant`는 컬렉션을 삭제하고 다시 만든다. 재구축 중에는 검색 결과가 비거나 일부만 나온다. PostgreSQL에 절이 없으면 삭제하지 않는다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 50개 통과 (`KOLAS-005` 신규 8개 포함)
- 실제 PostgreSQL 17, Qdrant 서버(Docker), `bge-m3`(CPU): 가상 문서 3개·절 11개를 적재했다. 재실행 후와 컬렉션 삭제 뒤 재구축 후의 포인트 ID·payload가 최초 적재와 같았다.

### KOLAS-007 검색·리랭크

Qdrant dense·sparse RRF 검색, PostgreSQL 원문 결합·이중 권한 검증, `bge-reranker-v2-m3` 리랭크를 구현했다. [검색기](../app/chat/services/retriever.py) · [리랭커](../app/core/embeddings.py) · [검증 테스트](../tests/test_retriever.py)

- `search_section_ids()`는 Qdrant `prefetch`(dense + sparse, 각 `CANDIDATE_LIMIT=20`)에 `is_current=True`와 `required_permission` 필터를 먼저 적용해 RRF로 합친다. 질문에 문서번호가 있으면 해당 문서 후보를 최대 `NAMED_DOC_LIMIT=10`건 우선 배정한다.
- `retrieve()`는 `DocumentRepository.get_searchable_sections()`로 PostgreSQL에서 현행·열람 권한을 한 번 더 확인한 뒤 `BgeReranker`(`BAAI/bge-reranker-v2-m3`, `normalize=True`)로 채점해 상위 `TOP_K=5`건의 `RetrievedSection`을 반환한다.
- 색인 반영이 지연된 구판이나 권한 밖 문서는 리랭커 입력 단계에 도달하지 않는다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -v` — 전체 50개 통과 (`KOLAS-007` 신규 4개 포함: 구판·권한 밖 제외, 리랭크 순위·Top-5, 색인 불일치 시 DB 재검증, 명시 문서번호 우선 후보 확보)
- 호출 형태는 `retrieve(session, client, embedder, reranker, route_question(질문), 직위)`다. 알 수 없는 직위는 `InvalidRoleError`로 거부한다.
- 이후 전체 테스트는 52개 통과했다.
- 실제 `bge-m3`·`bge-reranker-v2-m3`(CPU), Qdrant 메모리 모드, SQLite: 검색 경로 질문(`Q-002`, `003`, `004`, `008`)의 정답 절이 모두 1위(점수 0.87~0.998)였다. 근거 없음·권한 밖 질문(`Q-005`, `009`)의 최고 점수는 0.014 이하였다. 모델을 읽은 뒤 검색·리랭크는 질문당 0.6~1.6초였다.
- 직접 조회 질문(`Q-001`, `006`)은 검색기에 넣으면 정답이 2위다. `KOLAS-010`에서 `direct_lookup` 경로는 `execute_direct_lookup()`으로 처리한다.
- 가상 문서의 절이 11개라 후보 20개 제한과 순위 품질은 이 자료로 판단하기 어렵다. 임계값과 검색 설정은 `KOLAS-012`에서 확정한다.

### KOLAS-009 근거 게이트

4중 근거 게이트와 로컬 LLM 장애 시 안전 발췌 폴백을 구현했다. [근거 게이트](../app/chat/evidence_check.py) · [검증 테스트](../tests/test_evidence_check.py)

- **1단계 (`filter_candidates_by_threshold`)**: 리랭크 점수가 `RERANK_THRESHOLD`(기본 `0.35`) 미만인 후보를 제거한다. 남는 후보가 없으면 LLM 호출 없이 즉시 `no_evidence`를 반환한다.
- **2단계 (`verify_answer_evidence`)**: `LLMAnswerSchema`와 `LLMResult` 입력을 모두 수용한다. `has_sufficient_evidence=False`이면 모델 생성 답변·비교·인용을 버리고 `no_evidence`를 반환하고, `True`인데 본문이나 인용이 비어 있으면 `quote_mismatch`로 차단한다.
- **3단계**: 인용 `section_id`가 1단계를 통과해 LLM에 실제 전달된 후보 풀에 존재하는지와 `doc_id`·`section_code` 일치 여부를 검증한다. 분할 절(`4.2#1`)에 기본 번호(`4.2`)를 적은 경우 서버 후보 메타데이터(`4.2#1`)로 정규화한다.
- **4단계 (`quote_matches_content`)**: `\r\n`→`\n` 및 연속 공백 정규화 후 최소 8자 이상의 `quote`가 저장 원문(`content` 또는 별도 전달된 `stored_contents`)의 부분문자열인지 검사한다. 마크다운 표 파이프 공백 차이는 보수적으로 허용하되 수치·코드 조작 등 환각 문장은 전면 차단(`quote_mismatch`, `answer=None`, `comparison=None`, `citations=[]`)한다.
- **안전 폴백 (`build_extractive_fallback`)**: 로컬 LLM 실패 시 임계값을 통과한 후보 원문 발췌만 `extractive_fallback`으로 반환한다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -v` — 전체 69개 통과 (`KOLAS-009` 신규 7개 테스트 및 `questions.json` 답변 가능 6문항 전체 통과 포함)

### KOLAS-011 비교 화면

`frontend/`의 정적 화면과 `POST /chat/compare`를 구현했다. 개발 서버에서는 `http://127.0.0.1:8000/ui/`로 연다. [화면](../frontend/index.html) · [비교 서비스](../app/chat/services/compare.py) · [검증 테스트](../tests/test_compare.py)

- 검색·리랭크는 질문당 한 번이며, 임계값을 넘은 후보를 같은 순서로 `local`·`openai`·`openai_upper`에 전달한다. 답변과 인용은 근거 게이트를 통과한 것만 표시한다.
- `direct_lookup` 질문은 모델을 부르지 않고 PostgreSQL 원문을 보여 준다. 로컬 모델 장애는 원문 발췌로, 클라우드 전송 조건 미충족은 `전송 차단`으로 표시한다.
- `X-User-Role`은 화면에서 고르는 값이고 요청 제한이 없다. `BENCHMARK_ALLOW_CLOUD=true`인 서버를 터널로 외부에 열지 않는다(요청마다 OpenAI를 두 번 호출한다).

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 76개 통과 (`KOLAS-011` 신규 7개 포함)
- 브라우저: 실제 `bge-m3`·리랭커, 메모리 DB, 가짜 모델 답변으로 비교·직접 조회·권한 거부 화면을 확인했다.
- **남은 확인:** 실제 Ollama와 OpenAI 모델 연동, 좁은 화면 배치, Caddy 경유 `/api/` 경로. 확인 뒤 상태를 `완료`로 바꾼다.

### KOLAS-012 검색 실험

`dense` / `sparse` / `hybrid` 검색 모드와 `use_rerank` 토글, 다중 검색 문장 RRF 결합, 클라우드 전송 정책을 따르는 질문 재작성(`none` / `rewrite` / `multi`), 검색 평가 엔진과 CLI를 구현했다. [검색기](../app/chat/services/retriever.py) · [질문 재작성](../app/chat/services/query_rewrite.py) · [검색 평가](../app/chat/services/retrieval_eval.py) · [실험 CLI](../scripts/eval_retrieval.py) · [검증 테스트](../tests/test_retrieval_eval.py)

- `retriever.py`는 `search_mode`(`dense`·`sparse`·`hybrid`), `use_rerank`, 다중 `routed.search_queries` RRF 결합을 하위 호환되게 지원한다.
- `query_rewrite.py`와 `LLMGateway.rewrite_queries()`는 `rewrite`(원 질문 + 최대 1개), `multi`(원 질문 + 최대 3개)에서 항상 원 질문을 첫 검색 문장으로 포함하며, 클라우드 호출 시 `BENCHMARK_ALLOW_CLOUD=true`와 가상 평가 질문 일치 여부를 모두 검증하고 로그에는 원문 대신 모드·후보 수·소요 시간만 남긴다.
- `scripts/eval_retrieval.py`는 `evals/retrieval_history.csv`(누적 이력), `evals/retrieval_compare.csv`(방식별 문항 단위 순위·재현율·승패), `evals/retrieval_config.json`(`KOLAS-013`용 고정 검색 설정)을 출력한다.

실측 결과 (`uv run --locked python scripts/eval_retrieval.py --k 5 --out-dir evals`, 실제 `bge-m3`·`bge-reranker-v2-m3` CPU, 가상 문서 검색 경로 6문항):
- `dense`: Hit@5 100%, MRR 1.000, Recall@5 100%, 평균 0.431s (답변 최저 0.645 vs 무근거 최고 0.608 → 임계값 분리 불가)
- `hybrid`: Hit@5 100%, MRR 1.000, Recall@5 100%, 평균 0.372s (RRF 1위 점수 1.000 고정 → 임계값 분리 불가)
- `hybrid+rerank`: Hit@5 100%, MRR 1.000, Recall@5 100%, 평균 2.093s (답변 최저 **0.872** vs 무근거 최고 **0.014**, 권한 유출 0건)
- 가상 문서 기준 `KOLAS-013` 고정 검색 설정: **`hybrid+rerank` (`search_mode="hybrid"`, `use_rerank=True`, `rewrite_mode="none"`, `top_k=5`, 권장 `RERANK_THRESHOLD=0.44`)** ([고정 설정](../evals/retrieval_config.json)). 수령 문서(25개+) 적재 후 `--with-rewrite`로 `rewrite`·`multi`의 지연 대비 효과를 재측정한다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -v` — 전체 87개 통과 (`KOLAS-012` 신규 4개 테스트 포함)

### KOLAS-010 질의 API

`POST /chat/ask`는 `{"question": ...}`와 `X-User-Role` 헤더(기본 `guest`)를 받아 `ChatAskResponse`를 반환한다. [LangChain 체인](../app/chat/services/ask.py) · [라우터](../app/chat/routers/ask.py) · [요청 제한](../app/chat/routers/rate_limit.py) · [검증 테스트](../tests/test_ask.py)

- `direct_lookup`은 모델 없이 원문을 반환한다. 나머지 경로는 검색·리랭크, 임계값, 모델, 근거 게이트 순이며 후보가 없으면 모델을 호출하지 않는다.
- 모델 호출이 실패하면(타임아웃, 연결 실패, 파싱 실패, 클라우드 전송 차단) 다른 공급자로 우회하지 않고 `extractive_fallback`으로 원문 발췌를 반환한다.
- IP당 분당 10회(`RATE_LIMIT_PER_MINUTE`)를 넘으면 429와 `outcome="rate_limited"`를 반환한다. `/chat/compare`에는 제한을 걸지 않았다.
- `ChatAskResponse`에 `message` 필드를, 의존성에 `langchain-core`를 추가했다. LangSmith 추적은 체인에서 끈다.
- 남은 확인: `LLM_PROVIDER=openai`와 `BENCHMARK_ALLOW_CLOUD=true`를 함께 켜면 `generate_answer()`는 절이 가상 문서인지만 검사하고 질문 원문은 검사하지 않는다. 임의의 사용자 질문이 OpenAI로 전송될 수 있다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 87개 통과 (`KOLAS-010` 신규 7개 포함, `questions.json` 9문항의 경로·결과·인용 ID 일치, 모델은 가짜)
- 실제 PostgreSQL·Qdrant 서버(Docker), `bge-m3`·리랭커(CPU), uvicorn: 9문항의 경로가 일치하고 직접 조회·권한 거부·근거 없음 결과가 기대와 같았다. 모델 서버가 없어 답변 대상 4건은 정답 절을 첫 발췌로 `extractive_fallback`이 됐다. 11번째 요청은 429였다. 모델 로딩 뒤 응답은 1.5~3초(모델 실패 포함)였다.
- 실제 Ollama·OpenAI 답변이 근거 게이트를 통과하는지는 확인하지 않았다.

### KOLAS-008 모델 호출

`LLMGateway.generate_answer(routed, sections, target=...)`는 `local`·`openai`·`openai_upper`에 같은 프롬프트와 `LLMAnswerSchema`를 보낸다. 로컬은 Chat Completions, OpenAI는 Responses API를 쓴다. [게이트웨이](../app/core/llm.py) · [검증 테스트](../tests/test_llm.py)

- `LLMAnswerSchema`와 하위 모델은 모든 필드가 필수이고 추가 필드를 금지한다.
- 답변 생성의 클라우드 전송은 `BENCHMARK_ALLOW_CLOUD=true`, 기밀 아님, 모든 후보 절이 `tests/fixtures/kolas/documents/`의 절과 일치할 때만 허용한다. 질문 원문은 검사하지 않는다(`KOLAS-010`의 남은 확인).
- Windows 서버의 Ollama 컨텍스트가 4K이면 긴 후보 5개가 잘릴 수 있다. `KOLAS-015`에서 `OLLAMA_CONTEXT_LENGTH=8192` 설정을 확인한다.

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 87개 통과
- Ollama 컨테이너의 `qwen2.5:0.5b`: 공통 JSON Schema를 받아 스키마에 맞는 출력을 반환했다. 답변 품질은 평가하지 않았다.
- **확인하지 않음:** 실제 OpenAI 호출(모델 이름 `gpt-6-luna`·`gpt-6.2-sol`, `reasoning.effort="none"` 수용 여부), 기본 로컬 모델 `qwen2.5:7b`.

### KOLAS-013 모델 품질 평가

`evals/retrieval_config.json`의 고정 검색 설정으로 질문별 후보와 순서를 1회만 확정(`prepare_cases`)한 뒤 로컬(Ollama)·`gpt-6-luna`·상위 OpenAI 모델을 동일 조건에서 비교하는 품질 평가 엔진, 고정 상위 모델 `LLM Judge`, 벤치마크 CLI를 구현했다. [품질 평가](../app/chat/services/quality_eval.py) · [LLM 게이트웨이](../app/core/llm.py) · [평가 CLI](../scripts/benchmark_quality.py) · [검증 테스트](../tests/test_quality_eval.py)

- **후보·조건 고정**: `prepare_cases()`가 `direct_lookup`·검색·리랭크·임계값(`retrieval_config.json`) 결과를 질문당 한 번 확정해 모든 모델과 `--runs N`(기본 3회) 반복에 동일한 후보와 순서를 전달한다.
- **3단계 채점 & 5개 유형 집계**: 1단계(`schema`, `source_acc`) → 2단계(`quote_pass`, `permission_pass`, `rule`: 기대 outcome·수치 비교 판정/범위·표 핵심 코드) → 3단계(1~2단계 통과 답변만 고정 상위 OpenAI 모델 `effort="medium"`으로 `grounded`·`answers_question` 채점)를 수행하고 5개 군(`general`, `threshold`, `table`, `no_evidence`, `permission`) 정답률과 `--runs` 평균·최저 통과율을 집계한다.
- **클라우드 전송 보안 & 비용 분리**: `LLMGateway.judge_answer()`는 `BENCHMARK_ALLOW_CLOUD=true`, 가상 평가 질문 일치, 가상 문서 절 일치·비기밀 조건을 모두 검사한다. `P50/P95` 지연시간과 1,000건 예상 비용(`cost_per_1k_usd`, 비캐시/캐시 입력·출력 단가 적용, 로컬 `$0`)을 산출하며 심판 비용은 `judge_total_cost_usd`로 분리해 후보 모델 비용을 왜곡하지 않는다.
- **산출물**: `evals/quality_history.csv`(누적 요약), `evals/quality_compare.csv`(문항별 모델 승패 `▲/▼/=` 및 실패 사유), `evals/quality_failures.csv`(실패 단계·원인 상세), `evals/quality_report.json`(전체 상세).
- 실행 예: `BENCHMARK_ALLOW_CLOUD=true uv run --locked python scripts/benchmark_quality.py --targets local,openai,openai_upper --runs 3 --with-judge`

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 전체 92개 통과 (`KOLAS-013` 신규 4개 테스트 포함: 후보 순서 고정, 3단계 채점·`--runs 3` 변동성·5개 유형·CSV/JSON 출력, 표 코드/권한 유출/클라우드 차단, `judge_answer()` strict 스키마·`medium` effort·클라우드 정책, 캐시 토큰 포함 단가 계산)
- 실제 `bge-m3`·`bge-reranker-v2-m3`(CPU) + `evals/retrieval_config.json`(`threshold=0.44`) CLI 종단간 스모크: 비LLM 5문항(`direct_lookup` 3건·무근거 2건) 100% 통과 및 권한 유출 0건, 로컬 미기동 시 `error`(클라우드 우회 없음), `BENCHMARK_ALLOW_CLOUD=false` 시 클라우드 `blocked`와 CSV/JSON 4종 생성을 확인했다.
- **남은 확인:** 실제 Ollama(`qwen2.5:7b`·`exaone3.5:7.8b`)와 OpenAI API(`OPENAI_API_KEY` + `BENCHMARK_ALLOW_CLOUD=true`) 연동 실측은 모델 서버·키가 준비된 환경에서 위 명령으로 실행해 `evals/`에 실측 결과를 기록한다.

### KOLAS-014 수령한 Markdown 일괄 투입

`/Volumes/ssd/kolas_PoC/원고_md`의 수령 원고 25개(`1단계_질의응답` 2개 · `2단계_주기알림_규정최신화` 22개 · `3단계_보고서초안_의뢰분류` 1개)를 로컬 PostgreSQL 17 + Qdrant(Docker) + `bge-m3`(CPU)에 일괄 적재하고 원본 대비 전수 대조를 완료했다. [적재·검증 CLI](../scripts/ingest_dir.py) · [개발 Compose](../docker-compose.dev.yml) · [검증 테스트](../tests/test_ingest_dir.py)

- **원본 vs 적재본 전수 대조 (`--verify` / `--verify-only`)**: 문서 25개(`M` 1 · `MP` 9 · `MPI` 6 · `MPIR` 9 / `internal` 19 · `confidential` 6), 절 **원본 476 / DB 476 / Qdrant 476**(분할절 6개 포함), 표 포함 절 **185개**(표 행 **1,374건** `quote_matches_content` 검증), 참조 **1,249건** 모두 일치했으며 **불일치 문서 0건**, Qdrant payload 내 원문 노출 0건이었다.
- **적재 시간 확인 및 재적재 최적화**:
  - 최초 전량 적재(476절 `bge-m3` CPU 임베딩 + Qdrant upsert + 전수 대조): **317.11초** (약 5분 17초)
  - `KOLAS-005` 인계 사항을 반영해 `unchanged` 문서 중 Qdrant 포인트 수·payload가 이미 PostgreSQL과 일치하는 문서는 재임베딩을 건너뛰도록 개선했다(불일치 시 자동 재색인). 최적화 후 25개 원고 재실행 + `--verify` 소요 시간: **0.27초** (476절 skip, 불일치 0건).
- **로컬 환경**: `docker-compose.dev.yml`(`kolas-postgres-dev`, `kolas-qdrant-dev`, `127.0.0.1` 루프백 바인딩)에 25개 원고 전량이 적재되어 있다.

검증 결과:
- `uv run --locked python scripts/ingest_dir.py "/Volumes/ssd/kolas_PoC/원고_md" --verify` — 25/25 `[OK]` (최초 317.11초, 재실행 0.27초)
- `uv run --locked python -m unittest discover -s tests -v` — 전체 104개 통과 (`test_ingest_dir` 검증·스킵 신규 2개 포함)

### KOLAS-015 Windows 실행·내구도 평가 및 운영 경로 차단

운영 환경(`ENV=prod`) API 문서·지표 이중 차단, Windows 배포용 `deploy/Caddyfile`·실행 런북, 내구도 벤치마크·노출 검증 CLI를 구현했다. [앱 시작점](../app/main.py) · [설정](../app/core/config.py) · [Caddy 설정](../deploy/Caddyfile) · [Windows 런북](../deploy/windows_runbook.md) · [내구도 CLI](../scripts/benchmark_durability.py) · [보안 테스트](../tests/test_prod_hardening.py) · [내구도 테스트](../tests/test_benchmark_durability.py)

- **운영 이중 차단 (`ENV=prod` + Caddy)**:
  - `app/main.py`의 `create_app()`은 `ENV=prod`에서 `docs_url=None`, `redoc_url=None`, `openapi_url=None`으로 Swagger/OpenAPI와 개발용 `/ui` 마운트를 끄고, `/metrics*`는 로컬 루프백(`127.0.0.1`/`::1`) 직접 스크랩만 허용하고 프록시 헤더(`CF-Connecting-IP`, `X-Forwarded-For`, `Forwarded`) 동반 또는 외부 IP 요청은 `403`으로 차단한다.
  - `deploy/Caddyfile`은 `bind 127.0.0.1`로 루프백에 바인딩하면서 Cloudflare Quick Tunnel의 임의 `Host` 헤더(`*.trycloudflare.com`)를 허용한다. Caddy v2 지시어 우선순위(`handle`이 `respond`보다 먼저 실행)로 인해 `/metrics`·`/docs`가 SPA `200`으로 떨어지지 않도록 `handle @blocked { respond 403 }`로 8개 경로(`/metrics*`, `/docs*`, `/redoc*`, `/openapi.json` 및 `/api/*` 우회 경로)를 1차 `403` 차단한다.
- **내구도 벤치마크 (`scripts/benchmark_durability.py`)**:
  - **환경 점검 (`--check-ollama-env`)**: Windows Ollama 필수 환경변수 7종(`OLLAMA_HOST`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_KEEP_ALIVE=30m`, `OLLAMA_NUM_PARALLEL=2`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_CONTEXT_LENGTH=8192`)과 `/api/ps` 모델 컨텍스트(`>= 8192`)를 검증한다.
  - **외부 노출 검증 (`exposure`)**: `caddy`(8개 차단 경로 `403` + `/api/health` `200`)와 `fastapi_prod`(문서 `404`, 외부 헤더 `/metrics` `403`, `/health` `200`) 모드를 지원한다.
  - **3대 내구도 시나리오**: `concurrency`(단계별 동시성 `1→2→5→10→20` 성공률·폴백률·P50/P95·포화 임계치, 가상 사용자 IP 분산 및 `--single-ip` Rate Limit 검증), `soak`(200회 연속 가동, 초반 vs 후반 P50 발열 스로틀링 변화율, `nvidia-smi` GPU 온도·전력·VRAM 및 서버 PID RSS 누수 감지), `stress`(8K 컨텍스트 대형 표 반복 투입 OOM 확인)·`failover`(모델 지연/중단 시 HTTP 200 `extractive_fallback` 원문 인용 반환 및 `/health` 생존 확인).
  - **산출물 및 결정 리포트**: `evals/durability_summary.json`, `evals/durability_requests.csv`, `evals/durability_telemetry.csv`, `evals/durability_decision_report.md`(`--quality-summary evals/quality_report.json` 지정 시 `KOLAS-013` 품질 표와 설계 11.4절 의사결정 매트릭스를 함께 기록).

검증 결과:
- `uv run --locked python -m unittest discover -s tests -t .` — 전체 104개 통과 (`KOLAS-015` 신규 11개 포함: `test_prod_hardening` 4개 + `test_benchmark_durability` 7개)
- 실제 `ENV=prod` uvicorn + `caddy:2-alpine`(Docker) 종단간 검증: `caddy validate` 통과, `Host: demo-test.trycloudflare.com`으로 `/` `200`, 차단 대상 8개 경로(`/metrics`, `/docs`, `/redoc`, `/openapi.json`, `/api/metrics`, `/api/docs`, `/api/redoc`, `/api/openapi.json`) 전부 `403`, `/api/health` `200`, FastAPI 직접 로컬 `/metrics` `200`·프록시 헤더 동반 `/metrics` `403`·`/docs` `404`를 확인했다.
- **남은 확인 (Windows RTX 3070 Ti 서버 실측):** [Windows 런북](../deploy/windows_runbook.md)에 따라 대상 Windows 서버에서 Ollama 환경변수 7종(`OLLAMA_CONTEXT_LENGTH=8192`) 등록 후 `exposure,concurrency,soak`, `stress`, `failover` 실측과 Cloudflare Quick Tunnel 외부 노출 확인을 실행하고, `KOLAS-013` 실측 결과(`evals/quality_report.json`)와 병합해 최종 적용 범위를 확정한 뒤 상태를 `완료`로 바꾼다.


