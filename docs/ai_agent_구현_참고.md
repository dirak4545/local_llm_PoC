# KOLAS RAG의 ai_agent 구현 참고

참고 레포의 `day20`이 반영된 [ai_agent 커밋 `1249d28`](https://github.com/dirak4545/ai_agent/commit/1249d2812323d4001536e6846ffe59dce950f7c4)을 기준으로 정리했다. KOLAS 쪽 범위와 저장소 설계는 [시스템 설계](시스템_설계.md)의 1.0절, 5~8절, 10~11절을 따른다. 아래 KOLAS 흐름은 구현 기준이며, 현재 코드에서 동작하는 API는 `/health`와 `/metrics`다.

## 질문 구조화와 재작성

`ai_agent`의 `AskRequest`는 Pydantic으로 질문 길이와 `k` 범위를 검증한다. LCEL의 첫 단계에서 질문을 `strip()`하고 공백만 남으면 중단한다. `rewrite`는 모델이 바꾼 검색 문장 하나를 원문에 추가한다. `multi`는 `with_structured_output(SearchQueries)`로 받은 `queries: list[str]`에서 기본 최대 3개를 원문에 추가한다. 각 검색 문장을 `abatch()`로 처리하고 RRF로 결과를 합친다. `condense_question()`은 최근 대화로 후속 질문을 독립 문장으로 만드는 별도 함수다. 이 커밋의 `/ask`는 단건 질의이며 기본 설정은 `SEARCH_MODE=vector`, `QUERY_REWRITE=none`이다. [요청](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/routers/ask.py#L18) · [질문 재작성](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/rewrite.py) · [검색 연결](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/chain.py#L25) · [기본 설정](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/config.py#L22)

KOLAS에서는 `app/chat/schemas/`에서 `POST /chat/ask`의 요청을 받고, 앞뒤 공백 제거 후 빈 질문을 요청 오류로 처리한다. 서비스는 원 질문과 검색 문장 목록을 구분하고, 질문에 나온 문서번호·절 번호·비교값을 보존한다. 경로는 시스템 설계 7.1절을 따른다.

| 경로 | 처리 |
| --- | --- |
| `direct_lookup` | 문서번호와 절을 특정한 원문 요청은 권한과 현행 버전을 확인해 PostgreSQL에서 조회한다. |
| `threshold_compare` | 검색으로 기준을 찾고 질문의 비교값과 단위를 보존한다. 구조화 답변에 비교 결과와 근거 절을 담는다. |
| `reg_qa` | 현행·열람 권한 필터를 포함한 하이브리드 검색과 리랭크를 거쳐 근거 기반 답변을 생성한다. |

기준선은 원 질문으로 검색한다. `rewrite`와 `multi`는 검색 평가에서 효과와 추가 시간을 확인한 뒤 적용한다. 재작성 경로에서도 원 질문을 검색 후보에 포함한다. 대화 문맥이 필요해지면 `condense`를 별도 단계로 평가한다. 질문 재작성 역시 `app/core/llm.py`의 전송 정책을 적용하고, 질문 전문 대신 모드·후보 수·소요 시간을 기록한다.

## LangChain 체인과 구조화 답변

`ai_agent`는 `RunnableLambda(clean_question)`과 `RunnablePassthrough.assign()`으로 `question → docs → messages → answer`를 구성하고, FastAPI에서 `ainvoke()`로 호출한다. 각 단계의 결과가 체인 상태에 남아 답변과 검색 근거를 함께 반환할 수 있다. 생성기는 `ChatOpenAI.with_structured_output(ChatAnswer, include_raw=True)`로 `answer`, `category`, `found_in_rules`, `sources`를 파싱하고 원본 응답에서 토큰 사용량을 수집한다. `/ask`는 모델이 인용한 `sources`와 검색한 `contexts`를 각각 반환한다. 출처 검사 실패는 경고 로그로 처리한다. [LCEL 체인](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/chain.py#L47) · [모델 출력 스키마](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/schemas.py#L9) · [모델 호출](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/llm.py#L15) · [응답 조립](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/routers/ask.py#L56)

KOLAS에서는 `app/chat/routers/`가 요청 검증과 응답 변환을 맡고, `app/chat/services/`가 LangChain의 Runnable로 검색, 프롬프트 조립, 구조화 생성, 근거 검증을 연결한다. 체인에서 모델이 받은 후보 목록과 순서를 유지하고 프롬프트에 각 후보의 `section_id`와 원문을 함께 넣는다. 모델 호출은 시스템 설계 8.2절의 `app/core/llm.py`를 경유한다. LangChain 체인에는 이 게이트웨이를 호출하는 단계를 두고, 공급자별 설정과 오류 처리는 게이트웨이에 둔다.

모델 출력의 공통 JSON Schema는 시스템 설계 7.3절의 `has_sufficient_evidence`, `answer`, `comparison`, `citations`를 사용한다. `comparison`은 `threshold_compare`에서 `target_value`, `standard_range`, `judgment`를 담고 일반 규정 질문에서는 `null`을 사용한다. 각 인용은 `section_id`, `doc_id`, `section_code`, `quote`를 포함한다. API는 검증을 마친 인용과 서버가 측정한 응답 시간을 모델 비교 화면에 제공한다.

1. 리랭크 점수가 임계값 이상인 후보가 없으면 `no_evidence`로 종료한다.
2. 충분성 판단과 답변 생성을 한 번의 구조화 호출로 처리한다. `has_sufficient_evidence=false`이면 `no_evidence`로 처리한다.
3. 각 인용의 `section_id`를 모델에 실제 전달한 후보와 대조한다. 문서번호와 절 번호는 서버의 후보 메타데이터에서 확인한다.
4. 인용문을 저장된 절 원문에 대조한다. 후보 ID 또는 원문 검증이 실패하면 `quote_mismatch`로 모델 답변을 차단한다.

## 절 적재와 하이브리드 검색

`ai_agent`는 문서를 `제N조 (제목)` 기준으로 잘라 조항 번호·제목·상위 장을 메타데이터에 붙인다. Chroma/OpenAI 임베딩의 벡터 검색과 Kiwi/BM25 키워드 검색에서 각각 기본 10개 후보를 가져온다. RRF는 `article`을 키로 `Σ(가중치 / (60 + 순위))`를 계산하고 상위 `k`개를 반환한다. `keyword_weight` 기본값은 `1.0`이다. [조항 분할](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/splitter.py) · [벡터 저장소](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/store.py) · [키워드 검색과 RRF](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/rag/hybrid.py)

1. Markdown을 절 단위로 적재한다. 원문·표·줄바꿈을 PostgreSQL에 보존하고, 제목 경로와 문서·개정·절을 함께 기록한다. Qdrant 포인트와 평가 정답은 `section_id`로 연결한다.
2. 검색 전에 현행 버전과 열람 권한을 필터링한다. 명시적인 문서번호·절 번호는 PostgreSQL에서 후보를 찾는 데 사용한다.
3. Qdrant에서 `bge-m3`의 dense/sparse 검색 결과를 RRF로 결합한다. 같은 `section_id`는 한 후보로 취급한다. 시스템 설계 7.2절의 후보 수를 기준으로 시작한다.
4. 후보의 저장 원문과 검색용 본문을 PostgreSQL에서 읽고, `bge-reranker-v2-m3`로 상위 절을 골라 근거 게이트에 전달한다.

참고 레포의 단위 테스트 `test_keyword_search_finds_article_number`는 이 커밋에서 실패했다. `제53조가 무슨 내용이야?`의 토큰은 `['53', '조', '내용']`이었고, 키워드 검색 결과는 `제71조`, `제53조` 순이었다. KOLAS에서는 명시적 문서·절 식별자의 직접 조회와, 서로 다른 문서에 동일한 절 번호가 있는 경우를 회귀 테스트에 포함한다. [참고 테스트](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/tests/test_hybrid.py#L25)

## 평가와 구현 순서

`ai_agent`는 검색 평가와 답변 평가를 분리해 4개 영역으로 성능을 확인한다.

| 영역 | 참고 파일 | 주요 지표 / 기능 |
| --- | --- | --- |
| 검색 단독 평가 | `evals/retrieval.py`, `step04/compare_search.py`, `k_sweep.py`, `rank_dist.py` | `Hit@k`(유형별 포함), `MRR`, `Recall@k`, 문항당 검색 시간, 순위 분포, 방식별 문항 승패 CSV(`search_compare.csv`), `evals/history.csv` 누적 기록 |
| 답변 3단계 게이트 평가 | `evals/run_eval.py`, `evals/graders.py`, `app/guards.py`, `app/judge.py` | 1단계 `schema`(구조화 출력 파싱) · `source_acc`(정답 조항 인용) → 2단계 `rule`(기대값·일관성·`check_sources_exist`) → 3단계 `judge`(`grounded`, `answers_question`), 유형별(`by_type`) 통과율, `--runs N` 반복 평균·최저 통과율 |
| 속도·비용 지표 | `evals/run_eval.py`, `app/cost.py` | 평균 응답 시간(`avg_seconds`), 입력/캐시/출력/추론 토큰 수, 1회 예상 비용(`cost_usd`) |
| 회귀 비교 & RAGAS 표본 | `evals/compare.py`, `evals/fail_csv.py`, `step04/export_samples.py` | 실행 간 문항별 승패(`▲/▼`), 실패 원인 CSV, `data/ragas_samples.jsonl`(모범 답안 포함) |

참고 레포의 32문항 기록에서 `k=4` 하이브리드는 Hit@4 96.9%에 문항당 0.46초였고, 단일 재작성을 더했을 때 100%에 1.63초였다. 이 수치는 참고 레포의 데이터와 모델(`gpt-6-luna`, `use_responses_api=True`, `reasoning.effort="none"`)에서 기록한 값이다. [검색 평가](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/evals/retrieval.py) · [답변 평가](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/evals/run_eval.py) · [답변 채점](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/evals/graders.py) · [채점자](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/app/judge.py) · [측정 기록](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/evals/history.csv#L6)

### KOLAS PoC 평가 지표 적용 기준

로컬 LLM(Ollama) vs `gpt-6-luna`(`ai_agent` 동일 기준선) vs OpenAI 상위 모델(`gpt-6.2-sol` / `gpt-6.3-astra`) 비교에서는 아래와 같이 채택·확장·보류한다.

- **필수 채택 및 확장**:
  - **검색 선행 고정**: `Hit@5`, `MRR`, `Recall@5`, 검색 소요 시간을 `section_id` 기준으로 측정해 검색기·리랭커·`RERANK_THRESHOLD`를 먼저 확정한다.
  - **1~2단계 자동 채점**: `schema`(JSON Schema 준수율), `quote_pass`(후보 `section_id` 일치 + DB 원문 `quote` 부분문자열 통과율), `rule` 및 `by_type`(일반 규정 · 기준값 수치 비교 · 마크다운 표 해석 · 무근거 방어 · 권한 차단 5개 군), `--runs 3` 반복 평균·최저 통과율(출력 일관성).
  - **문항별 모델 승패 & 실패 원인 CSV**: `compare.py`·`fail_csv.py` 패턴을 적용해 같은 문항에서 로컬 / `gpt-6-luna` / 상위 모델의 통과·실패를 한 줄로 비교한다.
  - **속도·비용**: 평균 대신 `P50 / P95` 지연시간(초)과 토큰 단가 기반 1,000건 예상 비용(`$`)을 기록한다.
- **권장 채택(고정 심판)**:
  - **3단계 `LLM Judge` (`grounded`, `answers_question`)**: 1~2단계 통과 문항에 한해 호출하되, 채점 편향을 막기 위해 **가장 강한 OpenAI 상위 모델 1개(`effort="medium"`)로 심판을 고정**해 모든 후보 모델을 동일 기준으로 채점한다.
- **KOLAS 추가 필수**:
  - **권한 필터 차단 검증(`permission_pass`)**: 직위별 열람 불가 문서가 검색·답변에 유출되지 않는지 자동 검증한다.
  - **내구도 지표**: 시스템 설계 11.3절의 동시성 부하(`1→2→5→10→20`명 `P95`·성공률)와 장시간 연속 가동(GPU 온도·VRAM·스로틀링)을 별도 측정한다.
- **보류**:
  - **RAGAS (`export_samples.py`)**: 모범 답안 작성 및 채점 비용 대비 중복도가 높으므로 1차 모델 비교에서는 생략하고, 팀 발표용 보조 지표가 필요할 때만 소량 표본(10~20문항)에 선택 적용한다.

### 구현 순서

1. 가상 Markdown 2~3개와 정답 `section_id`가 있는 질문을 준비한다. 절 번호 직접 조회, 일반 규정, 기준값 비교, 표, 무근거, 권한 제한을 검증한다.
2. PostgreSQL·Qdrant 적재와 검색을 연결한다. 현행 버전·권한 필터와 리랭크까지 포함해 검색 지표(`Hit@5`, `MRR`, `Recall@5`)를 먼저 확인한다.
3. `POST /chat/ask`를 통해 공통 스키마와 근거 게이트를 검증한다. 가상 문서로 Ollama와 OpenAI(`gpt-6-luna` 및 상위 모델)를 비교할 때는 원 질문, 검색 결과 순서, 프롬프트, JSON Schema, 검증 로직을 고정하고 위 평가 지표를 기록한다.
4. 비교 화면에는 모델별 답변, 기준값 비교, 확인된 인용 원문과 소요 시간을 표시한다. 참고 레포의 Streamlit 화면처럼 근거 원문을 펼쳐 볼 수 있게 한다. [근거 표시 코드](https://github.com/dirak4545/ai_agent/blob/1249d2812323d4001536e6846ffe59dce950f7c4/ui.py#L38)
