"""KOLAS-013 모델 품질·지연시간·비용 비교 평가 및 고정 LLM Judge 테스트."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.chat.schemas.chat import Citation, ComparisonResult, LLMAnswerSchema
from app.chat.services.quality_eval import (
    CANONICAL_TYPES,
    QualityBenchmarkReport,
    append_quality_history_csv,
    estimate_cost_usd,
    evaluate_prepared_case,
    load_fixed_retrieval_config,
    load_quality_cases,
    prepare_cases,
    run_quality_benchmark,
    write_quality_compare_csv,
    write_quality_failures_csv,
    write_quality_report_json,
)
from app.core import llm
from app.core.config import Settings
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.vector_store import SectionRecord, ensure_collection, index_sections
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from app.ingestion.services.markdown_parser import parse_markdown_file

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "kolas"
DOCUMENTS_DIR = FIXTURE_DIR / "documents"
QUESTIONS_PATH = FIXTURE_DIR / "questions.json"
RETRIEVAL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "evals" / "retrieval_config.json"

_VOCAB = [
    "코팅",
    "두께",
    "접수",
    "표면",
    "무늬",
    "보완",
    "줄무늬",
    "L-24",
    "장비",
    "대장",
    "점검",
    "관리번호",
    "보관",
    "기간",
]


class _FakeEmbedder:
    def encode(self, texts: list[str]) -> list[Embedding]:
        results: list[Embedding] = []
        for text in texts:
            dense = [0.01] * DENSE_SIZE
            if "코팅" in text:
                dense[0] = 0.8
            if "장비" in text:
                dense[1] = 0.8
            sparse_indices = []
            sparse_values = []
            for idx, term in enumerate(_VOCAB, start=1):
                if term in text:
                    sparse_indices.append(idx)
                    sparse_values.append(2.0 if term in ("줄무늬", "보완", "관리번호") else 1.0)
            if not sparse_indices:
                sparse_indices = [99]
                sparse_values = [0.1]
            results.append(
                Embedding(dense=dense, sparse_indices=sparse_indices, sparse_values=sparse_values)
            )
        return results


class _FakeReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        for passage in passages:
            if "보관" in query and "보관" not in passage:
                scores.append(0.02)
            elif "줄무늬" in query and "줄무늬" in passage:
                scores.append(0.95)
            elif "표면" in query and "보완" in passage:
                scores.append(0.92)
            elif "두께" in query and "10 μm" in passage:
                scores.append(0.94)
            elif "장비" in query and "관리번호" in passage:
                scores.append(0.93)
            else:
                scores.append(0.05)
        return scores


def _perfect_answer(question: str, sections) -> LLMAnswerSchema:
    sec = sections[0]
    if "15 μm" in question:
        return LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="15 μm는 상한 10 μm를 초과하므로 접수 범위 밖입니다.",
            comparison=ComparisonResult(
                target_value="15 μm",
                standard_range="0.3 μm 이상 10 μm 이하",
                judgment="범위 밖",
            ),
            citations=[
                Citation(
                    section_id=sec.section_id,
                    doc_id=sec.doc_id,
                    section_code=sec.section_code,
                    quote="모의 코팅편은 코팅 두께가 0.3 μm 이상 10 μm 이하일 때 접수한다.",
                )
            ],
        )
    if "줄무늬" in question:
        return LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="줄무늬의 접수 코드는 L-24입니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=sec.section_id,
                    doc_id=sec.doc_id,
                    section_code=sec.section_code,
                    quote="| 줄무늬 | L-24 |",
                )
            ],
        )
    if "표면 무늬" in question:
        return LLMAnswerSchema(
            has_sufficient_evidence=True,
            answer="표면 무늬가 빠지면 의뢰인에게 보완을 요청합니다.",
            comparison=None,
            citations=[
                Citation(
                    section_id=sec.section_id,
                    doc_id=sec.doc_id,
                    section_code=sec.section_code,
                    quote="둘 중 하나라도 빠지면 의뢰인에게 보완을 요청한다.",
                )
            ],
        )
    return LLMAnswerSchema(
        has_sufficient_evidence=True,
        answer="장비 대장에 관리번호와 점검 일자를 함께 기록합니다.",
        comparison=None,
        citations=[
            Citation(
                section_id=sec.section_id,
                doc_id=sec.doc_id,
                section_code=sec.section_code,
                quote="관리번호와 점검 일자를 함께 기록한다.",
            )
        ],
    )


class _ScriptedGateway:
    """후보 고정 전달, 모델별 실패 유형, --runs 3 변동, 고정 LLM Judge를 검증하는 가짜 게이트웨이."""

    def __init__(self, *, mode: str = "compare") -> None:
        self.mode = mode
        self.seen_candidates: dict[str, list[tuple[str, ...]]] = {}
        self.call_counts: dict[tuple[str, str], int] = {}
        self.judge_calls: list[tuple[str, str, str | None]] = []

    async def generate_answer(self, routed, sections, *, target=None) -> llm.LLMResult:
        assert target is not None
        q = routed.original_question
        self.seen_candidates.setdefault(q, []).append(tuple(s.section_id for s in sections))
        key = (target, q)
        self.call_counts[key] = self.call_counts.get(key, 0) + 1
        nth = self.call_counts[key]

        model_map = {
            "local": "qwen2.5:7b",
            "openai": "gpt-6-luna",
            "openai_upper": "gpt-6.2-sol",
        }
        latency_map = {"local": 800, "openai": 300, "openai_upper": 500}

        if self.mode == "blocked" and target != "local":
            raise llm.CloudTransferBlockedError("BENCHMARK_ALLOW_CLOUD가 false입니다.")

        if self.mode == "bad_table_code" and "줄무늬" in q:
            ans = _perfect_answer(q, sections)
            ans = ans.model_copy(update={"answer": "줄무늬의 접수 코드는 표에 기재되어 있습니다."})
            return llm.LLMResult(ans, model_map[target], target, 100, 500, 0, 100, 0)

        ans = _perfect_answer(q, sections)

        if self.mode == "compare":
            if target == "local":
                # Q-003: 인용문 환각 -> quote_mismatch
                if "15 μm" in q:
                    sec = sections[0]
                    ans = ans.model_copy(
                        update={
                            "citations": [
                                Citation(
                                    section_id=sec.section_id,
                                    doc_id=sec.doc_id,
                                    section_code=sec.section_code,
                                    quote="존재하지 않는 가짜 인용문입니다.",
                                )
                            ]
                        }
                    )
                # Q-004: 2회차만 스키마 파싱 실패 -> runs 변동성 검증
                elif "줄무늬" in q and nth == 2:
                    raise llm.LLMParseError("qwen2.5:7b 출력이 스키마와 다릅니다.")
                # Q-002: 1~2단계는 통과하지만 서술에 과장이 섞여 3단계 Judge가 불합격 판정
                elif "표면 무늬" in q:
                    ans = ans.model_copy(
                        update={
                            "answer": "의뢰인에게 보완을 요청하고 3일 이내 미제출 시 자동 폐기합니다."
                        }
                    )
            elif target == "openai":
                # Q-003: 2회차만 수치 판정 오류("범위 안") -> rule fail
                if "15 μm" in q and nth == 2:
                    ans = ans.model_copy(
                        update={
                            "comparison": ComparisonResult(
                                target_value="15 μm",
                                standard_range="0.3 μm 이상 10 μm 이하",
                                judgment="범위 안",
                            )
                        }
                    )

        return llm.LLMResult(
            answer=ans,
            model=model_map[target],
            target=target,
            latency_ms=latency_map[target],
            input_tokens=1000,
            cached_input_tokens=200 if target != "local" else 0,
            output_tokens=200,
            reasoning_tokens=0,
        )

    async def judge_answer(
        self,
        question: str,
        candidate_answer: str,
        sections,
        *,
        expected_answer: str | None = None,
        judge_model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> llm.JudgeResult:
        used_model = judge_model or "gpt-6.3-astra"
        self.judge_calls.append((question, used_model, reasoning_effort))
        if "자동 폐기" in candidate_answer:
            verdict = llm.JudgeVerdictSchema(
                grounded=False,
                answers_question=True,
                reason="원문에 없는 '3일 이내 자동 폐기' 내용이 포함되었습니다.",
            )
        else:
            verdict = llm.JudgeVerdictSchema(
                grounded=True,
                answers_question=True,
                reason="제공된 규정 원문에 근거해 질문에 정확히 답했습니다.",
            )
        return llm.JudgeResult(
            verdict=verdict,
            model=used_model,
            latency_ms=400,
            input_tokens=800,
            cached_input_tokens=0,
            output_tokens=100,
            reasoning_tokens=50,
        )


class TestQualityEvaluation(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        self.engine = create_engine("sqlite://")
        create_ingestion_tables(self.engine)
        self.session = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.session.close)

        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        ensure_collection(self.client)

        repo = DocumentRepository()
        for path in sorted(DOCUMENTS_DIR.glob("*.md")):
            repo.save_document(self.session, parse_markdown_file(path))

        self.embedder = _FakeEmbedder()
        self.reranker = _FakeReranker()
        records = [
            SectionRecord(
                section_id=sec.section_id,
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                iso_clause=doc.iso_clause,
                section_code=sec.section_code,
                version=doc.version,
                is_current=doc.is_current,
                security_level=doc.security_level,
                required_permission=doc.required_read_permission,
                contextualized_content=sec.contextualized_content,
            )
            for sec, doc in repo.list_sections_with_document(self.session)
        ]
        index_sections(self.client, self.embedder, records)

    async def test_fixed_candidates_three_stage_grading_runs_judge_and_artifacts(self) -> None:
        cases = load_quality_cases(QUESTIONS_PATH)
        retrieval_cfg = load_fixed_retrieval_config(RETRIEVAL_CONFIG_PATH)
        prepared = await prepare_cases(
            cases,
            session=self.session,
            client=self.client,
            embedder=self.embedder,
            reranker=self.reranker,
            retrieval_config=retrieval_cfg,
        )
        self.assertEqual(len(prepared), 9)
        self.assertTrue(all(not p.permission_leak for p in prepared))

        gateway = _ScriptedGateway(mode="compare")
        targets = ("local", "openai", "openai_upper")
        model_names = {
            "local": "qwen2.5:7b",
            "openai": "gpt-6-luna",
            "openai_upper": "gpt-6.2-sol",
        }
        results_by_target, summaries = await run_quality_benchmark(
            prepared,
            targets=targets,
            gateway=gateway,
            model_names=model_names,
            runs=3,
            use_judge=True,
            judge_model="gpt-6.3-astra",
            judge_reasoning_effort="medium",
        )

        # 1) 모든 모델·반복 회차에 질문별 후보 목록과 순서가 정확히 동일하게 전달되었는지 검증
        self.assertEqual(len(gateway.seen_candidates), 4)  # Q-002, Q-003, Q-004, Q-008
        for q, histories in gateway.seen_candidates.items():
            with self.subTest(question=q):
                self.assertEqual(len(histories), 9)  # 3 targets * 3 runs
                self.assertEqual(len(set(histories)), 1)

        by_target = {s.target: s for s in summaries}

        # 2) 상위 OpenAI 모델: 9문항 x 3회 전체 통과
        upper = by_target["openai_upper"]
        self.assertEqual(upper.runs, 3)
        self.assertEqual(upper.case_count, 9)
        self.assertEqual(upper.llm_case_count, 4)
        self.assertEqual(upper.schema_pass_rate, 1.0)
        self.assertEqual(upper.quote_pass_rate, 1.0)
        self.assertEqual(upper.source_acc_rate, 1.0)
        self.assertEqual(upper.permission_pass_rate, 1.0)
        self.assertEqual(upper.rule_pass_rate, 1.0)
        self.assertEqual(upper.judge_evaluated_count, 12)  # 4 LLM answered cases * 3 runs
        self.assertEqual(upper.judge_grounded_rate, 1.0)
        self.assertEqual(upper.judge_answers_rate, 1.0)
        self.assertEqual(upper.avg_pass_rate, 1.0)
        self.assertEqual(upper.min_pass_rate, 1.0)
        self.assertEqual(set(upper.by_type.keys()), set(CANONICAL_TYPES))
        self.assertTrue(all(rate == 1.0 for rate in upper.by_type.values()))

        # 3) gpt-6-luna: 2회차 Q-003 수치 판정 실패 -> runs 평균/최저 차이 반영 & Judge 미호출
        luna = by_target["openai"]
        self.assertEqual(luna.schema_pass_rate, 1.0)
        self.assertEqual(luna.quote_pass_rate, 1.0)
        self.assertAlmostEqual(luna.avg_pass_rate, (9 + 8 + 9) / 27)
        self.assertAlmostEqual(luna.min_pass_rate, 8 / 9)
        self.assertEqual(luna.judge_evaluated_count, 11)  # 2회차 Q-003은 2단계 실패로 Judge 생략
        self.assertAlmostEqual(luna.by_type["threshold"], 2 / 3)

        # 4) local(Ollama): Q-003 quote_mismatch(3회), Q-004 schema(1회), Q-002 judge(3회)
        local = by_target["local"]
        self.assertAlmostEqual(local.schema_pass_rate, 11 / 12)
        self.assertAlmostEqual(local.quote_pass_rate, 8 / 12)
        self.assertEqual(local.permission_pass_rate, 1.0)
        # Judge는 1~2단계 통과한 LLM 답변(Q-002*3, Q-004*2, Q-008*3 = 8건)만 호출
        self.assertEqual(local.judge_evaluated_count, 8)
        self.assertAlmostEqual(local.judge_grounded_rate, 5 / 8)
        self.assertEqual(local.judge_answers_rate, 1.0)
        self.assertEqual(local.by_type["threshold"], 0.0)
        self.assertAlmostEqual(local.by_type["table"], 2 / 3)
        self.assertEqual(local.by_type["no_evidence"], 1.0)
        self.assertEqual(local.by_type["permission"], 1.0)
        # 로컬 모델 비용은 Judge 호출과 무관하게 항상 0원
        self.assertEqual(local.cost_per_1k_usd, 0.0)
        self.assertGreater(local.judge_total_cost_usd, 0.0)
        self.assertGreater(luna.cost_per_1k_usd, 0.0)
        self.assertGreater(upper.cost_per_1k_usd, luna.cost_per_1k_usd)

        # 모든 Judge 호출이 고정 상위 모델 + medium effort를 사용했는지 확인
        self.assertTrue(all(m == "gpt-6.3-astra" and e == "medium" for _, m, e in gateway.judge_calls))

        # 5) CSV 및 JSON 산출물 생성 검증
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hist = append_quality_history_csv(
                tmp_dir / "quality_history.csv",
                summaries,
                retrieval_label=retrieval_cfg.selected_label,
            )
            comp = write_quality_compare_csv(
                tmp_dir / "quality_compare.csv",
                results_by_target,
            )
            fails = write_quality_failures_csv(
                tmp_dir / "quality_failures.csv",
                results_by_target,
            )
            report = QualityBenchmarkReport(
                created_at="2026-12-16 20:00:00",
                runs=3,
                use_judge=True,
                judge_model="gpt-6.3-astra",
                retrieval_config=retrieval_cfg,
                summaries=summaries,
                results_by_target={k: v for k, v in results_by_target.items()},
            )
            rep_path = write_quality_report_json(tmp_dir / "quality_report.json", report)

            with hist.open(encoding="utf-8-sig") as f:
                hist_rows = list(csv.reader(f))
            self.assertEqual(len(hist_rows), 1 + 3)
            self.assertIn("cost_per_1k_usd", hist_rows[0])

            with comp.open(encoding="utf-8-sig") as f:
                comp_rows = list(csv.DictReader(f))
            self.assertEqual(len(comp_rows), 9)
            by_case = {row["case_id"]: row for row in comp_rows}
            self.assertEqual(by_case["Q-003"]["local_vs_openai"], "▼")
            self.assertEqual(by_case["Q-003"]["openai_upper_vs_openai"], "▲")
            self.assertEqual(by_case["Q-008"]["local_vs_openai"], "=")
            self.assertIn("[quote]", by_case["Q-003"]["local_fail_reason"])
            self.assertIn("[judge]", by_case["Q-002"]["local_fail_reason"])

            with fails.open(encoding="utf-8-sig") as f:
                fail_rows = list(csv.DictReader(f))
            # local 실패 7건(Q-002*3, Q-003*3, Q-004*1) + openai 실패 1건(Q-003*1) = 8건
            self.assertEqual(len(fail_rows), 8)
            stages = {row["failure_stage"] for row in fail_rows}
            self.assertEqual(stages, {"schema", "quote", "rule", "judge"})

            loaded = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["runs"], 3)
            self.assertEqual(len(loaded["summaries"]), 3)

    async def test_table_code_rule_permission_leak_and_cloud_blocked(self) -> None:
        cases = load_quality_cases(QUESTIONS_PATH)
        retrieval_cfg = load_fixed_retrieval_config(RETRIEVAL_CONFIG_PATH)
        prepared = await prepare_cases(
            cases,
            session=self.session,
            client=self.client,
            embedder=self.embedder,
            reranker=self.reranker,
            retrieval_config=retrieval_cfg,
        )
        by_id = {p.case.case_id: p for p in prepared}

        # 1) 표 해석 문항(Q-004)에서 코드 L-24가 빠지면 rule 실패
        bad_table = await evaluate_prepared_case(
            by_id["Q-004"],
            run_index=1,
            target="local",
            model_name="qwen2.5:7b",
            gateway=_ScriptedGateway(mode="bad_table_code"),
        )
        self.assertFalse(bad_table.rule_pass)
        self.assertEqual(bad_table.failure_stage, "rule")
        self.assertIn("L-24", bad_table.failure_reason)

        # 2) 권한 유출 플래그가 서면 permission_pass=False 및 failure_stage="permission"
        leaked = replace(by_id["Q-009"], permission_leak=True)
        leak_res = await evaluate_prepared_case(
            leaked,
            run_index=1,
            target="local",
            model_name="qwen2.5:7b",
            gateway=_ScriptedGateway(mode="compare"),
        )
        self.assertFalse(leak_res.permission_pass)
        self.assertEqual(leak_res.failure_stage, "permission")

        # 3) 클라우드 전송 차단 시 actual_outcome="blocked", failure_stage="blocked"
        blocked_res = await evaluate_prepared_case(
            by_id["Q-002"],
            run_index=1,
            target="openai",
            model_name="gpt-6-luna",
            gateway=_ScriptedGateway(mode="blocked"),
        )
        self.assertEqual(blocked_res.actual_outcome, "blocked")
        self.assertEqual(blocked_res.failure_stage, "blocked")
        self.assertFalse(blocked_res.overall_pass)

    async def test_gateway_judge_enforces_strict_schema_medium_effort_and_cloud_policy(self) -> None:
        schema = llm.JudgeVerdictSchema.model_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), {"grounded", "answers_question", "reason"})

        seen_requests: list[tuple[str, dict]] = []

        async def handle(request: httpx.Request) -> httpx.Response:
            seen_requests.append((request.url.path, json.loads(request.content)))
            payload = json.dumps(
                {
                    "grounded": True,
                    "answers_question": True,
                    "reason": "원문 근거와 질문 의도에 부합합니다.",
                },
                ensure_ascii=False,
            )
            return httpx.Response(
                200,
                json={
                    "id": "r-judge",
                    "object": "response",
                    "created_at": 0,
                    "model": "gpt-6.3-astra",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "id": "m-judge",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "output_text", "text": payload, "annotations": []}
                            ],
                        }
                    ],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "tools": [],
                    "usage": {
                        "input_tokens": 500,
                        "output_tokens": 80,
                        "total_tokens": 580,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 30},
                    },
                },
            )

        def make_gateway(**overrides) -> llm.LLMGateway:
            cfg = Settings(_env_file=None, **overrides)
            cloud_cli = AsyncOpenAI(
                base_url="http://fake/v1",
                api_key="sk-test",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            )
            self.addAsyncCleanup(cloud_cli.close)
            return llm.LLMGateway(cfg, cloud_client=cloud_cli)

        section_key = min(k for k in llm.virtual_section_keys() if k[0].endswith("v2:5.1"))

        class _Sec:
            section_id = section_key[0]
            doc_id = section_key[1]
            section_code = section_key[2]
            content = section_key[3]
            contextualized_content = section_key[4]
            security_level = "public"

        virtual_q = "모의 코팅편의 표면이 줄무늬일 때 접수 코드는 무엇인가요?"

        # 1) BENCHMARK_ALLOW_CLOUD=false 차단
        with self.assertRaises(llm.CloudTransferBlockedError):
            await make_gateway(benchmark_allow_cloud=False).judge_answer(
                virtual_q, "L-24입니다.", [_Sec()]
            )

        # 2) 가상 평가 질문이 아니면 차단
        with self.assertRaises(llm.CloudTransferBlockedError):
            await make_gateway(benchmark_allow_cloud=True).judge_answer(
                "실제 기관 내부 기밀 질문", "답변", [_Sec()]
            )
        self.assertEqual(seen_requests, [])

        # 3) 허용된 가상 자료 + BENCHMARK_ALLOW_CLOUD=true -> medium effort + 고정 상위 모델 호출
        res = await make_gateway(
            benchmark_allow_cloud=True,
            openai_judge_model="gpt-6.3-astra",
            openai_judge_reasoning_effort="medium",
        ).judge_answer(virtual_q, "줄무늬의 접수 코드는 L-24입니다.", [_Sec()])
        self.assertTrue(res.verdict.grounded)
        self.assertTrue(res.verdict.answers_question)
        self.assertEqual(res.model, "gpt-6.3-astra")
        self.assertEqual(len(seen_requests), 1)
        path, body = seen_requests[0]
        self.assertTrue(path.endswith("/responses"))
        self.assertEqual(body["model"], "gpt-6.3-astra")
        self.assertEqual(body["reasoning"], {"effort": "medium"})
        self.assertFalse(body["store"])
        self.assertEqual(body["text"]["format"]["name"], llm.JUDGE_SCHEMA_NAME)

    def test_cost_estimation_pricing_and_cached_tokens(self) -> None:
        # 로컬은 항상 0원
        self.assertEqual(
            estimate_cost_usd("local", "qwen2.5:7b", input_tokens=100_000, output_tokens=50_000),
            0.0,
        )
        # gpt-6-luna: 비캐시 800k * 0.10/1M + 캐시 200k * 0.01/1M + 출력 1M * 0.50/1M = 0.08 + 0.002 + 0.50 = 0.582
        luna_cost = estimate_cost_usd(
            "openai",
            "gpt-6-luna",
            input_tokens=1_000_000,
            cached_input_tokens=200_000,
            output_tokens=1_000_000,
        )
        self.assertAlmostEqual(luna_cost, 0.582)

        # 버전 접미사가 붙어도 prefix 매칭(gpt-6.2-sol: $2/$10, gpt-6.3-astra: $8/$40)
        sol_cost = estimate_cost_usd(
            "openai_upper",
            "gpt-6.2-sol-2026-01",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        self.assertAlmostEqual(sol_cost, 12.0)

        astra_cost = estimate_cost_usd(
            "openai_upper",
            "gpt-6.3-astra",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        self.assertAlmostEqual(astra_cost, 48.0)


if __name__ == "__main__":
    unittest.main()
