"""KOLAS-012 검색 실험·질문 재작성·평가 지표 단위 및 통합 테스트."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.chat.services.query_rewrite import expand_search_queries
from app.chat.services.query_router import route_question
from app.chat.services.retrieval_eval import (
    RetrievalExperimentConfig,
    append_history_csv,
    default_experiment_matrix,
    load_eval_cases,
    run_retrieval_experiment,
    score_ranking,
    select_recommended_config,
    summarize_retrieval_results,
    write_compare_csv,
    write_recommended_config_json,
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


class _LexicalAwareFakeEmbedder:
    """dense는 의도적으로 단순화하고 sparse가 핵심 용어를 반영하는 결정적 임베더."""

    def encode(self, texts: list[str]) -> list[Embedding]:
        results: list[Embedding] = []
        for text in texts:
            dense = [0.01] * DENSE_SIZE
            # dense는 첫 번째 그룹(접수/코팅)만 약하게 구분해 hybrid/rerank 차이를 만든다.
            if "코팅" in text:
                dense[0] = 0.8
            if "장비" in text:
                dense[1] = 0.8
            if "줄무늬" in text:
                dense[2] = 0.4
            sparse_indices = []
            sparse_values = []
            for idx, term in enumerate(_VOCAB, start=1):
                if term in text:
                    sparse_indices.append(idx)
                    sparse_values.append(2.0 if term in ("줄무늬", "보완", "관리번호") else 1.0)
            if not sparse_indices:
                sparse_indices = [99]
                sparse_values = [0.1]
            results.append(Embedding(dense=dense, sparse_indices=sparse_indices, sparse_values=sparse_values))
        return results


class _KeywordOverlapReranker:
    """질문과 본문의 핵심 키워드 겹침 비율로 0~1 점수를 매기는 결정적 리랭커."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_terms = {t for t in _VOCAB if t in query}
        scores: list[float] = []
        for passage in passages:
            if not q_terms or ("보관" in query and "보관" not in passage):
                scores.append(0.05)
                continue
            overlap = sum(1 for t in q_terms if t in passage)
            if "줄무늬" in query and "줄무늬" in passage:
                scores.append(0.95)
            elif "표면" in query and "보완" in passage:
                scores.append(0.92)
            elif "두께" in query and "10 μm" in passage:
                scores.append(0.94)
            elif "장비" in query and "관리번호" in passage:
                scores.append(0.93)
            else:
                scores.append(min(0.6, 0.1 + 0.15 * overlap))
        return scores


class _FakeRewriter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    async def rewrite_queries(self, routed, *, mode, max_queries=3, target=None):
        self.calls.append((mode, routed.original_question, max_queries))
        if mode == "rewrite":
            return [f"{routed.original_question} 보완 L-24 관리번호"], 12
        return [
            f"{routed.original_question} 접수 보완",
            f"{routed.original_question} 줄무늬 L-24",
            f"{routed.original_question} 장비 대장 관리번호",
            "초과분 무시",
        ], 25


class TestRetrievalEvaluation(unittest.IsolatedAsyncioTestCase):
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

        self.embedder = _LexicalAwareFakeEmbedder()
        self.reranker = _KeywordOverlapReranker()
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

    def test_score_ranking_computes_hit_rank_mrr_and_recall(self) -> None:
        hit, rank, rr, recall = score_ranking(["A", "B", "C"], ["B", "D"])
        self.assertTrue(hit)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(rr, 0.5)
        self.assertAlmostEqual(recall, 0.5)

        hit0, rank0, rr0, recall0 = score_ranking(["A", "C"], ["B"])
        self.assertFalse(hit0)
        self.assertIsNone(rank0)
        self.assertEqual(rr0, 0.0)
        self.assertEqual(recall0, 0.0)

    async def test_compares_dense_hybrid_rerank_and_rewrite_modes_and_exports_artifacts(
        self,
    ) -> None:
        cases = load_eval_cases(QUESTIONS_PATH)
        configs = default_experiment_matrix(top_k=5, include_rewrite=True)
        rewriter = _FakeRewriter()

        runs_by_label = {}
        summaries = []
        for cfg in configs:
            rows = await run_retrieval_experiment(
                cases,
                session=self.session,
                client=self.client,
                embedder=self.embedder,
                reranker=self.reranker if cfg.use_rerank else None,
                config=cfg,
                rewriter=rewriter if cfg.rewrite_mode != "none" else None,
            )
            runs_by_label[cfg.label] = rows
            summaries.append(summarize_retrieval_results(cfg, rows))

        by_label = {s.label: s for s in summaries}
        # direct_lookup 3건(Q-001, Q-006, Q-007)은 제외하고 검색 경로 6건(정답 4건 + 무근거 2건) 평가
        for summary in summaries:
            self.assertEqual(summary.evaluated_count, 4)
            self.assertEqual(summary.no_evidence_count, 2)
            self.assertEqual(summary.leak_count, 0)

        # hybrid+rerank는 정답 4건 모두 1위(Hit=1.0, MRR=1.0) 및 무근거 점수 분리 확인
        hr = by_label["hybrid+rerank"]
        self.assertEqual(hr.hit_at_k, 1.0)
        self.assertEqual(hr.mrr, 1.0)
        self.assertEqual(hr.recall_at_k, 1.0)
        assert hr.min_answerable_top_score is not None
        assert hr.max_no_evidence_top_score is not None
        self.assertGreater(hr.min_answerable_top_score, hr.max_no_evidence_top_score)

        # rewrite와 multi가 원 질문을 포함해 각각 최대 2개, 최대 4개 검색 문장을 사용했는지 확인
        self.assertTrue(all(r.query_count == 1 for r in runs_by_label["hybrid+rerank"]))
        self.assertTrue(all(r.query_count == 2 for r in runs_by_label["hybrid+rerank+rewrite"]))
        self.assertTrue(all(r.query_count == 4 for r in runs_by_label["hybrid+rerank+multi"]))

        # CSV 및 고정 설정 JSON 출력 검증
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            history_file = append_history_csv(tmp_dir / "retrieval_history.csv", summaries)
            compare_file = write_compare_csv(
                tmp_dir / "retrieval_compare.csv",
                runs_by_label,
                baseline_label="dense",
                target_label="hybrid+rerank",
            )
            fixed = select_recommended_config(summaries)
            config_file = write_recommended_config_json(tmp_dir / "retrieval_config.json", fixed)

            self.assertEqual(fixed.search_mode, "hybrid")
            self.assertTrue(fixed.use_rerank)
            self.assertGreaterEqual(fixed.recommended_rerank_threshold, 0.15)
            self.assertLessEqual(fixed.recommended_rerank_threshold, 0.50)

            with history_file.open(encoding="utf-8-sig") as f:
                history_rows = list(csv.reader(f))
            self.assertEqual(len(history_rows), 1 + len(summaries))

            with compare_file.open(encoding="utf-8-sig") as f:
                compare_rows = list(csv.reader(f))
            self.assertEqual(len(compare_rows), 1 + 6)
            self.assertIn("hybrid+rerank_vs_dense", compare_rows[0])

            loaded_cfg = json.loads(config_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded_cfg["selected_label"], fixed.selected_label)

    async def test_expand_search_queries_preserves_original_and_caps_multi(self) -> None:
        routed = route_question("모의 코팅편의 표면이 줄무늬일 때 접수 코드는 무엇인가요?")
        rewriter = _FakeRewriter()

        none_res = await expand_search_queries(routed, mode="none", rewriter=rewriter)
        self.assertEqual(none_res.routed.search_queries, [routed.original_question])
        self.assertEqual(rewriter.calls, [])

        rw_res = await expand_search_queries(routed, mode="rewrite", rewriter=rewriter)
        self.assertEqual(rw_res.routed.search_queries[0], routed.original_question)
        self.assertEqual(len(rw_res.routed.search_queries), 2)

        multi_res = await expand_search_queries(routed, mode="multi", rewriter=rewriter, max_queries=3)
        self.assertEqual(multi_res.routed.search_queries[0], routed.original_question)
        self.assertEqual(len(multi_res.routed.search_queries), 4)
        self.assertNotIn("초과분 무시", multi_res.routed.search_queries)

    async def test_gateway_rewrite_queries_enforces_cloud_policy_and_strict_schema(
        self,
    ) -> None:
        schema = llm.SearchQueriesSchema.model_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), {"queries"})

        seen_requests: list[tuple[str, dict]] = []

        async def handle(request: httpx.Request) -> httpx.Response:
            seen_requests.append((request.url.path, json.loads(request.content)))
            payload = json.dumps({"queries": ["모의 코팅편 접수 코드 표"]}, ensure_ascii=False)
            if request.url.path.endswith("/responses"):
                return httpx.Response(
                    200,
                    json={
                        "id": "r1",
                        "object": "response",
                        "created_at": 0,
                        "model": "gpt-6-luna",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "id": "m1",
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
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "total_tokens": 15,
                            "input_tokens_details": {"cached_tokens": 0},
                            "output_tokens_details": {"reasoning_tokens": 0},
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "qwen2.5:7b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": payload},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        def make_gateway(**overrides) -> llm.LLMGateway:
            cfg = Settings(_env_file=None, **overrides)
            local_cli = AsyncOpenAI(
                base_url="http://fake/v1",
                api_key="ollama",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            )
            cloud_cli = AsyncOpenAI(
                base_url="http://fake/v1",
                api_key="sk-test",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            )
            self.addAsyncCleanup(local_cli.close)
            self.addAsyncCleanup(cloud_cli.close)
            return llm.LLMGateway(cfg, local_client=local_cli, cloud_client=cloud_cli)

        virtual_q = route_question("모의 코팅편의 표면이 줄무늬일 때 접수 코드는 무엇인가요?")
        non_virtual_q = route_question("실제 기관 내부 기밀 시료 측정값 질문")

        # 1) BENCHMARK_ALLOW_CLOUD=false이면 가상 질문이라도 클라우드 차단
        gw_blocked = make_gateway(benchmark_allow_cloud=False)
        with self.assertRaises(llm.CloudTransferBlockedError):
            await gw_blocked.rewrite_queries(virtual_q, mode="rewrite", target="openai")

        # 2) BENCHMARK_ALLOW_CLOUD=true여도 가상 평가 질문이 아니면 클라우드 차단
        gw_allowed = make_gateway(benchmark_allow_cloud=True)
        with self.assertRaises(llm.CloudTransferBlockedError):
            await gw_allowed.rewrite_queries(non_virtual_q, mode="rewrite", target="openai")
        self.assertEqual(seen_requests, [])

        # 3) 허용된 가상 질문은 local·openai 모두 동일 스키마로 정상 재작성
        local_queries, _ = await gw_allowed.rewrite_queries(
            virtual_q, mode="rewrite", target="local"
        )
        cloud_queries, _ = await gw_allowed.rewrite_queries(
            virtual_q, mode="rewrite", target="openai"
        )
        self.assertEqual(local_queries, ["모의 코팅편 접수 코드 표"])
        self.assertEqual(cloud_queries, ["모의 코팅편 접수 코드 표"])
        self.assertEqual(len(seen_requests), 2)


if __name__ == "__main__":
    unittest.main()
