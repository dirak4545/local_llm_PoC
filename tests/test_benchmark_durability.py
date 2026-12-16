"""내구도 벤치마크(`scripts/benchmark_durability.py`) 단위·통합 검증 (KOLAS-015)."""
from __future__ import annotations

import asyncio
import csv
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.chat.routers.compare import get_qdrant_client, get_search_models
from app.chat.routers.rate_limit import RateLimiter, get_rate_limiter
from app.chat.schemas.chat import Citation, LLMAnswerSchema
from app.core.config import Settings
from app.core.database import get_db
from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.llm import (
    LLMBusyError,
    LLMResult,
    LLMTimeoutError,
    get_llm_gateway,
)
from app.core.vector_store import ensure_collection, index_sections
from app.ingestion.repositories.document_repository import (
    DocumentRepository,
    create_ingestion_tables,
)
from app.ingestion.services.markdown_parser import parse_markdown_file
from app.main import create_app
from scripts import benchmark_durability as bd
from scripts.ingest_dir import load_section_records

FIXTURES = Path(__file__).parent / "fixtures" / "kolas"
CASES = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))


class FakeEmbedder:
    def encode(self, texts):
        return [Embedding([1.0] * DENSE_SIZE, [1], [1.0]) for _ in texts]


class FakeReranker:
    def score(self, query, passages):
        quotes = [
            item["quote"]
            for case in CASES
            if case["question"] == query
            for item in case["expected_quotes"]
        ]
        return [0.9 if any(q in p for q in quotes) else 0.01 for p in passages]


class ControlledGateway:
    """동시성 제한·지연·장애(타임아웃)를 결정적으로 시뮬레이션하는 가짜 게이트웨이."""

    def __init__(
        self,
        *,
        max_concurrent: int = 2,
        queue_timeout: float = 0.05,
        delays: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._sem = asyncio.Semaphore(max_concurrent)
        self._queue_timeout = queue_timeout
        self._delays = list(delays or [0.005])
        self._error = error
        self.calls = 0

    async def generate_answer(self, routed, sections, *, target=None):
        idx = self.calls
        self.calls += 1
        if self._error is not None:
            raise self._error

        try:
            async with asyncio.timeout(self._queue_timeout):
                await self._sem.acquire()
        except TimeoutError as exc:
            raise LLMBusyError("동시 호출 제한 대기 시간을 넘었습니다.") from exc

        try:
            delay = self._delays[min(idx, len(self._delays) - 1)]
            if delay > 0:
                await asyncio.sleep(delay)
            case = next(c for c in CASES if c["question"] == routed.original_question)
            section = sections[0]
            answer = LLMAnswerSchema(
                has_sufficient_evidence=True,
                answer=case["expected_answer"],
                comparison=case["expected_comparison"],
                citations=[
                    Citation(
                        section_id=section.section_id,
                        doc_id=section.doc_id,
                        section_code=section.section_code,
                        quote=case["expected_quotes"][0]["quote"],
                    )
                ],
            )
            return LLMResult(answer, "qwen2.5:7b", "local", int(delay * 1000), 120, 0, 40, 0)
        finally:
            self._sem.release()


def _build_test_app(gateway: ControlledGateway, *, rate_limit: int = 100, env: str = "prod"):
    warnings.filterwarnings("ignore", message="Payload indexes have no effect")
    tmpdir = tempfile.TemporaryDirectory()
    db_path = Path(tmpdir.name) / "durability_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    create_ingestion_tables(engine)
    with Session(engine) as seed_session:
        for path in sorted((FIXTURES / "documents").glob("*.md")):
            DocumentRepository().save_document(seed_session, parse_markdown_file(path))
        records = load_section_records(seed_session)

    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant)
    index_sections(qdrant, FakeEmbedder(), records)

    limiter = RateLimiter(rate_limit)
    test_app = create_app(Settings(env=env))

    def _override_db():
        with Session(engine) as req_session:
            yield req_session

    test_app.dependency_overrides = {
        get_db: _override_db,
        get_qdrant_client: lambda: qdrant,
        get_search_models: lambda: lambda: (FakeEmbedder(), FakeReranker()),
        get_llm_gateway: lambda: gateway,
        get_rate_limiter: lambda: limiter,
    }

    def _cleanup() -> None:
        qdrant.close()
        engine.dispose()
        tmpdir.cleanup()

    return test_app, _cleanup


class DurabilityUnitTest(unittest.TestCase):
    def test_parse_nvidia_smi_line(self):
        parsed = bd.parse_nvidia_smi_line("68, 92.45, 5812, 8192, 87")
        self.assertEqual(
            parsed,
            {
                "gpu_temp_c": 68.0,
                "gpu_power_w": 92.45,
                "vram_used_mb": 5812.0,
                "vram_total_mb": 8192.0,
                "gpu_util_pct": 87.0,
            },
        )
        na_parsed = bd.parse_nvidia_smi_line("72, [N/A], 6100, 8192, [Not Supported]")
        self.assertIsNotNone(na_parsed)
        self.assertIsNone(na_parsed["gpu_power_w"])
        self.assertIsNone(na_parsed["gpu_util_pct"])
        self.assertIsNone(bd.parse_nvidia_smi_line("invalid"))

    def test_summarize_telemetry_detects_leak_and_convergence(self):
        steady = [
            bd.HardwareSample(
                timestamp="2026-12-16T00:00:00+00:00",
                elapsed_seconds=float(i),
                phase="soak",
                gpu_available=True,
                gpu_temp_c=65.0 + i,
                gpu_power_w=90.0,
                vram_used_mb=5500.0 + (i % 2) * 10.0,
                vram_total_mb=8192.0,
                process_rss_mb=1200.0 + i * 2.0,
            )
            for i in range(6)
        ]
        steady_summary = bd.summarize_telemetry(steady)
        self.assertEqual(steady_summary.gpu_temp_max_c, 70.0)
        self.assertFalse(steady_summary.vram_leak_suspected)
        self.assertFalse(steady_summary.rss_leak_suspected)

        leaking = [
            bd.HardwareSample(
                timestamp="2026-12-16T00:00:00+00:00",
                elapsed_seconds=float(i),
                phase="soak",
                gpu_available=True,
                gpu_temp_c=78.0,
                vram_used_mb=5000.0 + i * 120.0,
                vram_total_mb=8192.0,
                process_rss_mb=1000.0 + i * 100.0,
            )
            for i in range(6)
        ]
        leak_summary = bd.summarize_telemetry(leaking)
        self.assertTrue(leak_summary.vram_leak_suspected)
        self.assertTrue(leak_summary.rss_leak_suspected)
        self.assertEqual(leak_summary.vram_delta_mb, 600.0)

    def test_check_ollama_env_and_context_length(self):
        # 누락 상태
        missing = asyncio.run(bd.check_ollama_env(environ={"OLLAMA_HOST": "127.0.0.1:11434"}))
        self.assertFalse(missing.all_matched)

        # 7종 충족 + /api/ps 컨텍스트 8192 검증
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/ps":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen2.5:7b",
                                "size_vram": 5900000000,
                                "context_length": 8192,
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async def run():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                return await bd.check_ollama_env(
                    environ=bd.RECOMMENDED_OLLAMA_ENV,
                    ollama_url="http://127.0.0.1:11434/v1",
                    client=client,
                )

        ok = asyncio.run(run())
        self.assertTrue(ok.all_matched)
        self.assertTrue(ok.ollama_api_reachable)
        self.assertTrue(ok.context_length_verified)


class DurabilityIntegrationTest(unittest.TestCase):
    def test_exposure_check_prod_and_caddy(self):
        gateway = ControlledGateway()
        prod_app, cleanup = _build_test_app(gateway, env="prod")
        self.addCleanup(cleanup)

        async def run_prod():
            transport = httpx.ASGITransport(app=prod_app, client=("127.0.0.1", 50000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                return await bd.check_exposure(
                    client, base_url="http://127.0.0.1:8000", mode="fastapi_prod"
                )

        prod_res = asyncio.run(run_prod())
        self.assertTrue(prod_res.passed, prod_res.model_dump())

        # Caddy 시뮬레이션 (차단 경로 403, /api/health 200)
        def caddy_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path in bd.CADDY_BLOCKED_PATHS:
                return httpx.Response(403)
            if request.url.path == "/api/health":
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(404)

        async def run_caddy():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(caddy_handler),
                base_url="http://127.0.0.1:8080",
            ) as client:
                return await bd.check_exposure(
                    client, base_url="http://127.0.0.1:8080", mode="caddy"
                )

        caddy_res = asyncio.run(run_caddy())
        self.assertTrue(caddy_res.passed)

    def test_concurrency_ramp_detects_saturation_and_rate_limit(self):
        # max_concurrent=2, 지연 0.08s, 큐 대기 제한 0.03s → 동시성 5에서 LLMBusyError → extractive_fallback 발생
        gateway = ControlledGateway(max_concurrent=2, queue_timeout=0.03, delays=[0.08])
        test_app, cleanup = _build_test_app(gateway, rate_limit=100, env="prod")
        self.addCleanup(cleanup)
        questions = bd.load_benchmark_questions(FIXTURES / "questions.json")

        gpu_ticks = iter(
            [
                {"gpu_temp_c": 62.0, "gpu_power_w": 75.0, "vram_used_mb": 5400.0, "vram_total_mb": 8192.0, "gpu_util_pct": 60.0},
                {"gpu_temp_c": 71.0, "gpu_power_w": 110.0, "vram_used_mb": 6050.0, "vram_total_mb": 8192.0, "gpu_util_pct": 95.0},
            ]
        )

        def fake_gpu():
            return next(
                gpu_ticks,
                {"gpu_temp_c": 70.0, "gpu_power_w": 100.0, "vram_used_mb": 6000.0, "vram_total_mb": 8192.0, "gpu_util_pct": 90.0},
            )

        async def run():
            transport = httpx.ASGITransport(app=test_app, client=("127.0.0.1", 50000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                return await bd.run_concurrency_ramp(
                    client,
                    questions,
                    concurrency_levels=(1, 2, 5),
                    requests_per_level=None,
                    unique_ips=True,
                    telemetry_interval=0.05,
                    gpu_probe=fake_gpu,
                    rss_probe=lambda _pid: 1500.0,
                )

        summaries, saturation, records, samples = asyncio.run(run())
        self.assertEqual([s.concurrency for s in summaries], [1, 2, 5])
        self.assertEqual(summaries[0].success_rate, 1.0)
        self.assertEqual(summaries[1].success_rate, 1.0)
        self.assertGreater(summaries[2].fallback_count, 0)
        self.assertEqual(saturation, 5)
        self.assertEqual(len(records), 8)
        self.assertGreater(len(samples), 0)

        # 단일 IP 제한 확인 (rate_limit=2, 요청 4건 → rate_limited >= 2)
        rl_gateway = ControlledGateway(max_concurrent=4, queue_timeout=1.0, delays=[0.001])
        rl_app, rl_cleanup = _build_test_app(rl_gateway, rate_limit=2, env="prod")
        self.addCleanup(rl_cleanup)

        async def run_rl():
            transport = httpx.ASGITransport(app=rl_app, client=("127.0.0.1", 50000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                return await bd.run_concurrency_ramp(
                    client,
                    questions,
                    concurrency_levels=(2,),
                    requests_per_level=4,
                    unique_ips=False,
                    telemetry_interval=0.2,
                    gpu_probe=lambda: None,
                    rss_probe=lambda _pid: None,
                )

        rl_summaries, _, _, _ = asyncio.run(run_rl())
        self.assertEqual(rl_summaries[0].rate_limited_count, 2)

    def test_soak_measures_thermal_throttling_and_writes_artifacts(self):
        # 초반 4회 0.005s, 후반 4회 0.03s → 스로틀링 지표가 양수(+20% 이상)로 잡혀야 한다.
        delays = [0.005, 0.005, 0.005, 0.005, 0.03, 0.03, 0.03, 0.03]
        gateway = ControlledGateway(max_concurrent=2, queue_timeout=1.0, delays=delays)
        test_app, cleanup = _build_test_app(gateway, rate_limit=100, env="prod")
        self.addCleanup(cleanup)
        questions = bd.load_benchmark_questions(FIXTURES / "questions.json")

        async def run():
            transport = httpx.ASGITransport(app=test_app, client=("127.0.0.1", 50000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                return await bd.run_soak_test(
                    client,
                    questions,
                    total_requests=8,
                    telemetry_interval=0.05,
                    gpu_probe=lambda: {
                        "gpu_temp_c": 74.0,
                        "gpu_power_w": 105.0,
                        "vram_used_mb": 5900.0,
                        "vram_total_mb": 8192.0,
                        "gpu_util_pct": 88.0,
                    },
                    rss_probe=lambda _pid: 1420.0,
                )

        soak, records, samples = asyncio.run(run())
        self.assertEqual(soak.total_requests, 8)
        self.assertEqual(soak.success_rate, 1.0)
        self.assertIsNotNone(soak.p50_degradation_pct)
        self.assertGreater(soak.p50_degradation_pct, 20.0)
        self.assertTrue(soak.thermal_throttling_suspected)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            req_csv = bd.write_requests_csv(out / "durability_requests.csv", records)
            tel_csv = bd.write_telemetry_csv(out / "durability_telemetry.csv", samples)
            with req_csv.open(encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 8)
            with tel_csv.open(encoding="utf-8") as handle:
                self.assertGreaterEqual(len(list(csv.DictReader(handle))), 1)

            report = bd.DurabilityReport(
                timestamp="2026-12-16T00:00:00+00:00",
                base_url="http://127.0.0.1:8080",
                api_prefix="/api",
                target_label="windows_rtx3070ti",
                platform="Windows 11",
                soak=soak,
            )
            md_without_q = bd.generate_decision_report(report)
            self.assertIn("KOLAS-013", md_without_q)
            self.assertIn("100% 로컬 LLM", md_without_q)

            md_with_q = bd.generate_decision_report(
                report,
                quality_summary={
                    "summaries": [
                        {
                            "target": "local",
                            "model": "qwen2.5:7b",
                            "schema_pass_rate": 0.95,
                            "quote_pass_rate": 0.9,
                            "rule_pass_rate": 0.85,
                            "avg_pass_rate": 0.85,
                            "min_pass_rate": 0.8,
                            "p95_seconds": 3.45,
                            "cost_per_1k_usd": 0.0,
                        }
                    ]
                },
            )
            self.assertIn("`qwen2.5:7b`", md_with_q)
            self.assertIn("95.0%", md_with_q)

    def test_failover_check_and_context_stress(self):
        # 모델 타임아웃 발생 시 FastAPI가 뻗지 않고 extractive_fallback + 검증된 인용 반환
        failing_gateway = ControlledGateway(error=LLMTimeoutError("응답 시간 초과"))
        test_app, cleanup = _build_test_app(failing_gateway, rate_limit=100, env="prod")
        self.addCleanup(cleanup)
        questions = bd.load_benchmark_questions(FIXTURES / "questions.json")

        async def run_failover():
            transport = httpx.ASGITransport(app=test_app, client=("127.0.0.1", 50000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                return await bd.run_failover_check(client, questions, iterations=3)

        fo_summary, fo_records = asyncio.run(run_failover())
        self.assertTrue(fo_summary.passed)
        self.assertEqual(fo_summary.fallback_count, 3)
        self.assertEqual(fo_summary.fallback_with_citations_count, 3)
        self.assertEqual(fo_summary.server_error_count, 0)
        self.assertTrue(fo_summary.health_ok_after)
        self.assertEqual(len(fo_records), 3)

        # ollama_direct 8K 컨텍스트 스트레스 테스트
        seen_lengths: list[int] = []

        def ollama_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_lengths.append(len(payload["messages"][0]["content"]))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "요약 완료"}, "finish_reason": "stop"}]},
            )

        async def run_stress():
            async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as client:
                return await bd.run_context_stress(
                    client,
                    mode="ollama_direct",
                    ollama_base_url="http://127.0.0.1:11434/v1",
                    iterations=2,
                    target_context_tokens=6000,
                    telemetry_interval=0.2,
                    gpu_probe=lambda: None,
                    rss_probe=lambda _pid: None,
                )

        st_summary, _, _ = asyncio.run(run_stress())
        self.assertEqual(st_summary.success_count, 2)
        self.assertEqual(st_summary.oom_or_error_count, 0)
        self.assertTrue(all(length >= 15000 for length in seen_lengths))


if __name__ == "__main__":
    unittest.main()
