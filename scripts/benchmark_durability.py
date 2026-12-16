"""KOLAS RAG Windows 실행·내구도 평가 및 외부 노출 검증 CLI (KOLAS-015).

시스템 설계 2.1절·3.2절·11.3절·11.4절을 검증한다.
- Windows Ollama 필수 환경변수 7종(`OLLAMA_CONTEXT_LENGTH=8192` 포함) 및 `/api/ps` 컨텍스트 점검
- 외부 데모/운영 환경 API 문서(`/docs`, `/redoc`, `/openapi.json`)·지표(`/metrics`) 경로 차단 검증
- 시나리오 1: 동시성 부하 테스트 (Concurrency Ramp-up: 1 → 2 → 5 → 10 → 20)
- 시나리오 2: 장시간 연속 가동 테스트 (Soak Test: 발열 스로틀링, VRAM/RSS 누수, 누적 에러율)
- 시나리오 3: 한계 컨텍스트(`OLLAMA_CONTEXT_LENGTH=8192`) 부하 및 모델 지연/중단 시 `extractive_fallback` 복원력 검증
- 산출물: `durability_summary.json`, `durability_requests.csv`, `durability_telemetry.csv`,
  `durability_decision_report.md` (KOLAS-013 품질 요약 JSON이 있으면 함께 병합)

사용 예:
    # 1) Windows 서버 전체 내구도 + Caddy 외부 노출 차단 + Ollama 환경변수 검증
    uv run python scripts/benchmark_durability.py \
        --base-url http://127.0.0.1:8080 --api-prefix /api \
        --scenarios exposure,concurrency,soak \
        --concurrency 1,2,5,10,20 --requests-per-level 10 \
        --soak-requests 200 --check-ollama-env

    # 2) 외부 Cloudflare Quick Tunnel URL 노출 차단만 빠르게 검증
    uv run python scripts/benchmark_durability.py \
        --base-url https://example.trycloudflare.com --api-prefix /api \
        --scenarios exposure

    # 3) Ollama 지연/중단 상태에서의 extractive_fallback 복원력 검증
    uv run python scripts/benchmark_durability.py \
        --base-url http://127.0.0.1:8000 --scenarios failover

    # 4) 8K 컨텍스트 한계 입력 부하(Ollama 직접 또는 /chat/ask) + KOLAS-013 품질 결과 병합 리포트
    uv run python scripts/benchmark_durability.py \
        --base-url http://127.0.0.1:8000 --scenarios stress \
        --stress-mode ollama_direct --quality-summary evals/quality_report.json
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "tests" / "fixtures" / "kolas" / "questions.json"
DEFAULT_OUT_DIR = ROOT / "evals"

# 시스템 설계 3.2절 (6종) + KOLAS-008 인계 기준 (OLLAMA_CONTEXT_LENGTH=8192)
RECOMMENDED_OLLAMA_ENV: dict[str, str] = {
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_KEEP_ALIVE": "30m",
    "OLLAMA_NUM_PARALLEL": "2",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_CONTEXT_LENGTH": "8192",
}

CADDY_BLOCKED_PATHS: tuple[str, ...] = (
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/metrics",
    "/api/docs",
    "/api/redoc",
    "/api/openapi.json",
)

FASTAPI_PROD_DOC_PATHS: tuple[str, ...] = (
    "/docs",
    "/redoc",
    "/openapi.json",
)

NON_ERROR_OUTCOMES = frozenset({"answered", "no_evidence", "permission_denied"})


class BenchmarkQuestion(BaseModel):
    case_id: str
    question: str
    role: str = "guest"
    route: str = "reg_qa"
    expected_outcome: str | None = None


class HardwareSample(BaseModel):
    timestamp: str
    elapsed_seconds: float
    phase: str
    gpu_available: bool = False
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    gpu_util_pct: float | None = None
    process_rss_mb: float | None = None


class TelemetrySummary(BaseModel):
    sample_count: int = 0
    gpu_available: bool = False
    gpu_temp_max_c: float | None = None
    gpu_power_max_w: float | None = None
    vram_start_mb: float | None = None
    vram_peak_mb: float | None = None
    vram_end_mb: float | None = None
    vram_delta_mb: float | None = None
    vram_total_mb: float | None = None
    rss_start_mb: float | None = None
    rss_peak_mb: float | None = None
    rss_end_mb: float | None = None
    rss_delta_mb: float | None = None
    vram_leak_suspected: bool = False
    rss_leak_suspected: bool = False


class RequestRecord(BaseModel):
    phase: str
    seq: int
    concurrency: int
    case_id: str
    role: str
    http_status: int | None = None
    outcome: str
    expected_outcome: str | None = None
    latency_s: float
    server_latency_ms: int | None = None
    citation_count: int = 0
    error: str | None = None


class ConcurrencyLevelSummary(BaseModel):
    concurrency: int
    total_requests: int
    success_count: int
    answered_count: int
    fallback_count: int
    rate_limited_count: int
    quote_mismatch_count: int
    error_count: int
    success_rate: float
    fallback_rate: float
    error_rate: float
    p50_seconds: float
    p95_seconds: float
    max_seconds: float
    throughput_rps: float
    duration_seconds: float
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)


class SoakSummary(BaseModel):
    total_requests: int
    duration_seconds: float
    success_count: int
    fallback_count: int
    rate_limited_count: int
    quote_mismatch_count: int
    error_count: int
    success_rate: float
    fallback_rate: float
    error_rate: float
    p50_seconds: float
    p95_seconds: float
    max_seconds: float
    window_size: int
    first_window_p50_seconds: float | None = None
    last_window_p50_seconds: float | None = None
    p50_degradation_pct: float | None = None
    thermal_throttling_suspected: bool = False
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)


class ContextStressSummary(BaseModel):
    mode: Literal["ask_api", "ollama_direct"]
    total_requests: int
    target_context_tokens: int
    approx_prompt_chars: int
    success_count: int
    fallback_count: int
    oom_or_error_count: int
    p50_seconds: float
    p95_seconds: float
    max_seconds: float
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)


class FailoverCheckSummary(BaseModel):
    total_requests: int
    fallback_count: int
    fallback_with_citations_count: int
    answered_count: int
    server_error_count: int
    health_ok_after: bool
    passed: bool
    p50_seconds: float
    p95_seconds: float


class ExposurePathResult(BaseModel):
    path: str
    expected: Literal["blocked", "allowed"]
    http_status: int | None = None
    passed: bool
    detail: str


class ExposureCheckSummary(BaseModel):
    base_url: str
    mode: Literal["caddy", "fastapi_prod"]
    passed: bool
    results: list[ExposurePathResult] = Field(default_factory=list)


class OllamaEnvVarResult(BaseModel):
    name: str
    recommended: str
    actual: str | None = None
    matched: bool


class OllamaEnvSummary(BaseModel):
    all_matched: bool
    vars: list[OllamaEnvVarResult] = Field(default_factory=list)
    ollama_api_reachable: bool | None = None
    loaded_models: list[dict[str, Any]] = Field(default_factory=list)
    context_length_verified: bool | None = None


class DurabilityReport(BaseModel):
    timestamp: str
    base_url: str
    api_prefix: str
    target_label: str
    platform: str
    ollama_env: OllamaEnvSummary | None = None
    exposure: ExposureCheckSummary | None = None
    concurrency_levels: list[ConcurrencyLevelSummary] = Field(default_factory=list)
    saturation_concurrency: int | None = None
    soak: SoakSummary | None = None
    context_stress: ContextStressSummary | None = None
    failover: FailoverCheckSummary | None = None


def percentile(values: Sequence[float], q: float) -> float:
    """nearest-rank 분위수 (`app.chat.services.retrieval_eval._percentile`와 동일 기준)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))
    return round(ordered[idx], 4)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_nvidia_smi_line(line: str) -> dict[str, float | None] | None:
    """`nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu` 파싱."""
    stripped = line.strip()
    if not stripped:
        return None
    parts = [part.strip() for part in stripped.split(",")]
    if len(parts) < 5:
        return None
    return {
        "gpu_temp_c": _parse_optional_float(parts[0]),
        "gpu_power_w": _parse_optional_float(parts[1]),
        "vram_used_mb": _parse_optional_float(parts[2]),
        "vram_total_mb": _parse_optional_float(parts[3]),
        "gpu_util_pct": _parse_optional_float(parts[4]),
    }


def sample_gpu_metrics() -> dict[str, float | None] | None:
    """`nvidia-smi`로 현재 GPU 온도·전력·VRAM·사용률을 1회 읽는다. GPU 없으면 None."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    first_line = next((line for line in proc.stdout.splitlines() if line.strip()), "")
    return parse_nvidia_smi_line(first_line)


def sample_process_rss_mb(pid: int | None) -> float | None:
    """지정 PID의 RSS(MB)를 OS 표준 명령으로 읽는다(Mac/Linux: ps, Windows: tasklist)."""
    if pid is None or pid <= 0:
        return None
    try:
        if os.name == "nt":
            proc = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            rows = list(csv.reader(proc.stdout.strip().splitlines()))
            if not rows or len(rows[0]) < 5:
                return None
            # 예: "123,456 K"
            digits = "".join(ch for ch in rows[0][4] if ch.isdigit())
            return round(int(digits) / 1024.0, 2) if digits else None

        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        kb = int(proc.stdout.strip().splitlines()[0].strip())
        return round(kb / 1024.0, 2)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError, OSError):
        return None


def _is_leak_suspected(series: Sequence[float], *, min_delta_mb: float = 256.0) -> bool:
    """표본이 4개 이상이고 전반부 평균 대비 후반부 평균 및 종료 증가폭이 크면 누수 의심."""
    if len(series) < 4:
        return False
    delta = series[-1] - series[0]
    if delta < min_delta_mb:
        return False
    mid = len(series) // 2
    first_avg = sum(series[:mid]) / mid
    second_avg = sum(series[mid:]) / (len(series) - mid)
    return second_avg > first_avg + (min_delta_mb * 0.5)


def summarize_telemetry(samples: Sequence[HardwareSample]) -> TelemetrySummary:
    if not samples:
        return TelemetrySummary()

    gpu_available = any(s.gpu_available for s in samples)
    temps = [s.gpu_temp_c for s in samples if s.gpu_temp_c is not None]
    powers = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]
    vrams = [s.vram_used_mb for s in samples if s.vram_used_mb is not None]
    vram_totals = [s.vram_total_mb for s in samples if s.vram_total_mb is not None]
    rss_vals = [s.process_rss_mb for s in samples if s.process_rss_mb is not None]

    return TelemetrySummary(
        sample_count=len(samples),
        gpu_available=gpu_available,
        gpu_temp_max_c=round(max(temps), 1) if temps else None,
        gpu_power_max_w=round(max(powers), 1) if powers else None,
        vram_start_mb=round(vrams[0], 1) if vrams else None,
        vram_peak_mb=round(max(vrams), 1) if vrams else None,
        vram_end_mb=round(vrams[-1], 1) if vrams else None,
        vram_delta_mb=round(vrams[-1] - vrams[0], 1) if len(vrams) >= 2 else (0.0 if vrams else None),
        vram_total_mb=round(max(vram_totals), 1) if vram_totals else None,
        rss_start_mb=round(rss_vals[0], 1) if rss_vals else None,
        rss_peak_mb=round(max(rss_vals), 1) if rss_vals else None,
        rss_end_mb=round(rss_vals[-1], 1) if rss_vals else None,
        rss_delta_mb=round(rss_vals[-1] - rss_vals[0], 1) if len(rss_vals) >= 2 else (0.0 if rss_vals else None),
        vram_leak_suspected=_is_leak_suspected(vrams),
        rss_leak_suspected=_is_leak_suspected(rss_vals),
    )


class TelemetrySampler:
    """테스트 중 GPU(VRAM·온도·전력)와 서버 프로세스 RSS를 주기적으로 기록한다."""

    def __init__(
        self,
        *,
        phase: str,
        interval_seconds: float = 2.0,
        server_pid: int | None = None,
        gpu_probe: Callable[[], dict[str, float | None] | None] = sample_gpu_metrics,
        rss_probe: Callable[[int | None], float | None] = sample_process_rss_mb,
    ) -> None:
        self.phase = phase
        self.interval_seconds = max(0.05, interval_seconds)
        self.server_pid = server_pid
        self._gpu_probe = gpu_probe
        self._rss_probe = rss_probe
        self.samples: list[HardwareSample] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._started = 0.0

    def sample_once(self) -> HardwareSample:
        gpu = self._gpu_probe()
        rss = self._rss_probe(self.server_pid)
        elapsed = round(time.perf_counter() - self._started, 3) if self._started else 0.0
        sample = HardwareSample(
            timestamp=_utc_now_iso(),
            elapsed_seconds=elapsed,
            phase=self.phase,
            gpu_available=gpu is not None,
            gpu_temp_c=gpu.get("gpu_temp_c") if gpu else None,
            gpu_power_w=gpu.get("gpu_power_w") if gpu else None,
            vram_used_mb=gpu.get("vram_used_mb") if gpu else None,
            vram_total_mb=gpu.get("vram_total_mb") if gpu else None,
            gpu_util_pct=gpu.get("gpu_util_pct") if gpu else None,
            process_rss_mb=rss,
        )
        self.samples.append(sample)
        return sample

    async def _loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.to_thread(self.sample_once)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue

    async def __aenter__(self) -> TelemetrySampler:
        self._started = time.perf_counter()
        self._stop.clear()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
        # 종료 시점 스냅샷을 1회 더 남겨 최종 VRAM/RSS 수렴 여부를 기록한다.
        await asyncio.to_thread(self.sample_once)


def load_benchmark_questions(
    path: Path,
    *,
    llm_only: bool = True,
) -> list[BenchmarkQuestion]:
    """평가 질문 JSON에서 내구도 측정용 질문을 읽는다."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = [BenchmarkQuestion.model_validate(item) for item in raw]
    if llm_only:
        # direct_lookup / no_evidence / permission_denied만 돌리면 LLM GPU 부하가 측정되지 않는다.
        llm_cases = [
            q
            for q in questions
            if q.route != "direct_lookup" and q.expected_outcome == "answered"
        ]
        if llm_cases:
            return llm_cases
    return questions


async def check_ollama_env(
    *,
    environ: Mapping[str, str] | None = None,
    ollama_url: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> OllamaEnvSummary:
    """Windows Ollama 필수 환경변수 7종과 실행 중인 모델의 컨텍스트 길이(8192)를 점검한다."""
    env = environ if environ is not None else os.environ
    var_results: list[OllamaEnvVarResult] = []
    for name, recommended in RECOMMENDED_OLLAMA_ENV.items():
        actual = env.get(name)
        matched = (actual is not None) and (actual.strip().lower() == recommended.lower())
        var_results.append(
            OllamaEnvVarResult(
                name=name,
                recommended=recommended,
                actual=actual,
                matched=matched,
            )
        )

    ollama_reachable: bool | None = None
    loaded_models: list[dict[str, Any]] = []
    context_verified: bool | None = None

    if ollama_url:
        base = ollama_url.rstrip("/")
        # OpenAI 호환 `/v1` 접미어가 붙어 있으면 Ollama 네이티브 루트로 변환한다.
        if base.endswith("/v1"):
            base = base[:-3]
        close_client = client is None
        http_client = client or httpx.AsyncClient(timeout=5.0)
        try:
            resp = await http_client.get(f"{base}/api/ps")
            ollama_reachable = resp.status_code == 200
            if ollama_reachable:
                payload = resp.json()
                models = payload.get("models", []) if isinstance(payload, dict) else []
                for model in models:
                    if isinstance(model, dict):
                        loaded_models.append(
                            {
                                "name": model.get("name"),
                                "size_vram": model.get("size_vram"),
                                "context_length": model.get("context_length"),
                            }
                        )
                ctx_values = [
                    m["context_length"]
                    for m in loaded_models
                    if isinstance(m.get("context_length"), int)
                ]
                if ctx_values:
                    context_verified = all(ctx >= 8192 for ctx in ctx_values)
        except (httpx.HTTPError, ValueError):
            ollama_reachable = False
        finally:
            if close_client:
                await http_client.aclose()

    return OllamaEnvSummary(
        all_matched=all(item.matched for item in var_results),
        vars=var_results,
        ollama_api_reachable=ollama_reachable,
        loaded_models=loaded_models,
        context_length_verified=context_verified,
    )


async def check_exposure(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    mode: Literal["caddy", "fastapi_prod"] = "caddy",
) -> ExposureCheckSummary:
    """외부 데모/운영 환경에서 API 문서·지표 경로가 차단되는지 검증한다 (설계 2.1절·9.2절)."""
    results: list[ExposurePathResult] = []

    if mode == "caddy":
        for path in CADDY_BLOCKED_PATHS:
            status: int | None = None
            try:
                resp = await client.get(path)
                status = resp.status_code
                passed = status == 403
                detail = f"HTTP {status}" + ("" if passed else " (Caddy 1차 403 차단 실패)")
            except httpx.HTTPError as error:
                passed = False
                detail = f"요청 오류: {type(error).__name__}"
            results.append(
                ExposurePathResult(
                    path=path,
                    expected="blocked",
                    http_status=status,
                    passed=passed,
                    detail=detail,
                )
            )
        health_path = "/api/health"
        try:
            resp = await client.get(health_path)
            status = resp.status_code
            passed = status == 200
            detail = f"HTTP {status}"
        except httpx.HTTPError as error:
            status = None
            passed = False
            detail = f"요청 오류: {type(error).__name__}"
        results.append(
            ExposurePathResult(
                path=health_path,
                expected="allowed",
                http_status=status,
                passed=passed,
                detail=detail,
            )
        )
    else:
        for path in FASTAPI_PROD_DOC_PATHS:
            status = None
            try:
                resp = await client.get(path)
                status = resp.status_code
                passed = status in (403, 404)
                detail = f"HTTP {status}" + ("" if passed else " (ENV=prod 문서 비활성화 실패)")
            except httpx.HTTPError as error:
                passed = False
                detail = f"요청 오류: {type(error).__name__}"
            results.append(
                ExposurePathResult(
                    path=path,
                    expected="blocked",
                    http_status=status,
                    passed=passed,
                    detail=detail,
                )
            )
        # 외부 프록시 헤더가 실린 /metrics 요청은 FastAPI ENV=prod 2차 가드에서 403이어야 한다.
        try:
            resp = await client.get("/metrics", headers={"CF-Connecting-IP": "203.0.113.10"})
            status = resp.status_code
            passed = status == 403
            detail = f"HTTP {status} (CF-Connecting-IP 동반)" + (
                "" if passed else " (외부 경유 /metrics 차단 실패)"
            )
        except httpx.HTTPError as error:
            status = None
            passed = False
            detail = f"요청 오류: {type(error).__name__}"
        results.append(
            ExposurePathResult(
                path="/metrics (external-forwarded)",
                expected="blocked",
                http_status=status,
                passed=passed,
                detail=detail,
            )
        )
        try:
            resp = await client.get("/health")
            status = resp.status_code
            passed = status == 200
            detail = f"HTTP {status}"
        except httpx.HTTPError as error:
            status = None
            passed = False
            detail = f"요청 오류: {type(error).__name__}"
        results.append(
            ExposurePathResult(
                path="/health",
                expected="allowed",
                http_status=status,
                passed=passed,
                detail=detail,
            )
        )

    return ExposureCheckSummary(
        base_url=base_url,
        mode=mode,
        passed=all(item.passed for item in results),
        results=results,
    )


def _normalize_api_prefix(prefix: str) -> str:
    cleaned = prefix.strip()
    if not cleaned or cleaned == "/":
        return ""
    return "/" + cleaned.strip("/")


async def _send_ask_request(
    client: httpx.AsyncClient,
    *,
    ask_path: str,
    case: BenchmarkQuestion,
    phase: str,
    seq: int,
    concurrency: int,
    simulated_ip: str | None = None,
) -> RequestRecord:
    headers = {"X-User-Role": case.role}
    if simulated_ip:
        headers["CF-Connecting-IP"] = simulated_ip

    started = time.perf_counter()
    try:
        resp = await client.post(
            ask_path,
            json={"question": case.question},
            headers=headers,
        )
    except httpx.TimeoutException as error:
        return RequestRecord(
            phase=phase,
            seq=seq,
            concurrency=concurrency,
            case_id=case.case_id,
            role=case.role,
            outcome="timeout",
            expected_outcome=case.expected_outcome,
            latency_s=round(time.perf_counter() - started, 4),
            error=type(error).__name__,
        )
    except httpx.HTTPError as error:
        return RequestRecord(
            phase=phase,
            seq=seq,
            concurrency=concurrency,
            case_id=case.case_id,
            role=case.role,
            outcome="connection_error",
            expected_outcome=case.expected_outcome,
            latency_s=round(time.perf_counter() - started, 4),
            error=type(error).__name__,
        )

    elapsed = round(time.perf_counter() - started, 4)
    try:
        body = resp.json()
    except ValueError:
        return RequestRecord(
            phase=phase,
            seq=seq,
            concurrency=concurrency,
            case_id=case.case_id,
            role=case.role,
            http_status=resp.status_code,
            outcome="invalid_json",
            expected_outcome=case.expected_outcome,
            latency_s=elapsed,
            error=f"HTTP {resp.status_code} non-JSON response",
        )

    if resp.status_code == 429:
        outcome = str(body.get("outcome", "rate_limited")) if isinstance(body, dict) else "rate_limited"
        return RequestRecord(
            phase=phase,
            seq=seq,
            concurrency=concurrency,
            case_id=case.case_id,
            role=case.role,
            http_status=429,
            outcome=outcome,
            expected_outcome=case.expected_outcome,
            latency_s=elapsed,
            error="rate_limited",
        )

    if resp.status_code != 200 or not isinstance(body, dict):
        return RequestRecord(
            phase=phase,
            seq=seq,
            concurrency=concurrency,
            case_id=case.case_id,
            role=case.role,
            http_status=resp.status_code,
            outcome="http_error",
            expected_outcome=case.expected_outcome,
            latency_s=elapsed,
            error=f"HTTP {resp.status_code}",
        )

    citations = body.get("citations") or []
    return RequestRecord(
        phase=phase,
        seq=seq,
        concurrency=concurrency,
        case_id=case.case_id,
        role=case.role,
        http_status=200,
        outcome=str(body.get("outcome", "unknown")),
        expected_outcome=case.expected_outcome,
        latency_s=elapsed,
        server_latency_ms=body.get("latency_ms"),
        citation_count=len(citations) if isinstance(citations, list) else 0,
    )


def _is_successful_record(record: RequestRecord) -> bool:
    if record.http_status != 200:
        return False
    if record.expected_outcome:
        return record.outcome == record.expected_outcome
    return record.outcome in NON_ERROR_OUTCOMES


def _is_error_record(record: RequestRecord) -> bool:
    return record.outcome in {"timeout", "connection_error", "http_error", "invalid_json"}


async def run_concurrency_ramp(
    client: httpx.AsyncClient,
    questions: Sequence[BenchmarkQuestion],
    *,
    api_prefix: str = "",
    concurrency_levels: Sequence[int] = (1, 2, 5, 10, 20),
    requests_per_level: int | None = None,
    unique_ips: bool = True,
    telemetry_interval: float = 2.0,
    server_pid: int | None = None,
    gpu_probe: Callable[[], dict[str, float | None] | None] = sample_gpu_metrics,
    rss_probe: Callable[[int | None], float | None] = sample_process_rss_mb,
) -> tuple[list[ConcurrencyLevelSummary], int | None, list[RequestRecord], list[HardwareSample]]:
    """시나리오 1: 동시 요청 수를 단계별로 증가시키며 성공률·P95·폴백·포화 지점을 측정한다."""
    ask_path = f"{_normalize_api_prefix(api_prefix)}/chat/ask"
    summaries: list[ConcurrencyLevelSummary] = []
    all_records: list[RequestRecord] = []
    all_samples: list[HardwareSample] = []
    saturation_concurrency: int | None = None

    for level in concurrency_levels:
        total = max(level, requests_per_level if requests_per_level is not None else level)
        phase = f"concurrency:c{level}"
        gate = asyncio.Semaphore(level)
        level_records: list[RequestRecord] = []

        async def worker(idx: int) -> RequestRecord:
            case = questions[idx % len(questions)]
            ip = f"198.51.100.{(idx % 250) + 1}" if unique_ips else None
            async with gate:
                return await _send_ask_request(
                    client,
                    ask_path=ask_path,
                    case=case,
                    phase=phase,
                    seq=idx + 1,
                    concurrency=level,
                    simulated_ip=ip,
                )

        started = time.perf_counter()
        async with TelemetrySampler(
            phase=phase,
            interval_seconds=telemetry_interval,
            server_pid=server_pid,
            gpu_probe=gpu_probe,
            rss_probe=rss_probe,
        ) as sampler:
            level_records = list(await asyncio.gather(*(worker(i) for i in range(total))))
        duration = max(0.001, round(time.perf_counter() - started, 4))

        latencies = [r.latency_s for r in level_records]
        success_count = sum(1 for r in level_records if _is_successful_record(r))
        answered_count = sum(1 for r in level_records if r.outcome == "answered")
        fallback_count = sum(1 for r in level_records if r.outcome == "extractive_fallback")
        rate_limited_count = sum(1 for r in level_records if r.outcome == "rate_limited")
        quote_mismatch_count = sum(1 for r in level_records if r.outcome == "quote_mismatch")
        error_count = sum(1 for r in level_records if _is_error_record(r))

        summary = ConcurrencyLevelSummary(
            concurrency=level,
            total_requests=total,
            success_count=success_count,
            answered_count=answered_count,
            fallback_count=fallback_count,
            rate_limited_count=rate_limited_count,
            quote_mismatch_count=quote_mismatch_count,
            error_count=error_count,
            success_rate=round(success_count / total, 4) if total else 0.0,
            fallback_rate=round(fallback_count / total, 4) if total else 0.0,
            error_rate=round(error_count / total, 4) if total else 0.0,
            p50_seconds=percentile(latencies, 0.50),
            p95_seconds=percentile(latencies, 0.95),
            max_seconds=round(max(latencies), 4) if latencies else 0.0,
            throughput_rps=round(total / duration, 3),
            duration_seconds=duration,
            telemetry=summarize_telemetry(sampler.samples),
        )
        summaries.append(summary)
        all_records.extend(level_records)
        all_samples.extend(sampler.samples)

        if saturation_concurrency is None and (
            fallback_count > 0 or error_count > 0 or summary.success_rate < 0.95
        ):
            saturation_concurrency = level

    return summaries, saturation_concurrency, all_records, all_samples


async def run_soak_test(
    client: httpx.AsyncClient,
    questions: Sequence[BenchmarkQuestion],
    *,
    api_prefix: str = "",
    total_requests: int = 200,
    max_duration_seconds: float | None = None,
    concurrency: int = 1,
    unique_ips: bool = True,
    telemetry_interval: float = 5.0,
    server_pid: int | None = None,
    gpu_probe: Callable[[], dict[str, float | None] | None] = sample_gpu_metrics,
    rss_probe: Callable[[int | None], float | None] = sample_process_rss_mb,
) -> tuple[SoakSummary, list[RequestRecord], list[HardwareSample]]:
    """시나리오 2: 장시간 연속 가동(Soak)으로 발열 스로틀링·VRAM/RSS 누수·누적 에러율을 측정한다."""
    ask_path = f"{_normalize_api_prefix(api_prefix)}/chat/ask"
    phase = "soak"
    records: list[RequestRecord] = []
    started = time.perf_counter()
    deadline = (started + max_duration_seconds) if max_duration_seconds else None

    async with TelemetrySampler(
        phase=phase,
        interval_seconds=telemetry_interval,
        server_pid=server_pid,
        gpu_probe=gpu_probe,
        rss_probe=rss_probe,
    ) as sampler:
        seq = 0
        while seq < total_requests:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            batch_size = min(max(1, concurrency), total_requests - seq)
            batch_tasks = []
            for _ in range(batch_size):
                case = questions[seq % len(questions)]
                ip = f"198.51.100.{(seq % 250) + 1}" if unique_ips else None
                seq += 1
                batch_tasks.append(
                    _send_ask_request(
                        client,
                        ask_path=ask_path,
                        case=case,
                        phase=phase,
                        seq=seq,
                        concurrency=concurrency,
                        simulated_ip=ip,
                    )
                )
            records.extend(await asyncio.gather(*batch_tasks))

    duration = max(0.001, round(time.perf_counter() - started, 4))
    latencies = [r.latency_s for r in records]
    count = len(records)
    success_count = sum(1 for r in records if _is_successful_record(r))
    fallback_count = sum(1 for r in records if r.outcome == "extractive_fallback")
    rate_limited_count = sum(1 for r in records if r.outcome == "rate_limited")
    quote_mismatch_count = sum(1 for r in records if r.outcome == "quote_mismatch")
    error_count = sum(1 for r in records if _is_error_record(r))

    # 초반 20회(표본이 적으면 앞 20%, 최소 2건) vs 후반 20회 P50 비교
    window_size = min(20, max(2, count // 5)) if count >= 4 else 0
    first_p50: float | None = None
    last_p50: float | None = None
    degradation_pct: float | None = None
    if window_size >= 2:
        first_p50 = percentile(latencies[:window_size], 0.50)
        last_p50 = percentile(latencies[-window_size:], 0.50)
        if first_p50 > 0:
            degradation_pct = round(((last_p50 - first_p50) / first_p50) * 100.0, 2)

    summary = SoakSummary(
        total_requests=count,
        duration_seconds=duration,
        success_count=success_count,
        fallback_count=fallback_count,
        rate_limited_count=rate_limited_count,
        quote_mismatch_count=quote_mismatch_count,
        error_count=error_count,
        success_rate=round(success_count / count, 4) if count else 0.0,
        fallback_rate=round(fallback_count / count, 4) if count else 0.0,
        error_rate=round(error_count / count, 4) if count else 0.0,
        p50_seconds=percentile(latencies, 0.50),
        p95_seconds=percentile(latencies, 0.95),
        max_seconds=round(max(latencies), 4) if latencies else 0.0,
        window_size=window_size,
        first_window_p50_seconds=first_p50,
        last_window_p50_seconds=last_p50,
        p50_degradation_pct=degradation_pct,
        thermal_throttling_suspected=(degradation_pct is not None and degradation_pct >= 20.0),
        telemetry=summarize_telemetry(sampler.samples),
    )
    return summary, records, sampler.samples


def build_large_table_prompt(target_tokens: int = 6000) -> str:
    """8K 컨텍스트(`OLLAMA_CONTEXT_LENGTH=8192`)·VRAM OOM 검증용 가상 시험능력표 프롬프트."""
    header = (
        "아래는 KOLAS 내구도 시험용 가상 시험능력표다. "
        "마지막 행의 코드와 측정 범위를 한국어로 한 문장 요약하라.\n\n"
        "| 항목코드 | 시료유형 | 측정범위 | 허용오차 | 기준규격 |\n"
        "| --- | --- | --- | --- | --- |\n"
    )
    # 한글+기호 혼합 시 약 2.5~3자/토큰 기준 보수적으로 target_tokens * 2.5자 목표
    target_chars = max(1000, int(target_tokens * 2.5))
    rows: list[str] = []
    current_len = len(header)
    idx = 1
    while current_len < target_chars:
        row = f"| SIM-{idx:04d} | 모의 코팅편 {idx}형 | 0.3 ~ {10 + (idx % 20)} μm | ±0.5% | KS M SIM-{idx:03d} |\n"
        rows.append(row)
        current_len += len(row)
        idx += 1
    return header + "".join(rows)


async def run_context_stress(
    client: httpx.AsyncClient,
    *,
    mode: Literal["ask_api", "ollama_direct"] = "ask_api",
    api_prefix: str = "",
    ollama_base_url: str = "http://127.0.0.1:11434/v1",
    ollama_model: str = "qwen2.5:7b",
    iterations: int = 5,
    target_context_tokens: int = 6000,
    questions: Sequence[BenchmarkQuestion] = (),
    telemetry_interval: float = 2.0,
    server_pid: int | None = None,
    gpu_probe: Callable[[], dict[str, float | None] | None] = sample_gpu_metrics,
    rss_probe: Callable[[int | None], float | None] = sample_process_rss_mb,
) -> tuple[ContextStressSummary, list[RequestRecord], list[HardwareSample]]:
    """시나리오 3a: 큰 표·장문 컨텍스트 반복 투입으로 8GB VRAM OOM 여부를 검증한다."""
    phase = f"stress:{mode}"
    records: list[RequestRecord] = []
    prompt = build_large_table_prompt(target_context_tokens)
    ask_path = f"{_normalize_api_prefix(api_prefix)}/chat/ask"

    async with TelemetrySampler(
        phase=phase,
        interval_seconds=telemetry_interval,
        server_pid=server_pid,
        gpu_probe=gpu_probe,
        rss_probe=rss_probe,
    ) as sampler:
        if mode == "ask_api":
            # /chat/ask는 500자 입력 제한이 있으므로 표 해석 질문을 반복 투입한다.
            table_cases = [q for q in questions if "표" in q.question or "코드" in q.question]
            pool = table_cases or list(questions) or [
                BenchmarkQuestion(
                    case_id="STRESS-001",
                    question="모의 코팅편의 표면이 줄무늬일 때 접수 코드는 무엇인가요?",
                    role="guest",
                    expected_outcome="answered",
                )
            ]
            approx_chars = max(len(q.question) for q in pool)
            for idx in range(iterations):
                case = pool[idx % len(pool)]
                rec = await _send_ask_request(
                    client,
                    ask_path=ask_path,
                    case=case,
                    phase=phase,
                    seq=idx + 1,
                    concurrency=1,
                    simulated_ip=f"198.51.100.{(idx % 250) + 1}",
                )
                records.append(rec)
        else:
            approx_chars = len(prompt)
            endpoint = f"{ollama_base_url.rstrip('/')}/chat/completions"
            for idx in range(iterations):
                started = time.perf_counter()
                try:
                    resp = await client.post(
                        endpoint,
                        json={
                            "model": ollama_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0,
                            "max_tokens": 128,
                        },
                        headers={"Authorization": "Bearer ollama"},
                    )
                    elapsed = round(time.perf_counter() - started, 4)
                    if resp.status_code == 200:
                        outcome = "answered"
                        err = None
                    else:
                        outcome = "http_error"
                        err = f"HTTP {resp.status_code}"
                    records.append(
                        RequestRecord(
                            phase=phase,
                            seq=idx + 1,
                            concurrency=1,
                            case_id=f"CTX-{target_context_tokens}",
                            role="system",
                            http_status=resp.status_code,
                            outcome=outcome,
                            expected_outcome="answered",
                            latency_s=elapsed,
                            error=err,
                        )
                    )
                except httpx.TimeoutException as error:
                    records.append(
                        RequestRecord(
                            phase=phase,
                            seq=idx + 1,
                            concurrency=1,
                            case_id=f"CTX-{target_context_tokens}",
                            role="system",
                            outcome="timeout",
                            expected_outcome="answered",
                            latency_s=round(time.perf_counter() - started, 4),
                            error=type(error).__name__,
                        )
                    )
                except httpx.HTTPError as error:
                    records.append(
                        RequestRecord(
                            phase=phase,
                            seq=idx + 1,
                            concurrency=1,
                            case_id=f"CTX-{target_context_tokens}",
                            role="system",
                            outcome="connection_error",
                            expected_outcome="answered",
                            latency_s=round(time.perf_counter() - started, 4),
                            error=type(error).__name__,
                        )
                    )

    latencies = [r.latency_s for r in records]
    success_count = sum(1 for r in records if _is_successful_record(r))
    fallback_count = sum(1 for r in records if r.outcome == "extractive_fallback")
    oom_or_error_count = sum(1 for r in records if _is_error_record(r))

    summary = ContextStressSummary(
        mode=mode,
        total_requests=len(records),
        target_context_tokens=target_context_tokens,
        approx_prompt_chars=approx_chars,
        success_count=success_count,
        fallback_count=fallback_count,
        oom_or_error_count=oom_or_error_count,
        p50_seconds=percentile(latencies, 0.50),
        p95_seconds=percentile(latencies, 0.95),
        max_seconds=round(max(latencies), 4) if latencies else 0.0,
        telemetry=summarize_telemetry(sampler.samples),
    )
    return summary, records, sampler.samples


async def run_failover_check(
    client: httpx.AsyncClient,
    questions: Sequence[BenchmarkQuestion],
    *,
    api_prefix: str = "",
    iterations: int = 3,
    unique_ips: bool = True,
) -> tuple[FailoverCheckSummary, list[RequestRecord]]:
    """시나리오 3b: Ollama 지연/중단 시 FastAPI 생존 및 `extractive_fallback` 반환을 검증한다."""
    prefix = _normalize_api_prefix(api_prefix)
    ask_path = f"{prefix}/chat/ask"
    health_path = f"{prefix}/health"
    records: list[RequestRecord] = []

    for idx in range(iterations):
        case = questions[idx % len(questions)]
        ip = f"198.51.100.{(idx % 250) + 1}" if unique_ips else None
        rec = await _send_ask_request(
            client,
            ask_path=ask_path,
            case=case,
            phase="failover",
            seq=idx + 1,
            concurrency=1,
            simulated_ip=ip,
        )
        records.append(rec)

    try:
        health_resp = await client.get(health_path)
        health_ok = health_resp.status_code == 200
    except httpx.HTTPError:
        health_ok = False

    latencies = [r.latency_s for r in records]
    fallback_count = sum(1 for r in records if r.outcome == "extractive_fallback")
    fallback_with_citations = sum(
        1 for r in records if r.outcome == "extractive_fallback" and r.citation_count > 0
    )
    answered_count = sum(1 for r in records if r.outcome == "answered")
    server_error_count = sum(
        1 for r in records if _is_error_record(r) or (r.http_status is not None and r.http_status >= 500)
    )
    passed = (
        len(records) > 0
        and server_error_count == 0
        and fallback_count == len(records)
        and fallback_with_citations == len(records)
        and health_ok
    )

    return (
        FailoverCheckSummary(
            total_requests=len(records),
            fallback_count=fallback_count,
            fallback_with_citations_count=fallback_with_citations,
            answered_count=answered_count,
            server_error_count=server_error_count,
            health_ok_after=health_ok,
            passed=passed,
            p50_seconds=percentile(latencies, 0.50),
            p95_seconds=percentile(latencies, 0.95),
        ),
        records,
    )


def write_requests_csv(path: Path, records: Sequence[RequestRecord]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RequestRecord.model_fields.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.model_dump())
    return path


def write_telemetry_csv(path: Path, samples: Sequence[HardwareSample]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(HardwareSample.model_fields.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.model_dump())
    return path


def generate_decision_report(
    report: DurabilityReport,
    *,
    quality_summary: Mapping[str, Any] | None = None,
) -> str:
    """시스템 설계 11.4절 팀 의사결정 매트릭스 및 기능별 로컬 모델 적용 범위 초안을 생성한다."""
    lines: list[str] = [
        "# KOLAS RAG 내구도 평가 및 로컬 LLM 적용 범위 결정 리포트",
        "",
        f"- 측정 시각(UTC): `{report.timestamp}`",
        f"- 대상 서버: `{report.base_url}{report.api_prefix}` (`{report.target_label}` / `{report.platform}`)",
        "",
        "## 1. 운영 보안·환경 점검 요약",
        "",
    ]

    if report.ollama_env is not None:
        status = "통과" if report.ollama_env.all_matched else "미충족 항목 있음"
        lines.append(f"- Windows Ollama 환경변수(7종, `OLLAMA_CONTEXT_LENGTH=8192` 포함): **{status}**")
        if report.ollama_env.context_length_verified is not None:
            ctx_txt = "8192 이상 확인" if report.ollama_env.context_length_verified else "8192 미만 감지"
            lines.append(f"- Ollama `/api/ps` 컨텍스트 확인: **{ctx_txt}**")
    else:
        lines.append("- Windows Ollama 환경변수: *이번 실행에서 미점검*")

    if report.exposure is not None:
        exp_status = "통과" if report.exposure.passed else "차단 실패 항목 있음"
        lines.append(f"- 외부 데모 API 문서·지표 차단 (`{report.exposure.mode}`): **{exp_status}**")
    else:
        lines.append("- 외부 데모 API 문서·지표 차단: *이번 실행에서 미점검*")

    lines.extend(["", "## 2. 내구도 실측 결과 (KOLAS-015)", ""])

    if report.concurrency_levels:
        lines.extend(
            [
                "### 2.1 동시성 부하 테스트 (Concurrency Ramp-up)",
                "",
                "| 동시성 | 요청 수 | 성공률 | 폴백률 | 에러율 | P50(s) | P95(s) | 최대(s) | VRAM 피크(MB) | GPU 최고온도(°C) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lvl in report.concurrency_levels:
            vram = "-" if lvl.telemetry.vram_peak_mb is None else f"{lvl.telemetry.vram_peak_mb:.0f}"
            temp = "-" if lvl.telemetry.gpu_temp_max_c is None else f"{lvl.telemetry.gpu_temp_max_c:.1f}"
            lines.append(
                f"| {lvl.concurrency} | {lvl.total_requests} | {lvl.success_rate:.1%} | "
                f"{lvl.fallback_rate:.1%} | {lvl.error_rate:.1%} | {lvl.p50_seconds:.3f} | "
                f"{lvl.p95_seconds:.3f} | {lvl.max_seconds:.3f} | {vram} | {temp} |"
            )
        sat_text = (
            f"동시 {report.saturation_concurrency}명부터 폴백/에러 또는 성공률 95% 미만 발생"
            if report.saturation_concurrency is not None
            else "측정 범위 내 포화 임계치 미도달"
        )
        lines.extend(["", f"- 포화 임계 동시성: **{sat_text}**", ""])

    if report.soak is not None:
        soak = report.soak
        deg = "-" if soak.p50_degradation_pct is None else f"{soak.p50_degradation_pct:+.1f}%"
        vram_delta = (
            "-" if soak.telemetry.vram_delta_mb is None else f"{soak.telemetry.vram_delta_mb:+.1f} MB"
        )
        rss_delta = (
            "-" if soak.telemetry.rss_delta_mb is None else f"{soak.telemetry.rss_delta_mb:+.1f} MB"
        )
        temp_max = (
            "-" if soak.telemetry.gpu_temp_max_c is None else f"{soak.telemetry.gpu_temp_max_c:.1f}°C"
        )
        lines.extend(
            [
                "### 2.2 장시간 연속 가동 테스트 (Soak Test)",
                "",
                f"- 총 요청: `{soak.total_requests}`건 / 소요 `{soak.duration_seconds:.1f}`초",
                f"- 성공률: `{soak.success_rate:.1%}`, 폴백률: `{soak.fallback_rate:.1%}`, 에러율: `{soak.error_rate:.1%}`",
                f"- 지연시간: `P50={soak.p50_seconds:.3f}s`, `P95={soak.p95_seconds:.3f}s`, `Max={soak.max_seconds:.3f}s`",
                f"- 발열 스로틀링 (초반 vs 후반 {soak.window_size}건 P50 변화): `{deg}` "
                f"({'주의' if soak.thermal_throttling_suspected else '안정'})",
                f"- GPU 최고온도: `{temp_max}` / VRAM 변화: `{vram_delta}` / 서버 RSS 변화: `{rss_delta}`",
                "",
            ]
        )

    if report.context_stress is not None:
        st = report.context_stress
        lines.extend(
            [
                "### 2.3 한계 컨텍스트 부하 테스트 (Context Stress)",
                "",
                f"- 모드: `{st.mode}` (목표 `{st.target_context_tokens}` 토큰, 약 `{st.approx_prompt_chars}`자, `{st.total_requests}`회)",
                f"- 성공: `{st.success_count}`, 폴백: `{st.fallback_count}`, OOM/에러: `{st.oom_or_error_count}`, "
                f"`P95={st.p95_seconds:.3f}s`",
                "",
            ]
        )

    if report.failover is not None:
        fo = report.failover
        lines.extend(
            [
                "### 2.4 모델 지연/중단 복원력 테스트 (Failover)",
                "",
                f"- 판정: **{'통과' if fo.passed else '실패'}** "
                f"(폴백 `{fo.fallback_count}/{fo.total_requests}`, 원문 인용 포함 `{fo.fallback_with_citations_count}`, "
                f"서버 5xx/오류 `{fo.server_error_count}`, 종료 후 `/health` {'정상' if fo.health_ok_after else '비정상'})",
                "",
            ]
        )

    lines.extend(["## 3. KOLAS-013 품질 평가 연계", ""])
    if quality_summary:
        summaries = quality_summary.get("summaries")
        if isinstance(summaries, list) and summaries and isinstance(summaries[0], Mapping):
            lines.extend(
                [
                    "| 대상 | 모델 | 스키마 | 인용 | 규칙 | 평균/최저 통과율 | P95(s) | 1,000건 비용($) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for item in summaries:
                schema_r = "-" if item.get("schema_pass_rate") is None else f"{item['schema_pass_rate']:.1%}"
                quote_r = "-" if item.get("quote_pass_rate") is None else f"{item['quote_pass_rate']:.1%}"
                rule_r = "-" if item.get("rule_pass_rate") is None else f"{item['rule_pass_rate']:.1%}"
                avg_r = "-" if item.get("avg_pass_rate") is None else f"{item['avg_pass_rate']:.1%}"
                min_r = "-" if item.get("min_pass_rate") is None else f"{item['min_pass_rate']:.1%}"
                p95_s = "-" if item.get("p95_seconds") is None else f"{item['p95_seconds']:.3f}"
                cost_k = "-" if item.get("cost_per_1k_usd") is None else f"{item['cost_per_1k_usd']:.2f}"
                lines.append(
                    f"| {item.get('target', '-')} | `{item.get('model', '-')}` | {schema_r} | "
                    f"{quote_r} | {rule_r} | {avg_r} / {min_r} | {p95_s} | {cost_k} |"
                )
        else:
            lines.append("```json")
            lines.append(json.dumps(quality_summary, ensure_ascii=False, indent=2))
            lines.append("```")
    else:
        lines.append(
            "- *`KOLAS-013` 품질 리포트(`evals/quality_report.json`)가 아직 연결되지 않았습니다. "
            "품질 평가 완료 후 `--quality-summary evals/quality_report.json`으로 재실행해 최종 적용 범위를 확정합니다.*"
        )

    # 실측 기반 기능별 적용 범위 권장안
    high_concurrency_ok = (
        report.saturation_concurrency is None or report.saturation_concurrency >= 5
    )
    lines.extend(
        [
            "",
            "## 4. 팀 기술 선정 의사결정 매트릭스 (설계 11.4절)",
            "",
            "| 선택지 | 장점 | 한계 / 주의점 | 적합한 상황 |",
            "| --- | --- | --- | --- |",
            "| **A. 100% 로컬 LLM (Ollama)** | 기준 문서 외부 반출 0%, API 호출 비용 0원 | 노트북 GPU 동시성 한계, 고난도 표/복합 비교 정확도 확인 필요 | 보안 최우선, 소규모 내부 사용 또는 사내 GPU 서버 확보 시 |",
            "| **B. 100% OpenAI API (ZDR 전제)** | 표·수치 비교 정확도, 높은 동시성 내구도, 발열·OOM 부담 없음 | 원문 외부 전송(ZDR·전용망 필요), 호출 비용 발생 | 동시 사용자가 많고 최고 답변 품질이 필수일 때 |",
            "| **C. 보안등급별 하이브리드 (권장 절충안)** | `public`/허용 `internal`은 클라우드로 품질·동시성 확보, `confidential`/`MPI`는 로컬 격리 | `app/core/llm.py` 게이트웨이 정책 유지 필요 | 보안 규정 준수와 품질·동시성 균형이 모두 필요할 때 |",
            "",
            "### 기능별 로컬 모델 적용 범위 잠정안 (KOLAS-013 결과 반영 전/후 확정)",
            "",
            "| 기능 / 경로 | 권장 실행 주체 | 근거 |",
            "| --- | --- | --- |",
            "| `direct_lookup` (문서·절 직접 조회) | **LLM 미사용 (PostgreSQL 직접 반환)** | 모델 지연·환각 0%, 동시성 부담 없음 |",
            "| `confidential` / `MPI` 기밀 규정 질의 | **로컬 Ollama 고정 (Fail-Closed)** | 외부 반출 원천 차단 원칙 |",
            f"| `public` / `internal` 일반 규정 (`reg_qa`) | **{'로컬 Ollama 우선' if high_concurrency_ok else '로컬/하이브리드 검토'}** | 동시성·발열 실측 및 KOLAS-013 정답률 기준 결정 |",
            "| 복합 수치 비교(`threshold_compare`) · 대형 표 해석 | **KOLAS-013 유형별 정답률 확인 후 로컬 vs 상위 OpenAI 결정** | 스키마·인용 통과율 및 수치 판정 정확도 기준 |",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_int_list(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v < 1 for v in values):
        raise ValueError("동시성 목록은 1 이상의 정수여야 합니다.")
    return values


async def _run_cli(args: argparse.Namespace) -> int:
    scenarios = {item.strip().lower() for item in args.scenarios.split(",") if item.strip()}
    questions = load_benchmark_questions(Path(args.questions), llm_only=not args.include_non_llm)
    api_prefix = _normalize_api_prefix(args.api_prefix)
    timeout = httpx.Timeout(args.http_timeout)

    ollama_env_summary: OllamaEnvSummary | None = None
    exposure_summary: ExposureCheckSummary | None = None
    concurrency_levels: list[ConcurrencyLevelSummary] = []
    saturation_concurrency: int | None = None
    soak_summary: SoakSummary | None = None
    stress_summary: ContextStressSummary | None = None
    failover_summary: FailoverCheckSummary | None = None

    all_records: list[RequestRecord] = []
    all_samples: list[HardwareSample] = []

    if args.check_ollama_env:
        ollama_env_summary = await check_ollama_env(ollama_url=args.ollama_url)

    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=timeout) as client:
        if "exposure" in scenarios:
            exposure_summary = await check_exposure(
                client,
                base_url=args.base_url,
                mode=args.exposure_mode,
            )

        if "concurrency" in scenarios:
            levels = _parse_int_list(args.concurrency)
            (
                concurrency_levels,
                saturation_concurrency,
                c_records,
                c_samples,
            ) = await run_concurrency_ramp(
                client,
                questions,
                api_prefix=api_prefix,
                concurrency_levels=levels,
                requests_per_level=args.requests_per_level,
                unique_ips=not args.single_ip,
                telemetry_interval=args.telemetry_interval,
                server_pid=args.server_pid,
            )
            all_records.extend(c_records)
            all_samples.extend(c_samples)

        if "soak" in scenarios:
            soak_summary, s_records, s_samples = await run_soak_test(
                client,
                questions,
                api_prefix=api_prefix,
                total_requests=args.soak_requests,
                max_duration_seconds=args.soak_duration_seconds,
                concurrency=args.soak_concurrency,
                unique_ips=not args.single_ip,
                telemetry_interval=args.telemetry_interval,
                server_pid=args.server_pid,
            )
            all_records.extend(s_records)
            all_samples.extend(s_samples)

        if "stress" in scenarios:
            stress_summary, st_records, st_samples = await run_context_stress(
                client,
                mode=args.stress_mode,
                api_prefix=api_prefix,
                ollama_base_url=args.ollama_url,
                ollama_model=args.ollama_model,
                iterations=args.stress_iterations,
                target_context_tokens=args.stress_tokens,
                questions=questions,
                telemetry_interval=args.telemetry_interval,
                server_pid=args.server_pid,
            )
            all_records.extend(st_records)
            all_samples.extend(st_samples)

        if "failover" in scenarios:
            failover_summary, f_records = await run_failover_check(
                client,
                questions,
                api_prefix=api_prefix,
                iterations=args.failover_iterations,
                unique_ips=not args.single_ip,
            )
            all_records.extend(f_records)

    report = DurabilityReport(
        timestamp=_utc_now_iso(),
        base_url=args.base_url,
        api_prefix=api_prefix,
        target_label=args.target_label,
        platform=f"{platform.system()} {platform.release()}",
        ollama_env=ollama_env_summary,
        exposure=exposure_summary,
        concurrency_levels=concurrency_levels,
        saturation_concurrency=saturation_concurrency,
        soak=soak_summary,
        context_stress=stress_summary,
        failover=failover_summary,
    )

    quality_summary: dict[str, Any] | None = None
    if args.quality_summary:
        q_path = Path(args.quality_summary)
        if q_path.exists():
            quality_summary = json.loads(q_path.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "durability_summary.json"
    summary_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    req_path = write_requests_csv(out_dir / "durability_requests.csv", all_records)
    tel_path = write_telemetry_csv(out_dir / "durability_telemetry.csv", all_samples)
    md_path = out_dir / "durability_decision_report.md"
    md_path.write_text(
        generate_decision_report(report, quality_summary=quality_summary),
        encoding="utf-8",
    )

    print(f"\n[KOLAS-015 내구도 평가 완료] 대상: {args.base_url}{api_prefix}")
    if exposure_summary is not None:
        print(f" - 노출 경로 차단({exposure_summary.mode}): {'PASS' if exposure_summary.passed else 'FAIL'}")
    if ollama_env_summary is not None:
        print(f" - Ollama 환경변수 7종: {'PASS' if ollama_env_summary.all_matched else 'CHECK'}")
    for lvl in concurrency_levels:
        print(
            f" - 동시성 c={lvl.concurrency:<2}: 성공 {lvl.success_rate:>5.1%} | "
            f"폴백 {lvl.fallback_rate:>5.1%} | P50 {lvl.p50_seconds:.3f}s | P95 {lvl.p95_seconds:.3f}s"
        )
    if soak_summary is not None:
        print(
            f" - Soak ({soak_summary.total_requests}건): 성공 {soak_summary.success_rate:.1%} | "
            f"P95 {soak_summary.p95_seconds:.3f}s | 스로틀링 변화 {soak_summary.p50_degradation_pct}%"
        )
    if failover_summary is not None:
        print(
            f" - Failover: {'PASS' if failover_summary.passed else 'FAIL'} "
            f"(fallback {failover_summary.fallback_count}/{failover_summary.total_requests})"
        )
    print(f"요약 JSON : {summary_path}")
    print(f"요청 CSV  : {req_path}")
    print(f"계측 CSV  : {tel_path}")
    print(f"결정 문서 : {md_path}")

    failed = False
    if exposure_summary is not None and not exposure_summary.passed:
        failed = True
    if failover_summary is not None and not failover_summary.passed:
        failed = True
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KOLAS RAG Windows 실행·내구도 평가 및 외부 노출 차단 검증 CLI"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="대상 서버 URL")
    parser.add_argument(
        "--api-prefix",
        default="",
        help="API 접두어 (FastAPI 직접: '', Caddy/터널 경유: '/api')",
    )
    parser.add_argument(
        "--scenarios",
        default="exposure,concurrency,soak",
        help="실행 시나리오 콤마 구분: exposure,concurrency,soak,stress,failover",
    )
    parser.add_argument(
        "--exposure-mode",
        choices=["caddy", "fastapi_prod"],
        default="fastapi_prod",
        help="노출 차단 검증 모드 (Caddy/터널: caddy, FastAPI 직접: fastapi_prod)",
    )
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="질문셋 JSON 경로")
    parser.add_argument(
        "--include-non-llm",
        action="store_true",
        help="direct_lookup·no_evidence 질문도 부하 풀에 포함",
    )
    parser.add_argument(
        "--concurrency",
        default="1,2,5,10,20",
        help="동시성 단계 (예: 1,2,5,10,20)",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=None,
        help="각 동시성 단계별 총 요청 수 (미지정 시 동시성 수와 동일)",
    )
    parser.add_argument(
        "--single-ip",
        action="store_true",
        help="가상 사용자별 CF-Connecting-IP 분산을 끄고 단일 IP로 요청 (Rate Limit 확인용)",
    )
    parser.add_argument("--soak-requests", type=int, default=200, help="Soak 총 요청 수 (기본 200)")
    parser.add_argument(
        "--soak-duration-seconds",
        type=float,
        default=None,
        help="Soak 최대 실행 시간(초, 도달 시 조기 종료)",
    )
    parser.add_argument("--soak-concurrency", type=int, default=1, help="Soak 동시 요청 수 (기본 1)")
    parser.add_argument(
        "--stress-mode",
        choices=["ask_api", "ollama_direct"],
        default="ask_api",
        help="한계 컨텍스트 테스트 대상 (ask_api 또는 ollama_direct)",
    )
    parser.add_argument("--stress-iterations", type=int, default=5, help="Stress 반복 횟수")
    parser.add_argument("--stress-tokens", type=int, default=6000, help="ollama_direct 목표 컨텍스트 토큰")
    parser.add_argument("--failover-iterations", type=int, default=3, help="Failover 확인 요청 수")
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434/v1",
        help="Ollama 엔드포인트 (환경변수 점검 `/api/ps` 및 stress ollama_direct용)",
    )
    parser.add_argument("--ollama-model", default="qwen2.5:7b", help="stress ollama_direct 대상 모델")
    parser.add_argument(
        "--check-ollama-env",
        action="store_true",
        help="Windows Ollama 필수 환경변수 7종 및 /api/ps 컨텍스트 길이 점검",
    )
    parser.add_argument("--server-pid", type=int, default=None, help="FastAPI 서버 PID (RSS 계측용)")
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=2.0,
        help="GPU/RSS 샘플링 주기(초)",
    )
    parser.add_argument("--http-timeout", type=float, default=120.0, help="HTTP 클라이언트 타임아웃(초)")
    parser.add_argument("--target-label", default="local_ollama", help="리포트 표기용 대상 라벨")
    parser.add_argument(
        "--quality-summary",
        default="",
        help="KOLAS-013 품질 리포트 JSON 경로 (예: evals/quality_report.json)",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="결과 저장 디렉터리")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
