# Windows 운영 서버 실행 및 내구도 검증 런북 (KOLAS-015)

대상 서버: **Windows 노트북 (Ryzen CPU, 32GB RAM, RTX 3070 Ti 8GB VRAM)** — 100% Windows 네이티브 실행(WSL/Docker 미사용).

## 1. Windows Ollama 필수 환경변수 (7종)

8GB VRAM OOM 방지와 긴 후보 5개 컨텍스트 보존(`OLLAMA_CONTEXT_LENGTH=8192`)을 위해 PowerShell(관리자)에서 환경변수를 등록하고 Ollama를 재시작한다.

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_HOST", "127.0.0.1:11434", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "30m", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "2", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")
```

Ollama 재시작 후 모델 준비:

```powershell
ollama pull qwen2.5:7b
ollama ps
```

전원 안정성 확인:
- Windows 전원 옵션: **고성능**, 전원 연결 시 절전 모드 **사용 안 함**
- NVIDIA 제어판 → 3D 설정 관리 → 전원 관리 모드: **최고 성능 선호**

## 2. 운영 모드 서버 기동 (`ENV=prod`, `--workers 1`)

`.env` 핵심 확인:

```dotenv
ENV=prod
EMBEDDING_DEVICE=cpu
LLM_PROVIDER=local
LLM_LOCAL_BASE_URL=http://127.0.0.1:11434/v1
LLM_LOCAL_MODEL=qwen2.5:7b
OLLAMA_CONTEXT_LENGTH=8192
BENCHMARK_ALLOW_CLOUD=false
MAX_CONCURRENT_LLM=2
```

1. **PostgreSQL 16 + Qdrant (Windows 네이티브)** 기동 (`127.0.0.1:5432`, `127.0.0.1:6333`).
2. **FastAPI 단일 워커 기동** (임베딩·리랭커 RAM 중복 적재 방지):
   ```powershell
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```
3. **Caddy 리버스 프록시 기동** (저장소 루트에서 실행, `127.0.0.1:8080` 바인딩):
   ```powershell
   caddy run --config deploy/Caddyfile
   ```
4. **외부 데모 시 Cloudflare Quick Tunnel 기동**:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8080
   ```

## 3. 내구도 및 외부 노출 차단 검증 (`scripts/benchmark_durability.py`)

### 3.1 Caddy / 외부 터널 API 문서·지표 차단 검증

```powershell
uv run python scripts/benchmark_durability.py `
  --base-url http://127.0.0.1:8080 `
  --api-prefix /api `
  --scenarios exposure `
  --exposure-mode caddy `
  --check-ollama-env
```

외부 Quick Tunnel을 연 뒤에는 `--base-url https://<생성된-주소>.trycloudflare.com`으로도 동일하게 검증해 `/docs`, `/redoc`, `/openapi.json`, `/metrics`, `/api/docs`, `/api/metrics`가 모두 `403`인지 확인한다.

### 3.2 동시성 부하 + 장시간 연속 가동(Soak) + VRAM/온도/RSS 기록

FastAPI PID(`Get-Process python`)를 확인한 뒤 실행한다:

```powershell
uv run python scripts/benchmark_durability.py `
  --base-url http://127.0.0.1:8080 `
  --api-prefix /api `
  --scenarios exposure,concurrency,soak `
  --exposure-mode caddy `
  --concurrency 1,2,5,10,20 `
  --requests-per-level 10 `
  --soak-requests 200 `
  --server-pid <FASTAPI_PID> `
  --check-ollama-env `
  --target-label windows_rtx3070ti_qwen2.5_7b `
  --out-dir evals
```

### 3.3 8K 컨텍스트 한계 입력 및 Ollama 장애 복원력(Failover) 검증

```powershell
# 8K 컨텍스트 대형 표 반복 투입 (OOM 여부 및 VRAM 피크 확인)
uv run python scripts/benchmark_durability.py `
  --base-url http://127.0.0.1:8000 `
  --scenarios stress `
  --stress-mode ollama_direct `
  --stress-tokens 6500 `
  --stress-iterations 5 `
  --ollama-model qwen2.5:7b

# Ollama를 일시 중지한 상태에서 FastAPI 생존 및 extractive_fallback 확인
uv run python scripts/benchmark_durability.py `
  --base-url http://127.0.0.1:8000 `
  --scenarios failover `
  --failover-iterations 3
```

### 3.4 KOLAS-013 품질 결과와 최종 의사결정 리포트 병합

`KOLAS-013` 실행 결과(`evals/quality_report.json`)가 준비되면 `--quality-summary evals/quality_report.json`을 붙여 `evals/durability_decision_report.md`에 품질·내구도 근거를 함께 기록한다.
