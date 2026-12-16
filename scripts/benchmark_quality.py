"""KOLAS 모델 품질·지연시간·비용 비교 벤치마크 CLI (`KOLAS-013`).

허용된 가상 문서와 고정 검색 설정(`evals/retrieval_config.json`)으로 질문별 후보와 순서를
1회만 확정한 뒤 로컬(Ollama)·`gpt-6-luna`·상위 OpenAI 모델을 동일 조건에서 비교한다.

사용 예:
    # 로컬 Ollama 단독 3회 반복 평가 (인메모리 SQLite + Qdrant)
    uv run python scripts/benchmark_quality.py --targets local --runs 3

    # 로컬 vs gpt-6-luna vs 상위 OpenAI 모델 + 고정 상위 모델 LLM Judge (가상 자료 전용)
    BENCHMARK_ALLOW_CLOUD=true uv run python scripts/benchmark_quality.py \
        --targets local,openai,openai_upper --runs 3 --with-judge --judge-model gpt-6.3-astra

    # 로컬 모델 후보 교체 비교 (예: exaone3.5:7.8b)
    uv run python scripts/benchmark_quality.py --targets local --local-model exaone3.5:7.8b --runs 3
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.chat.services.quality_eval import (  # noqa: E402
    CANONICAL_TYPES,
    QualityBenchmarkReport,
    append_quality_history_csv,
    load_fixed_retrieval_config,
    load_quality_cases,
    prepare_cases,
    run_quality_benchmark,
    write_quality_compare_csv,
    write_quality_failures_csv,
    write_quality_report_json,
)
from app.core.config import Settings, settings  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.core.embeddings import get_embedder, get_reranker  # noqa: E402
from app.core.llm import LLMGateway, ModelTarget  # noqa: E402
from app.core.vector_store import (  # noqa: E402
    SectionRecord,
    ensure_collection,
    get_qdrant,
    index_sections,
)
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables  # noqa: E402
from app.ingestion.services.markdown_parser import parse_markdown_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCS = ROOT / "tests" / "fixtures" / "kolas" / "documents"
DEFAULT_QUESTIONS = ROOT / "tests" / "fixtures" / "kolas" / "questions.json"
DEFAULT_RETRIEVAL_CONFIG = ROOT / "evals" / "retrieval_config.json"
DEFAULT_OUT_DIR = ROOT / "evals"
VALID_TARGETS: tuple[ModelTarget, ...] = ("local", "openai", "openai_upper")


def _setup_fixture_env(documents_dir: Path, embedder) -> tuple[Session, QdrantClient]:
    engine = create_engine("sqlite://")
    create_ingestion_tables(engine)
    session = Session(engine)
    repo = DocumentRepository()
    for path in sorted(documents_dir.glob("*.md")):
        repo.save_document(session, parse_markdown_file(path))

    client = QdrantClient(":memory:")
    ensure_collection(client)
    records = [
        SectionRecord(
            section_id=section.section_id,
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            iso_clause=doc.iso_clause,
            section_code=section.section_code,
            version=doc.version,
            is_current=doc.is_current,
            security_level=doc.security_level,
            required_permission=doc.required_read_permission,
            contextualized_content=section.contextualized_content,
        )
        for section, doc in repo.list_sections_with_document(session)
    ]
    index_sections(client, embedder, records)
    return session, client


def _parse_targets(raw: str) -> list[ModelTarget]:
    targets: list[ModelTarget] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        if cleaned not in VALID_TARGETS:
            raise ValueError(
                f"지원하지 않는 target입니다: {cleaned!r} (가능: {', '.join(VALID_TARGETS)})"
            )
        target = cast(ModelTarget, cleaned)
        if target not in targets:
            targets.append(target)
    if not targets:
        raise ValueError("최소 1개 이상의 --targets를 지정해야 합니다.")
    return targets


def _build_runtime_settings(args: argparse.Namespace) -> Settings:
    updates: dict[str, object] = {}
    if args.local_model:
        updates["llm_local_model"] = args.local_model
    if args.openai_model:
        updates["openai_model"] = args.openai_model
    if args.openai_upper_model:
        updates["openai_upper_model"] = args.openai_upper_model
    if args.judge_model:
        updates["openai_judge_model"] = args.judge_model
    if args.judge_effort:
        updates["openai_judge_reasoning_effort"] = args.judge_effort
    return settings.model_copy(update=updates) if updates else settings


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


async def _run_cli(args: argparse.Namespace) -> int:
    targets = _parse_targets(args.targets)
    cfg = _build_runtime_settings(args)
    cases = load_quality_cases(Path(args.questions))
    retrieval_cfg = load_fixed_retrieval_config(Path(args.retrieval_config))

    if (any(t != "local" for t in targets) or args.with_judge) and not cfg.benchmark_allow_cloud:
        print(
            "[안내] BENCHMARK_ALLOW_CLOUD=false 상태입니다. "
            "클라우드 모델 및 LLM Judge 호출은 보안 게이트웨이에 의해 차단(blocked)됩니다."
        )

    embedder = get_embedder()
    reranker = get_reranker() if retrieval_cfg.use_rerank else None
    gateway = LLMGateway(cfg)

    if args.use_live_db:
        session = SessionLocal()
        client = get_qdrant()
    else:
        session, client = _setup_fixture_env(Path(args.documents), embedder)

    try:
        try:
            prepared = await prepare_cases(
                cases,
                session=session,
                client=client,
                embedder=embedder,
                reranker=reranker,
                retrieval_config=retrieval_cfg,
                rewriter=gateway if retrieval_cfg.rewrite_mode != "none" else None,
                threshold_override=args.threshold,
            )
        finally:
            session.close()
            client.close()

        model_names: dict[ModelTarget, str] = {
            "local": cfg.llm_local_model,
            "openai": cfg.openai_model,
            "openai_upper": cfg.openai_upper_model,
        }
        judge_model_name = (
            (cfg.openai_judge_model or cfg.openai_upper_model) if args.with_judge else None
        )

        results_by_target, summaries = await run_quality_benchmark(
            prepared,
            targets=targets,
            gateway=gateway,
            model_names=model_names,
            runs=args.runs,
            use_judge=args.with_judge,
            judge_model=judge_model_name,
            judge_reasoning_effort=cfg.openai_judge_reasoning_effort,
        )
    finally:
        await gateway.aclose()

    print(
        f"\n[고정 검색 설정] {retrieval_cfg.selected_label} "
        f"(search={retrieval_cfg.search_mode}, rerank={retrieval_cfg.use_rerank}, "
        f"rewrite={retrieval_cfg.rewrite_mode}, k={retrieval_cfg.top_k}, "
        f"threshold={args.threshold if args.threshold is not None else retrieval_cfg.recommended_rerank_threshold})"
    )
    print(
        f"\n{'target':<13} {'model':<16} {'schema':>7} {'quote':>7} {'source':>7} "
        f"{'perm':>6} {'rule':>6} {'judge(g/a)':>11} {'avg/min':>11} "
        f"{'P50/P95(s)':>13} {'$/1K':>8}"
    )
    for s in summaries:
        judge_col = (
            f"{_fmt_pct(s.judge_grounded_rate)}/{_fmt_pct(s.judge_answers_rate)}"
            if s.judge_evaluated_count
            else "-"
        )
        pass_col = f"{s.avg_pass_rate:.0%}/{s.min_pass_rate:.0%}"
        lat_col = f"{s.p50_seconds:.2f}/{s.p95_seconds:.2f}"
        print(
            f"{s.target:<13} {s.model:<16} {_fmt_pct(s.schema_pass_rate):>7} "
            f"{_fmt_pct(s.quote_pass_rate):>7} {_fmt_pct(s.source_acc_rate):>7} "
            f"{s.permission_pass_rate:>6.0%} {s.rule_pass_rate:>6.0%} {judge_col:>11} "
            f"{pass_col:>11} {lat_col:>13} {s.cost_per_1k_usd:>8.3f}"
        )

    print(f"\n{'target':<13} " + " ".join(f"{t:>12}" for t in CANONICAL_TYPES))
    for s in summaries:
        print(
            f"{s.target:<13} "
            + " ".join(f"{_fmt_pct(s.by_type.get(t)):>12}" for t in CANONICAL_TYPES)
        )

    out_dir = Path(args.out_dir)
    history_path = append_quality_history_csv(
        out_dir / "quality_history.csv",
        summaries,
        retrieval_label=retrieval_cfg.selected_label,
    )
    compare_path = write_quality_compare_csv(
        out_dir / "quality_compare.csv",
        results_by_target,
    )
    failures_path = write_quality_failures_csv(
        out_dir / "quality_failures.csv",
        results_by_target,
    )
    report = QualityBenchmarkReport(
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        runs=args.runs,
        use_judge=args.with_judge,
        judge_model=judge_model_name,
        retrieval_config=retrieval_cfg,
        summaries=summaries,
        results_by_target={k: v for k, v in results_by_target.items()},
    )
    report_path = write_quality_report_json(out_dir / "quality_report.json", report)

    print(f"\n이력 저장: {history_path}")
    print(f"비교 저장: {compare_path}")
    print(f"실패 저장: {failures_path}")
    print(f"리포트 저장: {report_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="KOLAS 로컬 LLM vs OpenAI 모델 품질 평가 CLI")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="평가 질문 JSON 경로")
    parser.add_argument("--documents", default=str(DEFAULT_DOCS), help="가상 문서 Markdown 디렉터리")
    parser.add_argument(
        "--retrieval-config",
        default=str(DEFAULT_RETRIEVAL_CONFIG),
        help="KOLAS-012에서 확정한 고정 검색 설정 JSON 경로",
    )
    parser.add_argument("--use-live-db", action="store_true", help="실제 PostgreSQL + Qdrant 사용")
    parser.add_argument(
        "--targets",
        default="local,openai,openai_upper",
        help="비교할 모델 대상 목록 (콤마 구분: local,openai,openai_upper)",
    )
    parser.add_argument("--runs", type=int, default=3, help="동일 평가셋 반복 횟수 (기본 3)")
    parser.add_argument("--local-model", default="", help="로컬 Ollama 모델명 재지정")
    parser.add_argument("--openai-model", default="", help="OpenAI 기준선 모델명 재지정")
    parser.add_argument("--openai-upper-model", default="", help="OpenAI 상위 모델명 재지정")
    parser.add_argument(
        "--with-judge",
        action="store_true",
        help="1~2단계 통과 답변에 고정 상위 OpenAI 모델 LLM Judge(grounded·answers_question) 적용",
    )
    parser.add_argument("--judge-model", default="", help="고정 LLM Judge 모델명 재지정")
    parser.add_argument(
        "--judge-effort",
        default="medium",
        help="LLM Judge reasoning effort (기본 medium)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="리랭크 점수 임계값 재지정 (미지정 시 retrieval_config.json 값 사용)",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="결과 CSV/JSON 저장 디렉터리")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
