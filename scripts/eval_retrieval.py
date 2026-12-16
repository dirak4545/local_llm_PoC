"""KOLAS 검색 실험 CLI (`dense` / `hybrid` / `hybrid+rerank` 및 `none` / `rewrite` / `multi`).

사용 예:
    # 가상 문서 픽스처로 dense · hybrid · hybrid+rerank 비교 (인메모리 SQLite + Qdrant)
    uv run python scripts/eval_retrieval.py

    # 질문 재작성(`none`, `rewrite`, `multi`)까지 함께 비교
    uv run python scripts/eval_retrieval.py --with-rewrite --rewrite-target local

    # 운영/개발용 PostgreSQL + Qdrant에 적재된 실제 데이터로 평가
    uv run python scripts/eval_retrieval.py --use-live-db --questions tests/fixtures/kolas/questions.json
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.chat.services.retrieval_eval import (  # noqa: E402
    RetrievalExperimentConfig,
    append_history_csv,
    default_experiment_matrix,
    load_eval_cases,
    run_retrieval_experiment,
    select_recommended_config,
    summarize_retrieval_results,
    write_compare_csv,
    write_recommended_config_json,
)
from app.chat.services.retriever import TOP_K  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.core.embeddings import get_embedder, get_reranker  # noqa: E402
from app.core.llm import get_llm_gateway  # noqa: E402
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
DEFAULT_OUT_DIR = ROOT / "evals"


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


def _parse_configs(args: argparse.Namespace) -> list[RetrievalExperimentConfig]:
    if not args.configs:
        return default_experiment_matrix(
            top_k=args.k,
            include_rewrite=args.with_rewrite,
            include_direct_lookup=args.include_direct_lookup,
        )
    configs: list[RetrievalExperimentConfig] = []
    for raw in args.configs.split(","):
        token = raw.strip()
        if not token:
            continue
        parts = token.split("+")
        search_mode = parts[0]
        use_rerank = "rerank" in parts[1:]
        rewrite_mode = "multi" if "multi" in parts[1:] else (
            "rewrite" if "rewrite" in parts[1:] else "none"
        )
        configs.append(
            RetrievalExperimentConfig(
                label=token,
                search_mode=search_mode,  # type: ignore[arg-type]
                use_rerank=use_rerank,
                rewrite_mode=rewrite_mode,  # type: ignore[arg-type]
                top_k=args.k,
                include_direct_lookup=args.include_direct_lookup,
            )
        )
    return configs


async def _run_cli(args: argparse.Namespace) -> int:
    cases = load_eval_cases(Path(args.questions))
    configs = _parse_configs(args)
    need_reranker = any(c.use_rerank for c in configs)
    need_rewriter = any(c.rewrite_mode != "none" for c in configs)

    embedder = get_embedder()
    reranker = get_reranker() if need_reranker else None
    rewriter = get_llm_gateway() if need_rewriter else None

    if args.use_live_db:
        session = SessionLocal()
        client = get_qdrant()
    else:
        session, client = _setup_fixture_env(Path(args.documents), embedder)

    try:
        runs_by_label = {}
        summaries = []
        for cfg in configs:
            rows = await run_retrieval_experiment(
                cases,
                session=session,
                client=client,
                embedder=embedder,
                reranker=reranker,
                config=cfg,
                rewriter=rewriter,
                rewrite_target=args.rewrite_target,
            )
            summary = summarize_retrieval_results(cfg, rows)
            runs_by_label[cfg.label] = rows
            summaries.append(summary)
    finally:
        session.close()
        client.close()

    print(
        f"\n{'설정':<24} {'Hit@k':>6} {'MRR':>6} {'Recall':>7} "
        f"{'평균(s)':>8} {'P95(s)':>8} {'답변최저':>8} {'무근거최고':>9} {'유출':>4}"
    )
    for s in summaries:
        min_ans = "-" if s.min_answerable_top_score is None else f"{s.min_answerable_top_score:.3f}"
        max_no = "-" if s.max_no_evidence_top_score is None else f"{s.max_no_evidence_top_score:.3f}"
        print(
            f"{s.label:<24} {s.hit_at_k:>6.0%} {s.mrr:>6.3f} {s.recall_at_k:>7.0%} "
            f"{s.avg_seconds:>8.3f} {s.p95_seconds:>8.3f} {min_ans:>8} {max_no:>9} {s.leak_count:>4}"
        )

    out_dir = Path(args.out_dir)
    history_path = append_history_csv(out_dir / "retrieval_history.csv", summaries)
    compare_path = write_compare_csv(out_dir / "retrieval_compare.csv", runs_by_label)
    fixed = select_recommended_config(summaries)
    config_path = write_recommended_config_json(out_dir / "retrieval_config.json", fixed)

    print(
        f"\n권장 고정 설정: {fixed.selected_label} "
        f"(search={fixed.search_mode}, rerank={fixed.use_rerank}, "
        f"rewrite={fixed.rewrite_mode}, k={fixed.top_k}, "
        f"threshold={fixed.recommended_rerank_threshold})"
    )
    print(f"이력 저장: {history_path}")
    print(f"비교 저장: {compare_path}")
    print(f"설정 저장: {config_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="KOLAS 검색 실험 및 평가 CLI")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="평가 질문 JSON 경로")
    parser.add_argument("--documents", default=str(DEFAULT_DOCS), help="픽스처 Markdown 디렉터리")
    parser.add_argument("--use-live-db", action="store_true", help="실제 PostgreSQL + Qdrant 사용")
    parser.add_argument("--k", type=int, default=TOP_K, help="상위 반환 개수 (기본 5)")
    parser.add_argument("--with-rewrite", action="store_true", help="rewrite, multi 설정도 함께 비교")
    parser.add_argument(
        "--configs",
        default="",
        help="직접 지정 예: dense,hybrid,hybrid+rerank,hybrid+rerank+rewrite,hybrid+rerank+multi",
    )
    parser.add_argument(
        "--rewrite-target",
        default=None,
        choices=["local", "openai", "openai_upper"],
        help="질문 재작성에 사용할 모델 공급자",
    )
    parser.add_argument(
        "--include-direct-lookup",
        action="store_true",
        help="direct_lookup 문항도 검색 평가에 포함",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="결과 CSV/JSON 저장 디렉터리")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
