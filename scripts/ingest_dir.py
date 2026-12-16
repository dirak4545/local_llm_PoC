"""Markdown 디렉터리를 PostgreSQL과 Qdrant에 적재하고, Qdrant를 복구한다.

    uv run python scripts/ingest_dir.py <디렉터리>       # 적재 (다시 실행해도 결과가 같다)
    uv run python scripts/ingest_dir.py --rebuild-qdrant  # PostgreSQL 원문으로 색인 재구축

PostgreSQL이 원본이다. 전체 파일을 먼저 파싱하고 한 트랜잭션으로 저장한 뒤 Qdrant에 반영한다.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

# `python scripts/ingest_dir.py`로 실행해도 app 패키지를 찾게 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient, models  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.chat.evidence_check import quote_matches_content  # noqa: E402
from app.core.database import SessionLocal, engine  # noqa: E402
from app.core.embeddings import get_embedder  # noqa: E402
from app.core.vector_store import (  # noqa: E402
    COLLECTION,
    Embedder,
    SectionRecord,
    ensure_collection,
    get_qdrant,
    index_sections,
    point_id,
)
from app.ingestion.repositories import (  # noqa: E402
    DocumentRepository,
    create_ingestion_tables,
)
from app.ingestion.schemas import ParsedDocumentInput, SaveDocumentResult  # noqa: E402
from app.ingestion.services.markdown_parser import parse_markdown_file  # noqa: E402

_TABLE_SEP_LINE_RE = re.compile(
    r"^\s*(?:\|\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?|:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?)\s*$"
)


@dataclass(frozen=True)
class DocumentVerifyReport:
    """원본 Markdown 대비 PostgreSQL·Qdrant 적재 대조 결과."""

    doc_id: str
    version: int
    doc_type: str
    security_level: str
    is_current: bool
    source_sections: int
    db_sections: int
    qdrant_points: int
    split_sections: int
    table_sections: int
    table_rows_checked: int
    source_references: int
    db_references: int
    mismatches: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.mismatches


def parse_directory(directory: Path) -> list[ParsedDocumentInput]:
    """디렉터리(하위 포함)의 `.md`를 모두 파싱한다. 하나라도 잘못되면 예외를 낸다."""
    if not directory.is_dir():
        raise ValueError(f"디렉터리가 아닙니다: {directory}")
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() == ".md")
    if not paths:
        raise ValueError(f"Markdown 파일이 없습니다: {directory}")

    documents: list[ParsedDocumentInput] = []
    seen: dict[tuple[str, int], Path] = {}
    for path in paths:
        document = parse_markdown_file(path)
        key = (document.doc_id, document.version)
        # 같은 판이 두 파일이면 뒤의 파일이 조용히 덮어쓰므로 거부한다.
        if key in seen:
            raise ValueError(
                f"{document.doc_id} v{document.version}이 두 파일에 있습니다: {seen[key]}, {path}"
            )
        seen[key] = path
        documents.append(document)
    return documents


def save_documents(
    session: Session, documents: Sequence[ParsedDocumentInput]
) -> list[SaveDocumentResult]:
    """전체 문서를 한 트랜잭션으로 저장한다."""
    repository = DocumentRepository()
    with session.begin():
        return [repository.save_document(session, doc, commit=False) for doc in documents]


def load_section_records(
    session: Session, doc_ids: set[str] | None = None
) -> list[SectionRecord]:
    """PostgreSQL의 구판·현행판 절을 색인 입력으로 읽는다. `doc_ids`가 없으면 전체."""
    return [
        SectionRecord(
            section_id=section.section_id,
            doc_id=document.doc_id,
            doc_type=document.doc_type,
            iso_clause=document.iso_clause,
            section_code=section.section_code,
            version=document.version,
            is_current=document.is_current,
            security_level=document.security_level,
            required_permission=document.required_read_permission,
            contextualized_content=section.contextualized_content,
        )
        for section, document in DocumentRepository().list_sections_with_document(session)
        if doc_ids is None or document.doc_id in doc_ids
    ]


def _expected_qdrant_payload(record: SectionRecord) -> dict[str, object]:
    return {
        "section_id": record.section_id,
        "doc_id": record.doc_id,
        "doc_type": record.doc_type,
        "iso_clause": record.iso_clause,
        "section_code": record.section_code,
        "version": record.version,
        "is_current": record.is_current,
        "security_level": record.security_level,
        "required_permission": record.required_permission,
    }


def _qdrant_doc_is_synced(
    client: QdrantClient, doc_id: str, sections: Sequence[SectionRecord]
) -> bool:
    """해당 문서번호의 Qdrant 포인트 수와 payload가 PostgreSQL 원본과 이미 일치하는지 확인한다."""
    count_res = client.count(
        COLLECTION,
        count_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ),
        exact=True,
    )
    if count_res.count != len(sections):
        return False
    expected_ids = [point_id(s.section_id) for s in sections]
    points = client.retrieve(COLLECTION, ids=expected_ids, with_payload=True)
    if len(points) != len(sections):
        return False
    by_id = {str(pt.id): pt.payload or {} for pt in points}
    for section in sections:
        payload = by_id.get(point_id(section.section_id))
        if payload is None:
            return False
        for key, value in _expected_qdrant_payload(section).items():
            if payload.get(key) != value:
                return False
    return True


def sync_qdrant(
    client: QdrantClient,
    embedder: Embedder,
    records: Sequence[SectionRecord],
    *,
    unchanged_doc_ids: set[str] | None = None,
) -> tuple[int, int]:
    """문서번호별로 전 판본을 덮어쓰고, 원본에서 사라진 절의 포인트를 지운다.

    `unchanged_doc_ids`에 속하고 Qdrant 포인트·payload가 이미 일치하는 문서는 재임베딩을 건너뛴다.
    반환값은 `(새로 색인한 절 수, 건너뛴 절 수)`다.
    """
    ensure_collection(client)
    indexed = 0
    skipped = 0
    unchanged = unchanged_doc_ids or set()
    for doc_id, group in groupby(records, key=lambda record: record.doc_id):
        sections = list(group)
        if doc_id in unchanged and _qdrant_doc_is_synced(client, doc_id, sections):
            skipped += len(sections)
            continue
        index_sections(client, embedder, sections)
        indexed += len(sections)
        client.delete(
            COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ],
                    must_not=[
                        models.HasIdCondition(has_id=[point_id(s.section_id) for s in sections])
                    ],
                )
            ),
            wait=True,
        )
    return indexed, skipped


def rebuild_qdrant(session: Session, client: QdrantClient, embedder: Embedder) -> int:
    """컬렉션을 지우고 PostgreSQL의 모든 절로 다시 만든다."""
    records = load_section_records(session)
    # 원본이 비었다면 DB 설정 실수일 수 있으므로 기존 색인을 지우지 않는다.
    if not records:
        raise ValueError("PostgreSQL에 절이 없어 색인을 재구축하지 않습니다.")
    client.delete_collection(COLLECTION)
    sync_qdrant(client, embedder, records)
    return len(records)


def _extract_table_rows(content: str) -> list[str]:
    rows: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or _TABLE_SEP_LINE_RE.match(stripped):
            continue
        rows.append(stripped)
    return rows


def verify_ingested_directory(
    directory: Path,
    session: Session,
    client: QdrantClient,
) -> list[DocumentVerifyReport]:
    """원본 Markdown 디렉터리와 PostgreSQL·Qdrant 적재본을 파일별로 대조한다."""
    documents = parse_directory(directory)
    repo = DocumentRepository()
    reports: list[DocumentVerifyReport] = []

    for doc_in in documents:
        mismatches: list[str] = []
        db_doc = repo.get_document(session, doc_in.doc_id, doc_in.version)
        if db_doc is None:
            mismatches.append("PostgreSQL documents 행이 없습니다.")
            reports.append(
                DocumentVerifyReport(
                    doc_id=doc_in.doc_id,
                    version=doc_in.version,
                    doc_type=doc_in.doc_type,
                    security_level=doc_in.security_level,
                    is_current=False,
                    source_sections=len(doc_in.sections),
                    db_sections=0,
                    qdrant_points=0,
                    split_sections=sum(1 for s in doc_in.sections if "#" in s.section_code),
                    table_sections=sum(1 for s in doc_in.sections if s.has_table),
                    table_rows_checked=0,
                    source_references=sum(len(s.references) for s in doc_in.sections),
                    db_references=0,
                    mismatches=tuple(mismatches),
                )
            )
            continue

        if db_doc.content_hash != doc_in.content_hash:
            mismatches.append("content_hash 불일치")
        if db_doc.raw_markdown != doc_in.raw_markdown:
            mismatches.append("raw_markdown 불일치")
        if db_doc.title != doc_in.title:
            mismatches.append(f"title 불일치: {db_doc.title!r} != {doc_in.title!r}")
        if db_doc.security_level != doc_in.security_level:
            mismatches.append("security_level 불일치")
        if db_doc.required_read_permission != doc_in.required_read_permission:
            mismatches.append("required_read_permission 불일치")

        expected_ids = [s.section_id for s in doc_in.sections if s.section_id is not None]
        db_sections = repo.get_sections_by_ids(session, expected_ids)
        db_by_id = {sec.section_id: sec for sec in db_sections}

        if len(db_sections) != len(doc_in.sections):
            mismatches.append(
                f"절 수 불일치: 원본 {len(doc_in.sections)} != DB {len(db_sections)}"
            )

        table_rows_checked = 0
        db_ref_total = 0
        for src_sec in doc_in.sections:
            assert src_sec.section_id is not None
            db_sec = db_by_id.get(src_sec.section_id)
            if db_sec is None:
                mismatches.append(f"누락된 절: {src_sec.section_id}")
                continue
            if db_sec.content != src_sec.content:
                mismatches.append(f"절 원문 불일치: {src_sec.section_id}")
            if db_sec.contextualized_content != src_sec.contextualized_content:
                mismatches.append(f"검색용 본문 불일치: {src_sec.section_id}")
            if db_sec.has_table != src_sec.has_table:
                mismatches.append(f"has_table 불일치: {src_sec.section_id}")
            if len(src_sec.content.strip()) >= 8 and not quote_matches_content(
                src_sec.content, db_sec.content
            ):
                mismatches.append(f"인용 원문 대조 실패: {src_sec.section_id}")

            if src_sec.has_table:
                for row in _extract_table_rows(src_sec.content):
                    if len(row) >= 8:
                        table_rows_checked += 1
                        if not quote_matches_content(row, db_sec.content):
                            mismatches.append(f"표 행 대조 실패: {src_sec.section_id}")

            refs = repo.list_references_by_section(session, src_sec.section_id)
            db_ref_total += len(refs)
            if len(refs) != len(src_sec.references):
                mismatches.append(
                    f"참조 수 불일치({src_sec.section_id}): "
                    f"원본 {len(src_sec.references)} != DB {len(refs)}"
                )

        point_ids = [point_id(sid) for sid in expected_ids]
        qdrant_points = (
            client.retrieve(COLLECTION, ids=point_ids, with_payload=True)
            if client.collection_exists(COLLECTION) and point_ids
            else []
        )
        points_by_id = {str(pt.id): pt for pt in qdrant_points}
        if len(qdrant_points) != len(expected_ids):
            mismatches.append(
                f"Qdrant 포인트 수 불일치: 원본 {len(expected_ids)} != Qdrant {len(qdrant_points)}"
            )

        for src_sec in doc_in.sections:
            assert src_sec.section_id is not None
            pid = point_id(src_sec.section_id)
            pt = points_by_id.get(pid)
            if pt is None or not pt.payload:
                mismatches.append(f"Qdrant 포인트 누락: {src_sec.section_id}")
                continue
            payload = pt.payload
            if "content" in payload or "contextualized_content" in payload:
                mismatches.append(f"Qdrant payload에 원문 노출: {src_sec.section_id}")
            expected_payload = {
                "section_id": src_sec.section_id,
                "doc_id": doc_in.doc_id,
                "doc_type": doc_in.doc_type,
                "iso_clause": doc_in.iso_clause,
                "section_code": src_sec.section_code,
                "version": doc_in.version,
                "is_current": db_doc.is_current,
                "security_level": doc_in.security_level,
                "required_permission": doc_in.required_read_permission,
            }
            for key, value in expected_payload.items():
                if payload.get(key) != value:
                    mismatches.append(
                        f"Qdrant payload 불일치({src_sec.section_id}.{key}): "
                        f"{payload.get(key)!r} != {value!r}"
                    )

        reports.append(
            DocumentVerifyReport(
                doc_id=doc_in.doc_id,
                version=doc_in.version,
                doc_type=doc_in.doc_type,
                security_level=doc_in.security_level,
                is_current=db_doc.is_current,
                source_sections=len(doc_in.sections),
                db_sections=len(db_sections),
                qdrant_points=len(qdrant_points),
                split_sections=sum(1 for s in doc_in.sections if "#" in s.section_code),
                table_sections=sum(1 for s in doc_in.sections if s.has_table),
                table_rows_checked=table_rows_checked,
                source_references=sum(len(s.references) for s in doc_in.sections),
                db_references=db_ref_total,
                mismatches=tuple(mismatches),
            )
        )

    return reports


def _print_verify_reports(reports: Sequence[DocumentVerifyReport]) -> int:
    total_src = sum(r.source_sections for r in reports)
    total_db = sum(r.db_sections for r in reports)
    total_qd = sum(r.qdrant_points for r in reports)
    total_tbl = sum(r.table_sections for r in reports)
    total_rows = sum(r.table_rows_checked for r in reports)
    total_refs = sum(r.db_references for r in reports)
    failed = [r for r in reports if not r.ok]

    print("\n=== 원본 vs PostgreSQL·Qdrant 대조 결과 ===")
    for r in reports:
        mark = "OK" if r.ok else "FAIL"
        print(
            f"[{mark}] {r.doc_id:<16} v{r.version} ({r.doc_type}/{r.security_level}) "
            f"절 {r.db_sections}/{r.source_sections} · Qdrant {r.qdrant_points} · "
            f"표절 {r.table_sections}(행 {r.table_rows_checked}) · 참조 {r.db_references}"
        )
        for issue in r.mismatches:
            print(f"      - {issue}", file=sys.stderr)
    print(
        f"합계: 문서 {len(reports)}개, 절 원본 {total_src}/DB {total_db}/Qdrant {total_qd}, "
        f"표 포함 절 {total_tbl}개(표 행 {total_rows}건 대조), 참조 {total_refs}건, "
        f"불일치 문서 {len(failed)}개"
    )
    return 0 if not failed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KOLAS Markdown 일괄 적재 및 검증")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("directory", nargs="?", type=Path, help="Markdown 디렉터리")
    target.add_argument(
        "--rebuild-qdrant", action="store_true", help="PostgreSQL 원문으로 Qdrant 재구축"
    )
    target.add_argument(
        "--verify-only",
        type=Path,
        metavar="DIRECTORY",
        help="재적재 없이 원본 디렉터리와 PostgreSQL·Qdrant를 대조 검증",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="적재 완료 후 원본 디렉터리와 PostgreSQL·Qdrant를 대조 검증",
    )
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        client = get_qdrant()
        try:
            with SessionLocal() as session:
                reports = verify_ingested_directory(args.verify_only, session, client)
                return _print_verify_reports(reports)
        except (ValueError, OSError) as error:
            print(f"검증 실패: {error}", file=sys.stderr)
            return 1
        finally:
            client.close()

    started = time.perf_counter()
    try:
        documents = [] if args.rebuild_qdrant else parse_directory(args.directory)
    except (ValueError, OSError) as error:
        print(f"적재 중단 (저장한 내용 없음): {error}", file=sys.stderr)
        return 1

    create_ingestion_tables(engine)
    client = get_qdrant()
    try:
        with SessionLocal() as session:
            if args.rebuild_qdrant:
                embedder = get_embedder()
                rebuilt = rebuild_qdrant(session, client, embedder)
                elapsed = time.perf_counter() - started
                print(f"Qdrant 재구축 완료: 절 {rebuilt}개 ({elapsed:.2f}초)")
                return 0

            results = save_documents(session, documents)
            for result in results:
                print(
                    f"{result.doc_id} v{result.version}: {result.status}, "
                    f"절 {len(result.section_ids)}개"
                )
            unchanged_doc_ids = {
                doc_id
                for doc_id in {r.doc_id for r in results}
                if all(r.status == "unchanged" for r in results if r.doc_id == doc_id)
            }
            records = load_section_records(session, {r.doc_id for r in results})
            ensure_collection(client)
            needs_embed = any(
                not (
                    doc_id in unchanged_doc_ids
                    and _qdrant_doc_is_synced(client, doc_id, list(group))
                )
                for doc_id, group in groupby(records, key=lambda r: r.doc_id)
            )
            embedder = get_embedder() if needs_embed else None
            try:
                if needs_embed:
                    assert embedder is not None
                    indexed, skipped = sync_qdrant(
                        client,
                        embedder,
                        records,
                        unchanged_doc_ids=unchanged_doc_ids,
                    )
                else:
                    indexed, skipped = 0, len(records)
            except Exception:
                print(
                    "PostgreSQL 저장은 끝났지만 Qdrant 반영에 실패했습니다. "
                    "원인을 해결한 뒤 --rebuild-qdrant로 복구하세요.",
                    file=sys.stderr,
                )
                raise
            elapsed = time.perf_counter() - started
            print(
                f"적재 완료: 문서 {len(results)}개, 색인한 절 {indexed}개, "
                f"변경 없어 건너뛴 절 {skipped}개 ({elapsed:.2f}초)"
            )
            if args.verify:
                reports = verify_ingested_directory(args.directory, session, client)
                return _print_verify_reports(reports)
            return 0
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
