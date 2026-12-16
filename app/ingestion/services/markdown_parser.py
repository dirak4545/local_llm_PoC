"""KOLAS Markdown 문서를 절 단위 저장 입력(`ParsedDocumentInput`)으로 변환한다.

규칙은 시스템 설계서 5절을 따른다.

- 절 원문(`content`)은 제목 줄 사이의 원문을 그대로 자른 것이다(앞뒤 빈 줄만 제외).
- 번호 없는 하위 제목은 상위 번호 절의 원문에 남긴다. 그 밖의 번호 없는 제목은
  `u1`, `u2`, 첫 제목 앞뒤의 서론은 `0`을 절 번호로 쓴다.
- 본문이 없는 제목(예: `## 4. 접수 기준`)은 절로 만들지 않고 경로에만 남긴다.
- 개정번호 `Rev.NN`은 0부터 시작하므로 버전 `NN + 1`로 저장한다(Rev.00 → 1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.ingestion.schemas.document import (
    DocType,
    ParsedDocumentInput,
    ParsedReferenceInput,
    ParsedSectionInput,
    normalize_newlines,
)

MAX_SECTION_CHARS = 1500

# 파일명(`MP-6.4-01_v2`)과 한글 조사(`MP-6.4-01을`) 앞에서도 찾을 수 있게 영숫자만 경계로 본다.
DOC_ID_PATTERN = (
    r"(?<![A-Za-z0-9])"
    r"(?:M-\d{2}|(?:MPIR|MPI|MP)-(?:K|\d+(?:\.\d+)+)-\d+(?:-\d+)?|KOLAS-[A-Z]+-\d+)"
    r"(?![A-Za-z0-9])"
)
_STANDARD = (
    r"(?<![A-Za-z0-9])"
    r"(?:KS(?:\s*[A-Z](?![A-Z]))?(?:\s*ISO(?:/IEC)?)?|ISO(?:/IEC)?)"
    r"\s*\d+(?:-\d+)*"
)
_DOC_ID_RE = re.compile(DOC_ID_PATTERN)
_REFERENCE_RE = re.compile(
    rf"(?P<target>{DOC_ID_PATTERN}|{_STANDARD})(?:\s*(?P<section>\d+(?:\.\d+)*)\s*절)?"
)

_HEADING_RE = re.compile(r"^ {0,3}(?P<marks>#{1,4})[ \t]+(?P<text>.*?)(?:[ \t]+#+)?[ \t]*$")
_NUMBERED_RE = re.compile(r"^(?P<code>\d+(?:\.\d+)*)\.?(?:[ \t]+(?P<title>.*))?$")
_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<rest>.*)$")
_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*(?:\|\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?|:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?)\s*$"
)
_FILE_VERSION_RE = re.compile(r"[_ -][vV](\d+)$")
_FILE_REV_RE = re.compile(r"[_ -]Rev\.?[ ]?(\d{1,3})$", re.IGNORECASE)
# 문서 앞머리 표의 `| 개정번호 | Rev.00 |`
_BODY_REV_RE = re.compile(r"개정\s*번호\s*[:|]?\s*Rev\.?\s*(\d{1,3})(?!\d)", re.IGNORECASE)
_BODY_VERSION_RE = re.compile(
    r"(?:(?<![A-Za-z])[vV]|개정\s*(?:번호|차수)?\s*[:|]?\s*)(\d{1,3})(?![\d.\-/년])"
)


class MarkdownParseError(ValueError):
    """문서를 안전하게 해석할 수 없을 때 발생한다."""


@dataclass
class _Block:
    """제목 하나와 그 아래 원문 줄."""

    code: str
    title: str
    path: tuple[str, ...]
    level: int
    line_no: int
    lines: list[str] = field(default_factory=list)


def parse_markdown_file(path: Path | str) -> ParsedDocumentInput:
    """UTF-8(BOM 허용) Markdown 파일을 읽어 파싱한다."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise MarkdownParseError(f"{path.name}: UTF-8 파일이 아닙니다.") from error
    return parse_markdown(text, filename=path.name)


def parse_markdown(text: str, *, filename: str) -> ParsedDocumentInput:
    """Markdown 원문을 파싱한다. `filename`은 헤더가 없을 때의 대체 정보다."""
    raw = normalize_newlines(text).removeprefix("﻿")
    metadata, body_lines, body_offset = _split_frontmatter(raw.split("\n"), filename)
    stem = Path(filename).stem

    headings = _find_headings(body_lines)
    first_h1 = next((h for h in headings.values() if h[0] == 1), None)
    doc_id = str(metadata.get("doc_id") or "").strip() or _find_doc_id(
        stem, first_h1[1] if first_h1 else ""
    )
    if not doc_id:
        raise MarkdownParseError(
            f"{filename}: 문서번호를 찾을 수 없습니다. 헤더에 doc_id를 지정하세요."
        )

    doc_type = _doc_type(doc_id, filename)
    security_level = metadata.get("security_level") or _default_security_level(doc_type)
    permission = (
        metadata.get("required_permission")
        or metadata.get("required_read_permission")
        or f"doc:read:{security_level}"
    )

    # 번호 없는 첫 제목이 H1이면 문서 제목이며 절 경로에는 doc_id가 대신 들어간다.
    title_line = None
    if headings:
        index, (level, heading) = next(iter(headings.items()))
        if level == 1 and not _NUMBERED_RE.match(heading):
            title_line = index

    title = str(metadata.get("title") or "").strip()
    if not title:
        heading = headings[title_line][1] if title_line is not None else ""
        title = heading.replace(doc_id, "", 1).strip(" :-") or stem

    blocks = _split_blocks(body_lines, headings, title_line, doc_id, title, body_offset)
    sections = _build_sections(blocks, doc_id, filename)
    if not sections:
        raise MarkdownParseError(f"{filename}: 본문이 있는 절이 없습니다.")

    iso_clause = re.match(r"^(?:MPIR|MPI|MP)-(\d+\.\d+)", doc_id)
    return ParsedDocumentInput(
        doc_id=doc_id,
        version=metadata.get("version")
        or _find_version(stem, body_lines, headings, filename),
        title=title,
        doc_type=doc_type,
        iso_clause=iso_clause.group(1) if iso_clause else None,
        security_level=security_level,
        required_read_permission=permission,
        raw_markdown=raw,
        effective_date=metadata.get("effective_date"),
        sections=sections,
    )


def _split_frontmatter(lines: list[str], filename: str) -> tuple[dict, list[str], int]:
    """(헤더, 본문 줄, 본문 시작 위치)를 반환한다. 깨진 헤더는 무시하지 않고 거부한다."""
    if not lines or lines[0].rstrip() != "---":
        return {}, lines, 0
    end = next((i for i in range(1, len(lines)) if lines[i].rstrip() == "---"), None)
    if end is None:
        raise MarkdownParseError(f"{filename}: 헤더를 닫는 '---'가 없습니다.")
    try:
        metadata = yaml.safe_load("\n".join(lines[1:end])) or {}
    except (yaml.YAMLError, ValueError) as error:
        raise MarkdownParseError(f"{filename}: 헤더를 읽을 수 없습니다: {error}") from error
    if not isinstance(metadata, dict):
        raise MarkdownParseError(f"{filename}: 헤더는 'key: value' 형식이어야 합니다.")
    return metadata, lines[end + 1 :], end + 1


def _fenced_lines(lines: list[str]) -> set[int]:
    """펜스 코드블록(여닫는 줄 포함)에 속한 줄 번호를 반환한다."""
    fenced: set[int] = set()
    opening = ""
    for index, line in enumerate(lines):
        match = _FENCE_RE.match(line)
        if opening:
            fenced.add(index)
            if (
                match
                and match["fence"].startswith(opening)
                and not match["rest"].strip()
            ):
                opening = ""
        elif match and not (match["fence"][0] == "`" and "`" in match["rest"]):
            opening = match["fence"]
            fenced.add(index)
    return fenced


def _find_headings(lines: list[str]) -> dict[int, tuple[int, str]]:
    """코드블록 밖의 `#`~`####` 제목을 {줄 번호: (깊이, 제목)}으로 반환한다."""
    fenced = _fenced_lines(lines)
    headings = {}
    for index, line in enumerate(lines):
        match = None if index in fenced else _HEADING_RE.match(line)
        if match and match["text"]:
            headings[index] = (len(match["marks"]), match["text"])
    return headings


def _find_doc_id(*candidates: str) -> str | None:
    for candidate in candidates:
        if match := _DOC_ID_RE.search(candidate):
            return match.group()
    return None


def _doc_type(doc_id: str, filename: str) -> DocType:
    if _DOC_ID_RE.fullmatch(doc_id):
        prefix = doc_id.split("-", 1)[0]
        return "EXT" if prefix == "KOLAS" else prefix
    # 내부 문서번호의 오타가 외부 공개 문서(EXT)로 분류되지 않게 한다.
    if doc_id.upper().startswith("M"):
        raise MarkdownParseError(f"{filename}: 내부 문서번호 형식이 아닙니다: {doc_id}")
    return "EXT"


def _default_security_level(doc_type: DocType) -> str:
    return {"EXT": "public", "MPI": "confidential"}.get(doc_type, "internal")


def _find_version(
    stem: str, lines: list[str], headings: dict[int, tuple[int, str]], filename: str
) -> int:
    """파일명 접미사(`_v2`, `_Rev01`), 첫 절 앞의 개정 표기 순으로 찾고 없으면 1."""
    if match := _FILE_VERSION_RE.search(stem):
        return int(match.group(1))
    end = next((i for i, (level, _) in headings.items() if level > 1), len(lines))
    preamble = "\n".join(lines[:end])

    file_rev = _FILE_REV_RE.search(stem)
    body_rev = _BODY_REV_RE.search(preamble)
    # 한쪽만 고친 개정판이 기존 판을 덮어쓰지 않게 한다.
    if file_rev and body_rev and int(file_rev.group(1)) != int(body_rev.group(1)):
        raise MarkdownParseError(
            f"{filename}: 파일명(Rev.{file_rev.group(1)})과 본문(Rev.{body_rev.group(1)})의 "
            "개정번호가 다릅니다."
        )
    if rev := file_rev or body_rev:
        return int(rev.group(1)) + 1

    match = _BODY_VERSION_RE.search(preamble)
    return int(match.group(1)) if match else 1


def _split_blocks(
    lines: list[str],
    headings: dict[int, tuple[int, str]],
    title_line: int | None,
    doc_id: str,
    title: str,
    line_offset: int,
) -> list[_Block]:
    current = _Block("0", title, (doc_id,), level=0, line_no=line_offset + 1)
    blocks = [current]
    stack: list[tuple[int, str]] = []
    unnumbered = 0

    for index, line in enumerate(lines):
        if index == title_line:
            continue
        if index not in headings:
            current.lines.append(line)
            continue

        level, heading = headings[index]
        numbered = _NUMBERED_RE.match(heading)
        if not numbered and current.code[0].isdigit() and 0 < current.level < level:
            current.lines.append(line)
            continue

        stack = [item for item in stack if item[0] < level]
        stack.append((level, heading))
        if numbered:
            code = numbered["code"]
            section_title = (numbered["title"] or "").strip() or heading
        else:
            unnumbered += 1
            code, section_title = f"u{unnumbered}", heading
        current = _Block(
            code,
            section_title,
            (doc_id, *(text for _, text in stack)),
            level=level,
            line_no=line_offset + index + 1,
        )
        blocks.append(current)
    return blocks


def _build_sections(
    blocks: list[_Block], doc_id: str, filename: str
) -> list[ParsedSectionInput]:
    sections: list[ParsedSectionInput] = []
    seen: dict[str, int] = {}
    for block in blocks:
        parts = _split_long_content(block.lines)
        if not parts:
            continue
        if block.code in seen:
            raise MarkdownParseError(
                f"{filename}: 절 번호 {block.code}가 {seen[block.code]}행과 "
                f"{block.line_no}행에 중복됩니다."
            )
        seen[block.code] = block.line_no
        for number, content in enumerate(parts, start=1):
            sections.append(
                ParsedSectionInput(
                    section_code=(
                        block.code if len(parts) == 1 else f"{block.code}#{number}"
                    ),
                    section_title=block.title,
                    heading_path=" > ".join(block.path),
                    content=content,
                    has_table=_has_table(content),
                    references=_extract_references(content, doc_id),
                )
            )
    return sections


def _trim_blank_lines(lines: list[str]) -> str:
    """들여쓰기는 보존하고 앞뒤의 빈 줄만 제거한다."""
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _split_long_content(lines: list[str]) -> list[str]:
    """긴 절은 코드블록 밖의 빈 줄에서만 나눈다. 표에는 빈 줄이 없어 잘리지 않는다."""
    content = _trim_blank_lines(lines)
    if len(content) <= MAX_SECTION_CHARS:
        return [content] if content else []

    lines = content.split("\n")
    fenced = _fenced_lines(lines)
    boundaries = [
        i for i, line in enumerate(lines) if i not in fenced and not line.strip()
    ]
    parts: list[str] = []
    start = previous = 0
    for boundary in [*boundaries, len(lines)]:
        if previous > start and len(_trim_blank_lines(lines[start:boundary])) > MAX_SECTION_CHARS:
            parts.append(_trim_blank_lines(lines[start:previous]))
            start = previous
        previous = boundary
    parts.append(_trim_blank_lines(lines[start:]))
    return [part for part in parts if part]


def _has_table(content: str) -> bool:
    lines = content.split("\n")
    fenced = _fenced_lines(lines)
    return any(
        i not in fenced
        and "|" in lines[i - 1]
        and "|" in lines[i]
        and _TABLE_SEPARATOR_RE.match(lines[i])
        for i in range(1, len(lines))
    )


def _extract_references(content: str, doc_id: str) -> list[ParsedReferenceInput]:
    references: dict[tuple[str, str | None], ParsedReferenceInput] = {}
    for match in _REFERENCE_RE.finditer(content):
        target, section = " ".join(match["target"].split()), match["section"]
        if target == doc_id and section is None:
            continue
        references.setdefault(
            (target, section),
            ParsedReferenceInput(
                target_doc_id=target,
                target_section_code=section,
                raw_match=match.group(),
            ),
        )
    return list(references.values())
