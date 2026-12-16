import json
import tempfile
import unittest
from pathlib import Path

from app.ingestion.services.markdown_parser import (
    MAX_SECTION_CHARS,
    MarkdownParseError,
    parse_markdown,
    parse_markdown_file,
)

FIXTURES = Path(__file__).parent / "fixtures" / "kolas"
DOCUMENTS = sorted((FIXTURES / "documents").glob("*.md"))


def by_code(document):
    return {section.section_code: section for section in document.sections}


class FixtureParsingTest(unittest.TestCase):
    def setUp(self):
        self.documents = [parse_markdown_file(path) for path in DOCUMENTS]
        self.sections = {
            section.section_id: section
            for document in self.documents
            for section in document.sections
        }

    def test_gold_quotes_resolve_to_parsed_sections(self):
        cases = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))
        for case in cases:
            for section_id in case["gold_section_ids"]:
                self.assertIn(section_id, self.sections, case["case_id"])
            for item in case["expected_quotes"]:
                self.assertIn(item["quote"], self.sections[item["section_id"]].content)

    def test_metadata_path_and_reference(self):
        document = next(d for d in self.documents if d.doc_id == "MP-6.4-01")
        self.assertEqual(
            (document.version, document.doc_type, document.iso_clause),
            (1, "MP", "6.4"),
        )
        self.assertEqual(document.security_level, "internal")
        self.assertEqual(document.required_read_permission, "doc:read:internal")
        self.assertEqual(str(document.effective_date), "2026-02-01")
        # 본문 없는 상위 제목 `## 4.`는 절이 아니라 경로다.
        self.assertEqual(list(by_code(document)), ["0", "4.2", "4.3"])
        section = by_code(document)["4.3"]
        self.assertEqual(
            section.heading_path, "MP-6.4-01 > 4. 측정기 점검 > 4.3 접수 기준 확인"
        )
        self.assertTrue(
            section.contextualized_content.startswith(f"[{section.heading_path}]\n")
        )
        self.assertEqual(
            [(r.target_doc_id, r.target_section_code) for r in section.references],
            [("MPIR-7.1-01-03", "4.2")],
        )

    def test_crlf_matches_lf(self):
        for path in DOCUMENTS:
            text = path.read_text(encoding="utf-8")
            with tempfile.TemporaryDirectory() as directory:
                copy = Path(directory) / path.name
                copy.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
                self.assertEqual(parse_markdown_file(copy), parse_markdown_file(path))


class ParserRuleTest(unittest.TestCase):
    def parse(self, text, filename="MP-6.4-01.md"):
        return parse_markdown(text, filename=filename)

    def test_fallback_without_frontmatter(self):
        document = self.parse(
            "# MPI-6.3-01 환경 지침서\n\n개정 3\n\n## 1. 목적\n\n본문\n", "guide.md"
        )
        self.assertEqual(
            (document.doc_id, document.version, document.title),
            ("MPI-6.3-01", 3, "환경 지침서"),
        )
        self.assertEqual(document.security_level, "confidential")
        self.assertEqual(document.required_read_permission, "doc:read:confidential")

        from_name = self.parse("## 1. 목적\n본문\n", "MPIR-7.1-01-03_v2.md")
        self.assertEqual((from_name.doc_id, from_name.version), ("MPIR-7.1-01-03", 2))
        self.assertEqual(from_name.security_level, "internal")

    def test_kolas_document_number(self):
        document = self.parse(
            "# 인정 유지 절차\n\n## 1. 근거\nMP-K-01 6.10절을 따른다.\n",
            "MP-K-01_인정유지절차_Rev00.md",
        )
        self.assertEqual(
            (document.doc_id, document.doc_type, document.iso_clause),
            ("MP-K-01", "MP", None),
        )
        other = self.parse("## 1. 근거\nMP-K-01 6.10절을 따른다.\n")
        self.assertEqual(
            [(r.target_doc_id, r.target_section_code) for r in other.sections[0].references],
            [("MP-K-01", "6.10")],
        )

    def test_rev_number_becomes_version(self):
        def table(rev):
            return f"# 절차\n\n| 문서번호 | MP-6.4-01 | 개정번호 | {rev} |\n\n## 1. 목적\n본문\n"

        for name, text, filename, version in [
            ("both", table("Rev.00"), "MP-6.4-01_장비_Rev00.md", 1),
            ("table_only", table("Rev.01"), "MP-6.4-01.md", 2),
            ("file_only", "## 1. 목적\n본문\n", "MP-6.4-01_장비_Rev02.md", 3),
        ]:
            with self.subTest(name):
                self.assertEqual(self.parse(text, filename).version, version)

        with self.assertRaises(MarkdownParseError):
            self.parse(table("Rev.01"), "MP-6.4-01_장비_Rev00.md")

    def test_document_without_headings(self):
        document = self.parse("제목 없는 본문\n")
        self.assertEqual(list(by_code(document)), ["0"])

    def test_table_and_code_block_are_preserved(self):
        table = "| 항목 | 값 |\n| --- | --- |\n| 습도 | 70 % |"
        code = "```text\n# 제목이 아니다\n\n## 4.9 역시 아니다\n```"
        document = self.parse(f"## 4. 환경\n\n{table}\n\n{code}\n")
        section = by_code(document)["4"]
        self.assertEqual(section.content, f"{table}\n\n{code}")
        self.assertTrue(section.has_table)
        self.assertEqual(len(document.sections), 1)

    def test_unnumbered_headings(self):
        document = self.parse(
            "## 4.2 범위\n본문\n\n### 참고\n덧붙임\n\n## 부록\n서식\n"
        )
        self.assertEqual(list(by_code(document)), ["4.2", "u1"])
        self.assertIn("### 참고\n덧붙임", by_code(document)["4.2"].content)

    def test_long_section_splits_only_between_blocks(self):
        paragraph = "가" * 900
        fence = "```\n" + "나" * 1000 + "\n\n" + "다" * 1000 + "\n```"
        document = self.parse(f"## 4.2 긴 절\n{paragraph}\n\n{paragraph}\n\n{fence}\n")
        self.assertEqual(list(by_code(document)), ["4.2#1", "4.2#2", "4.2#3"])
        self.assertEqual([s.content for s in document.sections], [paragraph, paragraph, fence])
        self.assertGreater(len(fence), MAX_SECTION_CHARS)

    def test_references(self):
        document = self.parse(
            "## 1. 근거\nM-00 9.4절과 MPI-6.3-01을 따른다. "
            "KS Q ISO/IEC 17025:2017, ISO 9220, M-00 9.4절.\n"
        )
        self.assertEqual(
            [(r.target_doc_id, r.target_section_code) for r in document.sections[0].references],
            [
                ("M-00", "9.4"),
                ("MPI-6.3-01", None),
                ("KS Q ISO/IEC 17025", None),
                ("ISO 9220", None),
            ],
        )

    def test_rejects_ambiguous_documents(self):
        cases = {
            "duplicate": ("## 4.2 가\n본문\n## 4.2 나\n본문\n", "MP-6.4-01.md"),
            "no_doc_id": ("## 1. 목적\n본문\n", "notes.md"),
            "open_header": ("---\ndoc_id: MP-6.4-01\n본문\n", "MP-6.4-01.md"),
            "bad_internal_id": ("---\ndoc_id: mp-6.4-01\n---\n본문\n", "a.md"),
            "empty": ("# MP-6.4-01 제목\n", "MP-6.4-01.md"),
        }
        for name, (text, filename) in cases.items():
            with self.subTest(name), self.assertRaises(MarkdownParseError):
                self.parse(text, filename)


if __name__ == "__main__":
    unittest.main()
