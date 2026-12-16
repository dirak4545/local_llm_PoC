import json
import re
import unittest
from pathlib import Path


FIXTURES = Path(__file__).parent / "fixtures" / "kolas"


class KolasFixturesTest(unittest.TestCase):
    def setUp(self):
        cases = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))
        self.cases = {case["case_id"]: case for case in cases}
        self.assertEqual(len(self.cases), len(cases), "질문 코드 중복")
        self.sections = {}
        self.current_versions = {}
        for path in (FIXTURES / "documents").glob("*.md"):
            _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
            metadata = dict(line.split(": ", 1) for line in header.splitlines())
            doc_id, version = metadata["doc_id"], int(metadata["version"])
            self.current_versions[doc_id] = max(self.current_versions.get(doc_id, 0), version)
            # 평가 자료의 번호 붙은 제목 사이에 있는 원문만 대조한다.
            for block in re.split(r"(?m)^#{2,3} ", body)[1:]:
                heading, _, content = block.partition("\n")
                code = heading.split()[0].rstrip(".")
                section_id = f"{doc_id}:v{version}:{code}"
                self.assertNotIn(section_id, self.sections)
                self.sections[section_id] = (metadata["required_permission"], content)

    def test_evidence_matches_current_section(self):
        categories = {case["category"] for case in self.cases.values()}
        self.assertLessEqual(
            {"direct_lookup", "general", "threshold", "table", "no_evidence", "permission"},
            categories,
        )
        for case_id, case in self.cases.items():
            with self.subTest(case=case_id):
                gold = case["gold_section_ids"]
                quotes = case["expected_quotes"]
                if case["category"] == "no_evidence":
                    self.assertEqual(case["expected_outcome"], "no_evidence")
                if case["expected_outcome"] != "answered":
                    self.assertIn(case["expected_outcome"], ("no_evidence", "permission_denied"))
                    self.assertEqual(gold, [])
                    self.assertEqual(quotes, [])
                    self.assertIsNone(case["expected_answer"])
                    self.assertIsNone(case["expected_comparison"])
                    continue

                self.assertTrue(gold)
                self.assertTrue(case["expected_answer"].strip())
                self.assertEqual(set(gold), {item["section_id"] for item in quotes})
                for item in quotes:
                    section_id = item["section_id"]
                    permission, content = self.sections[section_id]
                    doc_id, version, code = section_id.split(":")
                    self.assertEqual(version, f"v{self.current_versions[doc_id]}")
                    self.assertGreaterEqual(len(item["quote"].strip()), 8)
                    self.assertIn(item["quote"], content)
                    if case["role"] == "guest":
                        self.assertEqual(permission, "doc:read:public")
                    if case["route"] == "direct_lookup":
                        self.assertIn(f"{doc_id} {code}절", case["question"])

    def test_threshold_changes_across_revisions(self):
        case = self.cases["Q-003"]
        comparison = case["expected_comparison"]
        self.assertIn("20 μm 이하", self.sections["MPIR-7.1-01-03:v1:4.2"][1])
        self.assertEqual(case["gold_section_ids"], ["MPIR-7.1-01-03:v2:4.2"])
        self.assertEqual(comparison["target_value"], "15 μm")
        self.assertIn(comparison["target_value"], case["question"])
        self.assertEqual(comparison["standard_range"], "0.3 μm 이상 10 μm 이하")
        self.assertIn(comparison["standard_range"], case["expected_quotes"][0]["quote"])
        self.assertEqual(comparison["judgment"], "범위 밖")

    def test_internal_section_depends_on_role(self):
        pairs = [
            ("Q-006", "Q-007", "direct_lookup", "permission_denied"),
            ("Q-008", "Q-009", "reg_qa", "no_evidence"),
        ]
        for allowed_id, blocked_id, route, outcome in pairs:
            with self.subTest(allowed=allowed_id, blocked=blocked_id):
                allowed, blocked = self.cases[allowed_id], self.cases[blocked_id]
                self.assertEqual(allowed["question"], blocked["question"])
                self.assertEqual(allowed["route"], route)
                self.assertEqual(blocked["route"], route)
                self.assertEqual(
                    (allowed["role"], allowed["expected_outcome"]), ("tester", "answered")
                )
                self.assertEqual((blocked["role"], blocked["expected_outcome"]), ("guest", outcome))
                self.assertEqual(allowed["gold_section_ids"], ["MP-6.4-01:v1:4.2"])
                self.assertEqual(self.sections["MP-6.4-01:v1:4.2"][0], "doc:read:internal")
