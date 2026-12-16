"""KOLAS-005 배치 적재·복구. SQLite와 Qdrant 메모리 모드, 가짜 임베딩을 쓴다."""
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.embeddings import DENSE_SIZE, Embedding
from app.core.vector_store import COLLECTION
from app.ingestion.repositories import DocumentRepository, create_ingestion_tables
from scripts import ingest_dir

DOCUMENTS = Path(__file__).parent / "fixtures" / "kolas" / "documents"


class FakeEmbedder:
    def encode(self, texts):
        return [Embedding([1.0] + [0.0] * (DENSE_SIZE - 1), [1], [0.5]) for _ in texts]


class BrokenEmbedder:
    def encode(self, texts):
        raise RuntimeError("임베딩 중단")


class IngestDirTest(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "documents"
        shutil.copytree(DOCUMENTS, self.directory)

        engine = create_engine(f"sqlite:///{temp.name}/kolas.db")
        self.addCleanup(engine.dispose)
        create_ingestion_tables(engine)
        self.sessions = sessionmaker(bind=engine, autoflush=False)

        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.embedder = FakeEmbedder()
        # main()이 만든 클라이언트를 닫아도 테스트에서 계속 조회할 수 있게 한다.
        for name, value in {
            "engine": engine,
            "SessionLocal": self.sessions,
            "get_qdrant": lambda: self.client,
            "get_embedder": lambda: self.embedder,
        }.items():
            patcher = patch.object(ingest_dir, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(self.client, "close")
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, *args):
        with patch("sys.stdout"), patch("sys.stderr"):
            return ingest_dir.main(list(args))

    def points(self):
        records, _ = self.client.scroll(COLLECTION, limit=1000, with_vectors=True)
        return {r.payload["section_id"]: (str(r.id), r.payload, r.vector) for r in records}

    def rows(self):
        with self.sessions() as session:
            return sorted(
                (s.section_id, d.is_current, s.content, str(s.qdrant_point_id))
                for s, d in DocumentRepository().list_sections_with_document(session)
            )

    def assert_stores_match(self):
        points = self.points()
        self.assertEqual(
            {(sid, current, pid) for sid, current, _, pid in self.rows()},
            {(sid, p["is_current"], pid) for sid, (pid, p, _) in points.items()},
        )

    def test_rerun_gives_same_result(self):
        self.assertEqual(self.run_main(str(self.directory)), 0)
        rows, points = self.rows(), self.points()
        self.assertFalse(points["MPIR-7.1-01-03:v1:4.2"][1]["is_current"])
        self.assertTrue(points["MPIR-7.1-01-03:v2:4.2"][1]["is_current"])

        self.assertEqual(self.run_main(str(self.directory)), 0)

        self.assertEqual(self.rows(), rows)
        self.assertEqual(self.points(), points)
        self.assert_stores_match()

    def test_new_version_demotes_points_loaded_earlier(self):
        newer = self.directory / "MPIR-7.1-01-03_v2.md"
        later = self.directory.parent / "later"
        later.mkdir()
        newer.rename(later / newer.name)
        self.run_main(str(self.directory))

        self.run_main(str(later))

        self.assertFalse(self.points()["MPIR-7.1-01-03:v1:4.2"][1]["is_current"])
        self.assert_stores_match()

    def test_removed_section_leaves_no_point(self):
        self.run_main(str(self.directory))
        path = self.directory / "MP-6.4-01_v1.md"
        text = path.read_text(encoding="utf-8")
        path.write_text(text[: text.index("### 4.3")], encoding="utf-8")

        self.run_main(str(self.directory))

        self.assertNotIn("MP-6.4-01:v1:4.3", self.points())
        self.assert_stores_match()

    def test_rebuild_restores_after_interrupted_indexing(self):
        self.embedder = BrokenEmbedder()
        with self.assertRaises(RuntimeError):
            self.run_main(str(self.directory))
        self.assertTrue(self.rows())
        self.assertEqual(self.points(), {})

        self.embedder = FakeEmbedder()
        self.assertEqual(self.run_main("--rebuild-qdrant"), 0)

        self.assert_stores_match()

    def test_rebuild_replaces_wrong_state(self):
        self.run_main(str(self.directory))
        expected = self.points()
        self.client.set_payload(
            COLLECTION,
            {"is_current": True, "doc_id": "STALE"},
            points=[expected["MPIR-7.1-01-03:v1:4.2"][0]],
        )

        self.assertEqual(self.run_main("--rebuild-qdrant"), 0)

        self.assertEqual(self.points(), expected)

    def test_rebuild_keeps_index_when_database_is_empty(self):
        ingest_dir.ensure_collection(self.client)

        self.assertEqual(self.run_main("--rebuild-qdrant"), 1)
        self.assertTrue(self.client.collection_exists(COLLECTION))

    def test_bad_file_saves_nothing(self):
        (self.directory / "broken.md").write_text("# 문서번호 없음\n\n본문", encoding="utf-8")

        self.assertEqual(self.run_main(str(self.directory)), 1)
        self.assertEqual(self.rows(), [])

    def test_duplicate_version_saves_nothing(self):
        shutil.copy(self.directory / "MP-6.4-01_v1.md", self.directory / "copy.md")

        self.assertEqual(self.run_main(str(self.directory)), 1)
        self.assertEqual(self.rows(), [])

    def test_verify_flag_and_verify_only_detect_parity_and_mismatches(self):
        self.assertEqual(self.run_main(str(self.directory), "--verify"), 0)
        self.assertEqual(self.run_main("--verify-only", str(self.directory)), 0)

        # Qdrant payload를 의도적으로 틀리게 만들면 --verify-only가 1을 반환해야 한다.
        target_point = self.points()["MPIR-7.1-01-03:v2:4.2"][0]
        self.client.set_payload(COLLECTION, {"is_current": False}, points=[target_point])
        self.assertEqual(self.run_main("--verify-only", str(self.directory)), 1)

    def test_unchanged_synced_documents_skip_reembedding(self):
        self.assertEqual(self.run_main(str(self.directory)), 0)
        # 변경 없는 상태에서 재실행하면 임베더를 호출하지 않고 완료되어야 한다.
        self.embedder = BrokenEmbedder()
        self.assertEqual(self.run_main(str(self.directory), "--verify"), 0)

        # Qdrant payload가 어긋난 경우에는 unchanged 문서라도 다시 임베딩해 복구한다.
        target_point = self.points()["MPIR-7.1-01-03:v2:4.2"][0]
        self.client.set_payload(COLLECTION, {"is_current": False}, points=[target_point])
        self.embedder = FakeEmbedder()
        self.assertEqual(self.run_main(str(self.directory), "--verify"), 0)


if __name__ == "__main__":
    unittest.main()
