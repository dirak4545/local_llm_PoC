"""운영 환경(`ENV=prod`) API 문서·지표 차단 및 `deploy/Caddyfile` 검증 (KOLAS-015)."""
from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
CADDYFILE = ROOT / "deploy" / "Caddyfile"


class ProdHardeningTest(unittest.TestCase):
    def test_dev_exposes_docs_and_metrics(self):
        dev_app = create_app(Settings(env="dev"))
        client = TestClient(dev_app, client=("127.0.0.1", 50000))
        for path in ("/health", "/docs", "/redoc", "/openapi.json", "/metrics"):
            with self.subTest(path=path):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200)

    def test_prod_disables_docs_and_ui_but_keeps_health(self):
        prod_app = create_app(Settings(env="prod"))
        client = TestClient(prod_app, client=("127.0.0.1", 50000))

        self.assertEqual(client.get("/health").status_code, 200)
        for path in ("/docs", "/redoc", "/openapi.json", "/ui/"):
            with self.subTest(path=path):
                self.assertEqual(client.get(path).status_code, 404)

    def test_prod_metrics_allows_direct_local_and_blocks_external_or_proxied(self):
        prod_app = create_app(Settings(env="prod"))

        # 로컬 Prometheus의 직접 스크랩(127.0.0.1, 프록시 헤더 없음)은 허용한다.
        local_client = TestClient(prod_app, client=("127.0.0.1", 50000))
        self.assertEqual(local_client.get("/metrics").status_code, 200)

        # Cloudflare / Caddy 등 프록시 경유 외부 요청은 403으로 차단한다.
        for header_name, header_val in (
            ("CF-Connecting-IP", "203.0.113.10"),
            ("X-Forwarded-For", "203.0.113.10"),
            ("Forwarded", "for=203.0.113.10"),
        ):
            with self.subTest(header=header_name):
                resp = local_client.get("/metrics", headers={header_name: header_val})
                self.assertEqual(resp.status_code, 403)

        # 외부 원격 IP 직접 접근도 차단한다.
        external_client = TestClient(prod_app, client=("203.0.113.25", 50000))
        self.assertEqual(external_client.get("/metrics").status_code, 403)
        self.assertEqual(external_client.get("/metrics/").status_code, 403)

    def test_caddyfile_blocks_all_internal_and_bypass_paths(self):
        self.assertTrue(CADDYFILE.exists(), "deploy/Caddyfile이 존재해야 합니다.")
        content = CADDYFILE.read_text(encoding="utf-8")
        self.assertIn("bind 127.0.0.1", content)
        self.assertIn("handle @blocked", content)
        self.assertIn("respond 403", content)
        self.assertIn("handle_path /api/*", content)
        self.assertIn("reverse_proxy 127.0.0.1:8000", content)
        for blocked in (
            "/metrics*",
            "/docs*",
            "/redoc*",
            "/openapi.json",
            "/api/metrics*",
            "/api/docs*",
            "/api/redoc*",
            "/api/openapi.json",
        ):
            with self.subTest(blocked=blocked):
                self.assertIn(blocked, content)


if __name__ == "__main__":
    unittest.main()
