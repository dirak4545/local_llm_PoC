"""KOLAS-008 모델 게이트웨이. 실제 openai SDK에 가짜 HTTP 응답을 연결해 검증한다."""
import asyncio
import json
import unittest
from dataclasses import dataclass, replace

import httpx
from openai import AsyncOpenAI

from app.chat.schemas.chat import LLMAnswerSchema, RoutedQuery
from app.core import llm
from app.core.config import Settings

ANSWER = {
    "has_sufficient_evidence": True,
    "answer": "범위 밖이다.",
    "comparison": None,
    "citations": [],
}
ROUTED = RoutedQuery(original_question="질문", search_queries=["질문"], route="reg_qa")


@dataclass(frozen=True)
class Section:
    section_id: str
    doc_id: str
    section_code: str
    content: str
    contextualized_content: str
    security_level: str = "public"


def virtual_section() -> Section:
    key = min(k for k in llm.virtual_section_keys() if k[0].endswith("v2:4.2"))
    return Section(*key)


def chat_body(content, finish="stop"):
    return {
        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def responses_body(content, status="completed"):
    return {
        "id": "r", "object": "response", "created_at": 0, "model": "m", "status": status,
        "output": [{"type": "message", "id": "msg", "role": "assistant", "status": status,
                    "content": [{"type": "output_text", "text": content, "annotations": []}]}],
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 13, "output_tokens": 5, "total_tokens": 18,
                  "input_tokens_details": {"cached_tokens": 3},
                  "output_tokens_details": {"reasoning_tokens": 1}},
    }


class GatewayTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.requests = []
        self.content = json.dumps(ANSWER, ensure_ascii=False)
        self.delay = 0.0
        self.status = 200
        self.finish = "stop"
        self.active = self.peak = 0

    async def handle(self, request):
        self.requests.append((request.url.path, json.loads(request.content)))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "원문 노출"}})
        if request.url.path.endswith("/responses"):
            status = "completed" if self.finish == "stop" else "incomplete"
            return httpx.Response(200, json=responses_body(self.content, status))
        return httpx.Response(200, json=chat_body(self.content, self.finish))

    def gateway(self, **overrides):
        config = Settings(_env_file=None, **{"benchmark_allow_cloud": True, **overrides})
        clients = [
            AsyncOpenAI(
                base_url="http://fake/v1", api_key="test", max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle)),
            )
            for _ in range(2)
        ]
        for client in clients:
            self.addAsyncCleanup(client.close)
        return llm.LLMGateway(config, local_client=clients[0], cloud_client=clients[1])

    async def test_providers_share_prompt_and_schema(self):
        gateway = self.gateway()
        section = virtual_section()
        results = [
            await gateway.generate_answer(ROUTED, [section], target=target)
            for target in ("local", "openai", "openai_upper")
        ]

        (local_path, local), (cloud_path, cloud), (_, upper) = self.requests
        self.assertTrue(local_path.endswith("/chat/completions"))
        self.assertTrue(cloud_path.endswith("/responses"))
        self.assertEqual(local["messages"], cloud["input"])
        [candidate] = json.loads(local["messages"][1]["content"])["candidates"]
        self.assertEqual(candidate["text"], section.content)
        self.assertNotIn(candidate["heading"], candidate["text"])
        self.assertEqual(
            local["response_format"]["json_schema"]["schema"], cloud["text"]["format"]["schema"]
        )
        self.assertEqual(
            [local["model"], cloud["model"], upper["model"]],
            ["qwen2.5:7b", "gpt-6-luna", "gpt-6.2-sol"],
        )
        self.assertEqual(cloud["reasoning"], {"effort": "none"})
        self.assertFalse(cloud["store"])
        self.assertEqual((results[0].input_tokens, results[0].output_tokens), (11, 7))
        self.assertEqual((results[1].cached_input_tokens, results[1].reasoning_tokens), (3, 1))

    def test_schema_is_strict(self):
        schema = LLMAnswerSchema.model_json_schema()
        for node in [schema, *schema["$defs"].values()]:
            self.assertFalse(node["additionalProperties"])
            self.assertEqual(set(node["required"]), set(node["properties"]))

    async def test_invalid_output_is_rejected(self):
        gateway = self.gateway()
        for content in (
            "답변입니다",
            "```json\n{}\n```",
            json.dumps({"has_sufficient_evidence": True, "answer": "a"}),
            json.dumps({**ANSWER, "extra": 1}),
        ):
            for target in ("local", "openai"):
                with self.subTest(content=content, target=target):
                    self.content = content
                    with self.assertRaises(llm.LLMParseError):
                        await gateway.generate_answer(ROUTED, [virtual_section()], target=target)

    async def test_truncated_output_is_rejected(self):
        self.finish = "length"
        gateway = self.gateway()
        for target in ("local", "openai"):
            with self.subTest(target=target), self.assertRaises(llm.LLMParseError):
                await gateway.generate_answer(ROUTED, [virtual_section()], target=target)

    async def test_timeout_releases_slot(self):
        gateway = self.gateway(llm_timeout_seconds=0.05, max_concurrent_llm=1)
        self.delay = 1
        with self.assertRaises(llm.LLMTimeoutError):
            await gateway.generate_answer(ROUTED, [virtual_section()])
        self.delay = 0
        await gateway.generate_answer(ROUTED, [virtual_section()])

    async def test_concurrency_limit_and_queue_timeout(self):
        gateway = self.gateway()
        self.delay = 0.05
        section = virtual_section()
        await asyncio.gather(*(gateway.generate_answer(ROUTED, [section]) for _ in range(5)))
        self.assertEqual(self.peak, 2)

        gateway = self.gateway(max_concurrent_llm=1, llm_queue_timeout_seconds=0.01)
        results = await asyncio.gather(
            *(gateway.generate_answer(ROUTED, [section]) for _ in range(2)),
            return_exceptions=True,
        )
        self.assertIsInstance(results[1], llm.LLMBusyError)

    async def test_local_failure_does_not_fall_back_to_cloud(self):
        self.status = 500
        with self.assertRaises(llm.LLMUnavailableError) as caught:
            await self.gateway().generate_answer(ROUTED, [virtual_section()])
        self.assertNotIn("원문 노출", str(caught.exception))
        self.assertEqual(len(self.requests), 1)

    async def test_cloud_requires_setting_and_virtual_content(self):
        allowed = virtual_section()
        cases = {
            "설정 꺼짐": (False, [allowed]),
            "본문이 다른 같은 번호": (True, [replace(allowed, content="실제 원문")]),
            "검색용 본문이 다름": (True, [replace(allowed, contextualized_content="실제 원문")]),
            "가상 절과 섞인 실제 절": (
                True, [allowed, replace(allowed, section_id="MP-9.9-01:v1:1")]
            ),
            "기밀": (True, [replace(allowed, security_level="confidential")]),
        }
        for name, (enabled, sections) in cases.items():
            for target in ("openai", "openai_upper"):
                with self.subTest(name, target=target):
                    gateway = self.gateway(benchmark_allow_cloud=enabled)
                    with self.assertRaises(llm.CloudTransferBlockedError):
                        await gateway.generate_answer(ROUTED, sections, target=target)
        self.assertEqual(self.requests, [])

    async def test_cloud_provider_setting_is_also_checked(self):
        gateway = self.gateway(llm_provider="openai", benchmark_allow_cloud=False)
        with self.assertRaises(llm.CloudTransferBlockedError):
            await gateway.generate_answer(ROUTED, [virtual_section()])
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
