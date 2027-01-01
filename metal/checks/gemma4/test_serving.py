"""Run against the pinned rc7 wire app without any checkpoint or Metal device."""

import asyncio
import json
import threading
import unittest
from pathlib import Path

import httpx
from muse_inference._vendor.llm_server.errors import APIError
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from optimizations.gemma4.admission import ACCEPT
from optimizations.gemma4.chat import Config, Options, Reply, TooLong
from optimizations.gemma4.serving import MODEL_ID, build_app

ROUTE = "/v1/chat/completions"
QUERY = dict(model=MODEL_ID, messages=[dict(role="user", content="短く")], seed=123)


class FakeInference:
    def __init__(self, config):
        self.config = config
        self.owner = threading.get_ident()
        self.rt = self
        self.gate = threading.Event()
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.seen = []

    def settings(self):
        return {"fixture": True}

    def clear(self, name):
        assert threading.get_ident() == self.owner
        self.seen.append(("clear", name))

    def reply(self, messages, options, name, *, ready, publish, cancel):
        assert threading.get_ident() == self.owner
        question = messages[-1]["content"]
        self.seen.append((question, name, options))
        if question == "long":
            raise TooLong(235, options.maximum, self.config.context)
        ready()
        if question == "many":
            for _ in range(16):
                publish("字")
            self.started.set()
            publish("終")
        if question == "wait":
            self.started.set()
            while not self.gate.wait(0.005):
                if cancel():
                    self.stopped.set()
                    raise InterruptedError
        if publish:
            publish("青")
            publish("空")
        return Reply("青空", "stop", 100, 3, int(name is not None) * 8, options.seed)


class TestServing(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = build_app(
            Config(Path("target"), Path("assistant"), context=256, defaults=Options(32), queue=1),
            factory=FakeInference,
        )
        self.lifetime = self.app.router.lifespan_context(self.app)
        await self.lifetime.__aenter__()
        self.serving = self.app.state.serving
        self.worker = self.serving.worker
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        self.worker.gate.set()
        await self.client.aclose()
        await self.lifetime.__aexit__(None, None, None)
        self.assertFalse(self.serving.jobs)
        self.assertIsNone(self.serving.worker)
        self.assertIsNone(self.app.state.serving)

    async def test_contract(self):
        self.assertEqual((await self.client.get("/health")).json(), {"status": "ok"})
        info = (await self.client.get("/v1/gemma/settings")).json()
        self.assertEqual(info["gpu_batch"], 1)
        self.assertEqual(info["settings"], {"fixture": True})
        self.assertNotIn("target", json.dumps(info))
        (model,) = (await self.client.get("/v1/models")).json()["data"]
        self.assertEqual((model["id"], model["context_length"]), (MODEL_ID, 256))
        body = dict(
            QUERY, session_id="body", max_completion_tokens=21, temperature=0, top_p=1, top_k=8
        )
        response = await self.client.post(
            ROUTE, json=body, headers={"X-Session-Affinity": "header"}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["choices"][0]["message"], dict(role="assistant", content="青空"))
        self.assertEqual(payload["usage"]["total_tokens"], 103)
        self.assertEqual(payload["usage"]["prompt_tokens_details"]["cached_tokens"], 8)
        self.assertEqual(self.worker.seen, [("短く", "body", Options(21, 123, 0, 1, 8))])
        self.assertEqual((await self.client.post("/v1/sessions/body/reset")).status_code, 200)
        self.assertEqual((await self.client.delete("/v1/sessions/body")).status_code, 200)
        self.assertEqual(self.worker.seen[1:], [("clear", "body")] * 2)

    async def test_schema_describes_the_text_subset(self):
        from jsonschema import Draft202012Validator

        info = await self.client.get("/openapi.json")
        self.assertEqual(info.status_code, 200)
        schema = info.json()
        types = schema["components"]["schemas"]
        self.assertNotIn("ToolCall", types)
        self.assertEqual(set(types["ChatCompletionRequest"]["properties"]), ACCEPT)
        self.assertIn(MODEL_ID, types["ChatCompletionRequest"]["properties"]["model"]["enum"])
        post = schema["paths"][ROUTE]["post"]
        self.assertIn("text/event-stream", post["responses"]["200"]["content"])
        request = dict(components=schema["components"], **types["ChatCompletionRequest"])
        Draft202012Validator.check_schema(request)
        check = Draft202012Validator(request)
        check.validate(QUERY)
        check.validate(
            dict(
                QUERY,
                stream=True,
                stream_options={"include_usage": True},
                messages=[dict(role="user", content=[dict(type="text", text="一言")])],
            )
        )
        for fields in (
            dict(model="other"),
            dict(n=2),
            dict(max_tokens=257),
            dict(stop=["x"]),
            dict(chat_template_kwargs={"enable_thinking": True}),
            dict(messages=[dict(role="tool", content="x")]),
            dict(messages=[dict(role="user", content=[dict(type="image")])]),
        ):
            self.assertFalse(check.is_valid(dict(QUERY, **fields)))

    async def test_sse(self):
        for usage in (False, True):
            body = dict(QUERY, stream=True, stream_options=dict(include_usage=usage))
            response = await self.client.post(
                ROUTE, json=body, headers={"X-ExecuTorch-Session-ID": "alt"}
            )
            self.assertEqual(self.worker.seen[-1][1], "alt")
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            *lines, end = response.text.strip().split("\n\n")
            self.assertEqual(end, "data: [DONE]")
            chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
            self.assertEqual(len({c["id"] for c in chunks}), 1)
            if usage:
                final = chunks.pop()
                self.assertEqual(final["choices"], [])
                self.assertEqual(final["usage"]["completion_tokens"], 3)
            self.assertTrue(all("usage" not in c for c in chunks))
            choices = [c["choices"][0] for c in chunks]
            self.assertEqual(choices[0]["delta"], {"role": "assistant"})
            self.assertEqual(choices[-1]["finish_reason"], "stop")
            self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "青空")

    async def test_reject_before_inference(self):
        for extra in (
            dict(model="bad"),
            dict(top_p=0),
            dict(top_k=-1),
            dict(top_k=262145),
            dict(top_k=True),
            dict(temperature=-1),
            dict(temperature=10),
            dict(stream="true"),
            dict(stream_options={}),
            dict(seed=-1),
            dict(seed=2**64),
            dict(max_tokens=0),
            dict(max_tokens=1, max_completion_tokens=2),
            dict(session_id="shared space"),
            dict(tools=[]),
            dict(stop="end"),
            dict(misspelled=42),
            dict(n=2),
            dict(chat_template_kwargs=dict(enable_thinking=True)),
            dict(messages=[]),
            dict(messages=[dict(role="assistant", content="yo")]),
            dict(messages=[dict(role="user", content="foo", name="x")]),
            dict(messages=[dict(role="user", content=[dict(type="image_url", url="x")])]),
            dict(messages=[dict(role="user", content=None)]),
        ):
            with self.subTest(extra=extra):
                result = await self.client.post(ROUTE, json=dict(QUERY, **extra))
                self.assertIn(result.status_code, (400, 404, 422))
                self.assertIn("error", result.json())
        for data in (b'{"a":1,"a":2}', b'{"messages": [}', b"\xff", b'{"temperature":NaN}'):
            result = await self.client.post(
                ROUTE, content=data, headers={"Content-Type": "application/json"}
            )
            self.assertEqual(result.status_code, 400)
        self.assertFalse(self.worker.seen)

    async def test_overflow_before_stream(self):
        for stream in (True, False):
            body = dict(QUERY, messages=[dict(role="user", content="long")], stream=stream)
            result = await self.client.post(ROUTE, json=body)
            self.assertEqual(result.status_code, 400)
            self.assertEqual(result.json()["error"]["code"], "context_length_exceeded")

    async def test_close_before_first_iteration_and_queue(self):
        req = ChatCompletionRequest(
            messages=[dict(role="user", content="wait")], session_id="one", stream=True
        )
        stream = await self.serving.create(req)
        self.assertTrue(await asyncio.to_thread(self.worker.started.wait, 1))
        busy = await self.client.post(ROUTE, json=dict(QUERY, session_id="one"))
        self.assertEqual(busy.status_code, 409)
        self.assertEqual((await self.client.delete("/v1/sessions/one")).status_code, 409)
        queued = asyncio.create_task(self.serving.create(ChatCompletionRequest(**QUERY)))
        await asyncio.sleep(0)
        refused = await self.client.post(ROUTE, json=QUERY)
        self.assertEqual(refused.status_code, 429)
        self.assertEqual(refused.headers["retry-after"], "1")
        queued.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await queued
        await asyncio.wait_for(stream.aclose(), timeout=2)
        self.assertTrue(self.worker.stopped.is_set())
        self.assertEqual(len(self.worker.seen), 1)
        self.assertFalse(self.serving.jobs)
        retry = await self.client.post(ROUTE, json=dict(QUERY, session_id="one"))
        self.assertEqual(retry.status_code, 200)

    async def test_drain(self):
        req = ChatCompletionRequest(
            messages=[dict(role="user", content="wait")], session_id="active", stream=True
        )
        stream = await self.serving.create(req)
        self.assertTrue(await asyncio.to_thread(self.worker.started.wait, 1))
        waiting = asyncio.create_task(self.serving.create(ChatCompletionRequest(**QUERY)))
        await asyncio.sleep(0)
        self.assertEqual(len(self.serving.jobs), 2)
        self.serving.stop_accepting()
        self.assertEqual((await self.client.get("/health")).status_code, 503)
        for _ in range(2):
            self.assertEqual((await self.client.post(ROUTE, json=QUERY)).status_code, 503)
        with self.assertRaises(APIError) as caught:
            await asyncio.wait_for(waiting, timeout=2)
        self.assertEqual(caught.exception.status, 503)
        chunks = [x async for x in stream]
        self.assertIn("unavailable", chunks[-2])
        self.assertEqual(chunks[-1].strip(), "data: [DONE]")
        self.assertEqual(len(self.worker.seen), 1)
        self.assertTrue(self.worker.stopped.is_set())
        await stream.aclose()

    async def test_disconnect_with_full_mailbox(self):
        req = ChatCompletionRequest(messages=[dict(role="user", content="many")], stream=True)
        stream = await self.serving.create(req)
        self.assertTrue(await asyncio.to_thread(self.worker.started.wait, 1))
        self.assertFalse(stream.job.task.done())
        await asyncio.wait_for(stream.aclose(), timeout=2)
        self.assertFalse(self.serving.jobs)
        self.assertEqual((await self.client.post(ROUTE, json=QUERY)).status_code, 200)

    async def test_chunked_request_and_errors(self):
        async def chunks():
            yield b'{"messages":[{"role":"user",'
            yield b'"content":[{"type":"text","text":"w"},{"type":"text","text":"x"}]}]}'

        request = {"content-type": "application/json; charset=utf-8"}
        reply = await self.client.post(ROUTE, content=chunks(), headers=request)
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(self.worker.seen[-1][0], "wx")
        for headers in ({"content-type": "text/plain"}, {**request, "content-encoding": "gzip"}):
            res = await self.client.post(ROUTE, content=chunks(), headers=headers)
            self.assertEqual(res.status_code, 415)
        with self.assertRaises(APIError):
            await self.serving.close_session("not/allowed")
        self.assertEqual(len(self.worker.seen), 1)

    async def test_cancel_during_creation(self):
        req = ChatCompletionRequest(messages=[dict(role="user", content="wait")])
        running = asyncio.create_task(self.serving.create(req))
        self.assertTrue(await asyncio.to_thread(self.worker.started.wait, 1))
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertTrue(self.worker.stopped.is_set())
        with self.assertRaises(APIError):
            await self.serving.close_session("not valid")
