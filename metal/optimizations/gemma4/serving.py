"""The muse-inference rc7 HTTP app with one bounded, cancellable MLX worker."""

import asyncio
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

from muse_inference._vendor.llm_server import protocol as wire
from muse_inference._vendor.llm_server import server
from muse_inference._vendor.llm_server.errors import APIError, ContextLengthExceeded
from muse_inference._vendor.llm_server.hud.metrics import Metrics
from muse_inference._vendor.llm_server.session_runtime import GenStats
from muse_inference.runtime import bind_server
from muse_inference.timings import RequestMetrics, TimingHeaders

from .admission import RequestGuard, describe_api, resolve, session
from .chat import Inference
from .runtime import TooLong

HOST = "127.0.0.1"
MODEL_ID = "gemma-4-31b-it"
LOGGER = logging.getLogger("gemma4")


def unavailable():
    return APIError(503, "Server stopping", "server_error", "unavailable")


def usage(reply):
    return wire.Usage(
        prompt_tokens=reply.prompt,
        completion_tokens=reply.generated,
        total_tokens=reply.prompt + reply.generated,
        prompt_tokens_details=wire.PromptTokensDetails(cached_tokens=reply.reused),
    )


def completion(model_id, result):
    return wire.ChatCompletionResponse(
        model=model_id,
        choices=[
            wire.Choice(
                message=wire.ResponseMessage(content=result.content),
                finish_reason=result.reason,
            )
        ],
        usage=usage(result),
    )


class Job:
    """The event loop owns the task and mailbox. MLX values stay on the worker."""

    def __init__(self, name, stream, observer):
        self.observer = observer
        self.first_text = None
        self.name = name
        self.loop = asyncio.get_running_loop()
        self.stop = threading.Event()
        self.ready = asyncio.Event()
        self.started = False
        self.task = None
        self.result = None
        self.mail = asyncio.Queue() if stream else None
        self.space = threading.BoundedSemaphore(16)

    def admit(self):
        self.loop.call_soon_threadsafe(self.ready.set)

    def publish(self, text):
        if self.first_text is None:
            self.first_text = time.monotonic()
        if self.mail is None:
            return
        # A slow client cannot allocate arbitrary output buffers or hold the
        # only GPU lane forever. Disconnect also wakes a blocked producer.
        until = time.monotonic() + 30
        while not self.space.acquire(timeout=0.1):
            if self.stop.is_set():
                raise InterruptedError
            if time.monotonic() >= until:
                raise APIError(408, "Stream consumer stalled", "server_error", "stream_timeout")
        self.loop.call_soon_threadsafe(self.mail.put_nowait, text)

    def cancel(self):
        self.stop.set()
        if not self.started:
            self.task.cancel()

    async def close(self):
        if self.task.done():
            return
        self.cancel()
        await asyncio.shield(asyncio.gather(self.task, return_exceptions=True))


class EventStream:
    """Explicit close also works when the peer leaves before the first iteration."""

    def __init__(self, job, model_id, include_usage):
        self.job = job
        self.include_usage = include_usage
        self.kw = dict(model=model_id, id=f"chatcmpl-{uuid.uuid4().hex}", created=int(time.time()))

    def chunk(self, delta, finish=None):
        chunk = wire.ChatCompletionChunk(
            **self.kw,
            choices=[wire.ChunkChoice(delta=wire.DeltaMessage(**delta), finish_reason=finish)],
        )
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    async def __aiter__(self):
        yield self.chunk({"role": "assistant"})
        while True:
            text = await self.job.mail.get()
            if text is None:
                break
            self.job.space.release()
            yield self.chunk({"content": text})
        result = self.job.result
        if isinstance(result, APIError):
            yield f"data: {json.dumps(result.body())}\n\n"
        else:
            yield self.chunk({}, result.reason)
            if self.include_usage:
                final = wire.ChatCompletionChunk(**self.kw, choices=[], usage=usage(result))
                yield f"data: {final.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"

    async def aclose(self):
        await self.job.close()


class Serving:
    """rc7 serving adapter. Admission and cancellation never need an MLX lock."""

    def __init__(self, config, model_id, pool):
        self.config = config
        self.model_id = model_id
        self.max_context = config.context
        self.pool = pool
        self.healthy = False
        self.description = None
        self.worker = None
        self.lock = asyncio.Lock()
        self.jobs = set()

    @staticmethod
    def error_body(error):
        return error.body()

    def _load(self, factory):
        self.worker = factory(self.config)
        return self.worker.rt.settings()

    def _release(self):
        self.worker = None

    def _execute(self, job, inputs):
        try:
            if inputs is None:
                self.worker.clear(job.name)
                return None
            messages, options = inputs
            return self.worker.reply(
                messages,
                options,
                job.name,
                ready=job.admit,
                publish=job.publish if job.mail is not None or job.observer else None,
                cancel=job.stop.is_set,
            )
        except TooLong as exc:
            return ContextLengthExceeded(exc.count, exc.limit, exc.maximum)
        except InterruptedError:
            return APIError(499, "Request cancelled", "server_error", "cancelled")
        except APIError as exc:
            # Do not transfer a traceback retaining a live graph to the event loop.
            return APIError(exc.status, exc.message, exc.err_type, exc.code)
        except Exception as exc:
            LOGGER.error("Gemma generation failed (%s)", type(exc).__name__)
            return APIError(500, "Generation failed", "server_error", "generation_failed")

    async def _run(self, job, inputs):
        async with self.lock:
            if job.stop.is_set():
                job.result = unavailable()
                return
            job.started = True
            if job.observer:
                job.observer.activate()
            job.result = await job.loop.run_in_executor(self.pool, self._execute, job, inputs)
            if not self.healthy and isinstance(job.result, APIError) and job.result.status == 499:
                job.result = unavailable()
            if job.observer and job.result is not None and not isinstance(job.result, APIError):
                # The wheel's header records actual first visible output. Rates
                # exclude tokenization, and decode starts after the first ID.
                if job.first_text is not None:
                    job.observer.output(job.first_text)
                row = job.result
                new = row.prompt - row.reused
                job.observer.record_stats(
                    GenStats(
                        prompt_tokens=row.prompt,
                        completion_tokens=row.generated,
                        reused_prompt_tokens=row.reused,
                        prefilled_prompt_tokens=new,
                        finish_reason=row.reason,
                        terminal_received=True,
                        prefill_ms=1000 * row.prefill_s,
                        decode_ms=1000 * row.decode_s,
                        total_ms=1000 * (row.prefill_s + row.decode_s),
                        prefill_tok_s=new / row.prefill_s if row.prefill_s else 0,
                        decode_tok_s=(row.generated - 1) / row.decode_s if row.decode_s else 0,
                    )
                )

    def submit(self, name, inputs, stream=False, observer=None):
        if not self.healthy:
            raise unavailable()
        if name and any(job.name == name for job in self.jobs):
            raise APIError(409, "Session is busy", "invalid_request_error", "session_busy")
        if len(self.jobs) >= 1 + self.config.queue:
            raise APIError(429, "Inference queue is full", "rate_limit_error", "queue_full")
        job = Job(name, stream, observer)
        self.jobs.add(job)

        def finish(task):
            self.jobs.discard(job)
            if task.cancelled():
                job.result = APIError(499, "Request cancelled", "server_error", "cancelled")
            elif task.exception() is not None:
                self.healthy = False
                job.result = APIError(503, "Worker unavailable", "server_error", "unavailable")
            job.ready.set()
            if job.mail is not None:
                job.mail.put_nowait(None)

        job.task = asyncio.create_task(self._run(job, inputs))
        job.task.add_done_callback(finish)
        return job

    async def create(self, req, observer=None):
        messages, options, name = resolve(req, self.model_id, self.config.defaults)
        job = self.submit(name, (messages, options), req.stream, observer)
        try:
            # Detect context overflow before rc7 commits status and SSE headers.
            if req.stream:
                await job.ready.wait()
                if isinstance(job.result, APIError):
                    raise job.result
                return EventStream(
                    job, self.model_id, req.stream_options and req.stream_options.include_usage
                )
            await asyncio.shield(job.task)
            if isinstance(job.result, APIError):
                raise job.result
            return completion(self.model_id, job.result)
        except BaseException:
            await job.close()
            raise

    async def close_session(self, name):
        job = self.submit(session(name), None)
        await asyncio.shield(job.task)
        if isinstance(job.result, APIError):
            raise job.result

    reset_session = close_session

    def stop_accepting(self):
        # Leave queued HTTP tasks alive to send a structured error. No queued
        # request should enter MLX after the server begins to drain.
        self.healthy = False
        for job in self.jobs:
            job.stop.set()

    async def shutdown(self):
        self.stop_accepting()
        await asyncio.gather(*(job.task for job in self.jobs), return_exceptions=True)
        await asyncio.get_running_loop().run_in_executor(self.pool, self._release)


def build_app(config, model_id=MODEL_ID, *, factory=Inference):
    @asynccontextmanager
    async def lifespan():
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma-mlx") as pool:
            adapter = Serving(config, model_id, pool)
            try:
                info = await asyncio.get_running_loop().run_in_executor(
                    pool, adapter._load, factory
                )
                adapter.description = dict(
                    model=model_id,
                    settings=info,
                    defaults=asdict(config.defaults),
                    context=config.context,
                    queue=config.queue,
                    keep=config.keep,
                    cache_gib=config.cache_gib,
                    gpu_batch=1,
                )
                print(json.dumps(adapter.description, allow_nan=False), flush=True)
                adapter.healthy = True
                yield adapter
            finally:
                await adapter.shutdown()

    app = server.build_app(
        None,
        model_id,
        serving_factory=lifespan,
        max_context=config.context,
        max_concurrent_requests=1,
    )

    @app.get("/v1/gemma/settings")
    async def settings():
        """Read the startup contract without exposing paths or touching the worker."""
        return app.state.serving.description

    describe_api(app, model_id, config)
    app.state.telemetry = RequestMetrics(Metrics(), False)
    app.add_middleware(TimingHeaders)
    app.add_middleware(RequestGuard)
    return app


def serve(config, port, model_id=MODEL_ID):
    import uvicorn

    if not 0 <= port <= 65535:
        raise ValueError("Use a TCP port from 0 to 65535")
    with bind_server(HOST, port) as listener:
        port = listener.getsockname()[1]
        print(json.dumps({"listening": HOST, "port": port}), flush=True)
        app = build_app(config, model_id)

        class Server(uvicorn.Server):
            async def shutdown(self, sockets=None):
                # Uvicorn waits for active connections *before* lifespan exit.
                # Signal the computation first, then drain SSE and release MLX.
                adapter = getattr(app.state, "serving", None)
                if adapter is not None:
                    adapter.stop_accepting()
                await super().shutdown(sockets=sockets)

        service = Server(
            uvicorn.Config(
                app,
                host=HOST,
                port=port,
                access_log=False,
                timeout_graceful_shutdown=5,
            )
        )
        service.run(sockets=[listener])
        if not service.started:
            raise RuntimeError("Gemma startup failed")
