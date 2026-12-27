"""Access a pinned upstream launcher option absent from the top-level CLI.
Modified from Meta muse-inference rc6. Copyright (c) Meta Platforms, Inc. and affiliates. Apache-2.0.
This is only for the comparison at 512K, cap 8. No changes are made to
the installed vendor package, chat adapter, tokenizer or native worker.
"""
import logging
import sys
from pathlib import Path

import uvicorn

from muse_inference import cli, glimmer, runtime
from muse_inference.config import Settings, load_settings
from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
from muse_inference._vendor.glimmer import serve_batching
from muse_inference._vendor.llm_server.hud.metrics import Metrics
from muse_inference._vendor.llm_server.worker_client import WorkerError
from muse_inference.timings import RequestMetrics, TimingHeaders


def options(argv):
    a = cli.parser().parse_args(argv)
    if a.command != "serve" or not a.model or a.config:
        raise ValueError("Expected explicit local model settings")
    s = load_settings({k: v for k, v in vars(a).items() if k in Settings.model_fields and v is not None})
    path = runtime.resolve_model(Path(s.model))
    if (path.suffix != ".pte" or s.host != "127.0.0.1" or s.port == 8082 or s.concurrency != 8
            or s.context != 786432 or s.prefix_cache_entries != 1 or s.kv_storage is not None
            or not s.dflash or s.dflash_n_draft != 7 or not s.helion_attention
            or not s.device_optimized_linears):
        raise ValueError("Invalid 512K stock comparison")
    s = s.model_copy(update={"prefix_checkpoint_prompt_end": "initial", "dflash_draft": None})
    backend = glimmer.server_options(path, s) + ["--api-dialect", "openai", "--prefix-capture-slots", "1"]
    opts = serve_batching._parse_args(backend)
    if (opts.prefix_capture_slots != 1 or opts.prefix_checkpoint_prompt_end != "initial"
            or (opts.max_sessions, opts.max_inflight_requests, opts.max_decode_sequences) != (8, 8, 8)
            or (8 + opts.prefix_capture_slots + s.prefix_cache_entries) * s.context > 8388608):
        raise ValueError("Unexpected upstream session or capture settings")
    return s, opts


def limited_server():
    runtime.check_platform()
    settings, args = options(sys.argv[1:])
    app = serve_batching.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=SelectedTemplateChat,
        worker_env=glimmer.worker_environment(settings))
    hud = app.state.telemetry
    app.state.telemetry = RequestMetrics(hud if hud is not None else Metrics(), hud is not None)
    app.add_middleware(TimingHeaders)
    startup = runtime.WorkerStartup(app, WorkerError)
    logger = logging.getLogger("uvicorn.error")
    logger.addFilter(startup)
    try:
        with runtime.bind_server(settings.host, settings.port) as sock:
            service = uvicorn.Server(uvicorn.Config(startup, host=settings.host, port=settings.port,
                                                   log_level="info"))
            service.run(sockets=[sock])
            return 0 if service.started else 3
    finally:
        logger.removeFilter(startup)
