"""Paired upstream launch control. Leave admission at eight and vary one worker flag.
Adapted from Meta muse-inference rc6. Copyright (c) Meta Platforms, Inc. and affiliates.
Apache-2.0. This diagnostic uses the installed serving API with an explicit decode limit.
"""
import sys
from pathlib import Path

import uvicorn


def controlled_server(decodes):
    from muse_inference import cli, glimmer, runtime
    from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
    from muse_inference._vendor.glimmer import serve_batching
    from muse_inference.config import Settings, load_settings

    runtime.check_platform()
    args = cli.parser().parse_args(sys.argv[1:])
    if args.command != "serve" or args.config or not args.model:
        raise ValueError("Expected explicit local model settings")
    settings = load_settings({key: val for key, val in vars(args).items()
                              if key in Settings.model_fields and val is not None})
    path = runtime.resolve_model(Path(settings.model))
    backend = glimmer.server_options(path, settings)
    options = serve_batching._parse_args([*backend, "--api-dialect", "openai"])
    if (path.suffix != ".pte" or settings.host != "127.0.0.1" or settings.port == 8082
            or (options.max_sessions, options.max_inflight_requests, options.max_decode_sequences)
            != (8, 8, 8) or settings.context != 327680 or settings.prefix_cache_entries not in (0, 8)
            or not settings.dflash or settings.kv_storage is not None or decodes not in (1, 8)):
        raise ValueError("Unexpected arguments for the upstream slot control")
    options.max_decode_sequences = decodes
    service = serve_batching.build_app_from_args(
        options, template_factory=SelectedTemplate, chat_factory=SelectedTemplateChat,
        worker_env=glimmer.worker_environment(settings))
    uvicorn.run(service, host=settings.host, port=settings.port, access_log=False)

