# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0
# Modified by ASDF Inc. for Turbo prompt counting and bundled Glimmer 1.5 defaults.
"""Serving adapters for a user-selected HF tokenizer or a Glimmer 1.5 release profile."""

from pathlib import Path

from . import _m5_requests
from ._vendor.glimmer.chat_template import MuseGlimmerChatTemplate
from ._vendor.glimmer.serve import MuseGlimmerServingChat
from ._vendor.llm_server.errors import APIError
from .resources import resource_path


class SelectedTemplate(MuseGlimmerChatTemplate):
    def __init__(self, tokenizer_dir, **kwargs):
        # Explicit None selects the tokenizer's Jinja instead of the legacy default.
        kwargs.setdefault("chat_template", None)
        super().__init__(tokenizer_dir, **kwargs)
        # An external template owns its defaults even if its directory is
        # named glimmer_1_5 or the request uses a bundled model identifier.
        self.bundled_glimmer_15 = (
            kwargs["chat_template"] is None
            and Path(tokenizer_dir).resolve() == resource_path("tokenizers/glimmer_1_5").resolve()
        )


class SelectedTemplateChat(MuseGlimmerServingChat):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if _m5_requests.enabled():
            backend = getattr(getattr(self._template, "_hf", None), "backend_tokenizer", None)
            if backend is not None and not backend.padding and not backend.truncation:
                pool = _m5_requests.PromptLengths(backend)
                self._m5_counts = pool
                self._m5_static = (backend, pool.splittable)

    async def _m5_prompt_count(self, prompt, req):
        # An upper bound is never exposed as a token count. The worker
        # still receives the unmodified input and enforces exact limits.
        if _m5_requests.already_fits(self, prompt, req):
            return None
        return await _m5_requests.prompt_count(self, prompt)

    def _normalize_reasoning(self, req):
        if _m5_requests.enabled() and getattr(self._template, "bundled_glimmer_15", False):
            req = _m5_requests.defaults(req)
        reasoning = req.reasoning or {}
        self._validate_reasoning_options(reasoning)
        kwargs = dict(req.chat_template_kwargs or {})
        # Accept OpenAI, OpenRouter, and direct template kwargs without allowing
        # one control to silently override another. No override: keep Jinja's default.
        controls = [v for v in (req.reasoning_effort, reasoning.get("effort"),
                                kwargs.get("reasoning_effort"), kwargs.get("reasoning_strength")) if v is not None]
        if controls:
            effort = controls[0]
            if any(value != effort for value in controls[1:]):
                raise APIError(400, "Conflicting reasoning effort controls", "invalid_request_error", "invalid_value")
            if effort not in ("low", "medium", "high", "xhigh"):
                raise APIError(400, "Expected reasoning effort low, medium, high or xhigh",
                               "invalid_request_error", "invalid_value")
            kwargs["reasoning_effort"] = effort  # Glimmer 1.5
            kwargs["reasoning_strength"] = effort  # external templates using the older keyword
        return req.model_copy(update={"reasoning": None, "reasoning_effort": None, "chat_template_kwargs": kwargs})
