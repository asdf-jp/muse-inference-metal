"""Narrow the shared rc7 wire contract to supported Gemma text features."""

import json
import re
from dataclasses import replace

from muse_inference._vendor.llm_server.errors import APIError
from starlette.responses import JSONResponse

from .chat import validate_messages
from .weights import VOCAB

BODY_LIMIT = 8 << 20
SESSION = r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}"
SAMPLING = ("temperature", "top_p", "top_k", "seed")
ACCEPT = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "n",
    "session_id",
    "max_tokens",
    "max_completion_tokens",
    "chat_template_kwargs",
    *SAMPLING,
}


def invalid(message, code="invalid_value"):
    return APIError(400, message, "invalid_request_error", code)


def session(name):
    if name is not None and not re.fullmatch(SESSION, name):
        raise invalid(
            "Use a 1-128 character URL-safe session ID starting with a letter, digit or _"
        )
    return name


def resolve(req, model_id, defaults):
    """Process typed common requests after header-based session resolution."""
    if req.model is not None and req.model != model_id:
        raise APIError(
            404, "Use the model ID from /v1/models", "invalid_request_error", "model_not_found"
        )
    if req.n != 1:
        raise invalid("Only n=1 is supported", "unsupported_parameter")
    if req.stream_options is not None and not req.stream:
        raise invalid("stream_options requires stream=true")
    if req.max_tokens is not None and req.max_completion_tokens is not None:
        raise invalid("Supply only one completion limit")
    fields = {key: getattr(req, key) for key in SAMPLING if getattr(req, key) is not None}
    if req.max_tokens is not None or req.max_completion_tokens is not None:
        fields["maximum"] = req.resolved_max_tokens()
    messages = []
    for item in req.messages:
        text = item.content
        if isinstance(text, list):
            if not text or not all(
                set(part) == {"type", "text"}
                and part["type"] == "text"
                and type(part["text"]) is str
                for part in text
            ):
                raise invalid("Only plain text or arrays of text parts are supported")
            text = "".join(part["text"] for part in text)
        messages.append(dict(role=item.role, content=text))
    try:
        validate_messages(messages)
        options = replace(defaults, **fields)
    except ValueError as exc:
        raise invalid(str(exc)) from exc
    return messages, options, session(req.session_id)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("Invalid JSON number")


def check_fields(body):
    """Check before the shared Pydantic parser can coerce or drop extra fields."""
    try:
        raw = json.loads(
            body.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError) as exc:
        raise invalid("Expected a UTF-8 JSON object without duplicate keys") from exc
    if not isinstance(raw, dict):
        raise invalid("Expected a JSON object")
    if raw.keys() - ACCEPT:
        raise invalid("Unsupported request field. See the Gemma text API.", "unsupported_parameter")
    if type(raw.get("stream", False)) is not bool:
        raise invalid("stream must be boolean")
    opts = raw.get("stream_options")
    if opts is not None and (
        type(opts) is not dict
        or opts.keys() - {"include_usage"}
        or type(opts.get("include_usage", False)) is not bool
    ):
        raise invalid("Only stream_options.include_usage (boolean) is supported")
    template = raw.get("chat_template_kwargs")
    if template is not None and (
        type(template) is not dict
        or template.keys() - {"enable_thinking"}
        or template.get("enable_thinking", False) is not False
    ):
        raise invalid("Gemma supports only enable_thinking=false", "unsupported_parameter")
    messages = raw.get("messages")
    if not isinstance(messages, list) or not messages:
        raise invalid("Expected nonempty messages")
    if any(not isinstance(m, dict) or set(m) != {"role", "content"} for m in messages):
        raise invalid("Only role and content are supported in messages")


def describe_api(app, model_id, config):
    """Limit the common OpenAPI request schema to what this adapter accepts."""
    app.title = "Muse Inference – Gemma 4 text"
    app.description = (
        "Use full message history. Text only, thinking disabled, one GPU request at a time. "
        "See /v1/gemma/settings for the active defaults and limits."
    )
    schema = app.openapi()
    types = schema["components"]["schemas"]
    for key in ("ToolCall", "FunctionCall"):
        types.pop(key, None)
    msg = types["ChatMessage"]
    part = dict(
        type="object",
        required=["type", "text"],
        additionalProperties=False,
        properties=dict(type=dict(const="text"), text=dict(type="string")),
    )
    msg.update(
        required=["role", "content"],
        additionalProperties=False,
        properties=dict(
            role=dict(type="string", enum=["system", "user", "assistant"]),
            content=dict(anyOf=[dict(type="string"), dict(type="array", minItems=1, items=part)]),
        ),
    )
    types["StreamOptions"]["additionalProperties"] = False
    request = types["ChatCompletionRequest"]
    fields = request["properties"]
    request.update(
        additionalProperties=False,
        properties={k: v for k, v in fields.items() if k in ACCEPT},
        description=(
            "Optional system message, then alternating user and assistant turns ending with "
            "user. Give at most one completion limit. stream_options requires stream=true. "
            "Reuse a session ID only for the same conversation."
        ),
    )
    fields["model"]["enum"] = [model_id, None]
    fields["session_id"]["pattern"] = f"^{SESSION}$"
    fields["n"]["const"] = 1
    for key in ("max_tokens", "max_completion_tokens"):
        fields[key].update(minimum=1, maximum=config.context)
    fields["seed"].update(minimum=0, maximum=2**64 - 1)
    fields["temperature"].update(
        minimum=0, maximum=2, description="0 (greedy) or at least 0.000001"
    )
    fields["top_p"].update(minimum=1e-6, maximum=1)
    fields["top_k"].update(minimum=0, maximum=VOCAB)
    fields["chat_template_kwargs"].update(
        anyOf=[
            dict(type="null"),
            dict(
                type="object",
                additionalProperties=False,
                properties=dict(enable_thinking=dict(const=False)),
            ),
        ]
    )
    post = schema["paths"]["/v1/chat/completions"]["post"]
    post["responses"] = {
        "200": dict(
            description="One assistant reply or a stream ending in [DONE].",
            content={"application/json": {}, "text/event-stream": {}},
        ),
        "default": dict(description="Error object with message, type and optional code."),
    }


class RequestGuard:
    """Bound JSON including chunked uploads. Preserve the original disconnect channel."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") != "/v1/chat/completions"
        ):
            return await self.app(scope, receive, send)
        body = bytearray()
        try:
            headers = dict(scope["headers"])
            mime = headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower()
            if mime != b"application/json" or b"content-encoding" in headers:
                raise APIError(415, "Use uncompressed application/json", "invalid_request_error")
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                chunk = event.get("body", b"")
                if len(body) + len(chunk) > BODY_LIMIT:
                    raise APIError(
                        413, "Request exceeds 8 MiB", "invalid_request_error", "body_too_large"
                    )
                body.extend(chunk)
                if not event.get("more_body"):
                    break
            check_fields(body)
        except APIError as exc:
            return await JSONResponse(exc.body(), status_code=exc.status)(scope, receive, send)

        async def replay():
            if body:
                content = bytes(body)
                body.clear()
                return {"type": "http.request", "body": content, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
