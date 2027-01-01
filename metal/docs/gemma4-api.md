# Gemma text chat API

[Setup](gemma4.md) · [日本語](gemma4-ja.md#api-から使う) · [Runtime](gemma4-runtime.md) · [Verification](gemma4-checks.md)

From `metal/`, activate the Gemma environment and start `python gemma4.py serve`. The default address is `http://127.0.0.1:18762`. Use `--port 0` to choose a free port and read the first JSON line on stdout. Wait for `/health` before sending chat. Keep the service on a trusted local machine. The loopback address has no authentication, access control between clients or TLS.

| Route | Meaning |
|---|---|
| `GET /openapi.json` | Request schema for the supported Gemma text subset. |
| `GET /health` | `{"status":"ok"}` after initialization. A stopped or unhealthy worker cannot take jobs. |
| `GET /v1/models` | One model ID and the active context limit. |
| `GET /v1/gemma/settings` | Fork extension. Get the loaded profile, draft kind, hash, teacher, tree, defaults, limits and binary hashes. No paths or messages. |
| `POST /v1/chat/completions` | JSON response or Server-Sent Events (SSE). |
| `POST /v1/sessions/{id}/reset` | Drop all saved prefixes for the named session. |
| `DELETE /v1/sessions/{id}` | Close that session. Its ID may subsequently be reused. |

## Example with curl

The following two requests use the same synthetic prompt and seed. The second can reuse the first request's saved prompt. The full target still samples every reply.

```sh
BASE=http://127.0.0.1:18762
curl -fsS "$BASE/v1/models"
curl -fsS "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b-it","messages":[{"role":"user","content":"夕暮れの海を一文で。"}],"session_id":"shore","seed":417,"max_tokens":64}'
curl -fsSN "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b-it","messages":[{"role":"user","content":"夕暮れの海を一文で。"}],"session_id":"shore","seed":417,"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
curl -fsS -X POST "$BASE/v1/sessions/shore/reset"
curl -fsS -X DELETE "$BASE/v1/sessions/shore"
```

## Example with the shared client

The locked wheel supplies `muse_inference.Client`. Run this in the Gemma environment. The client supports regular completions and optional timing headers.

```python
from muse_inference import Client

client = Client(base_url="http://127.0.0.1:18762/v1", model="gemma-4-31b-it", timings=True)
messages = [{"role": "user", "content": "山小屋の名前を一つ考えて。"}]
reply = client.chat(messages, seed=418, max_tokens=64, session_id="cabin")
print(reply["choices"][0]["message"]["content"], reply["usage"])
messages.append(reply["choices"][0]["message"])
messages.append({"role": "user", "content": "その名前を選んだ理由は？"})
again = client.chat(messages, seed=419, max_tokens=128, session_id="cabin")
print(again["choices"][0]["message"]["content"], again["timings"])
```

## Example with the OpenAI Python SDK

Use the [separate SDK environment](gemma4-checks.md#live-http-and-cache-checks) and its `.local/gemma4/client/bin/python`. This example uses the Chat Completions interface. The placeholder key is local. Keep the base URL on loopback.

```python
from openai import OpenAI

with OpenAI(api_key="local", base_url="http://127.0.0.1:18762/v1", max_retries=0) as api:
    model = api.models.list().data[0].id
    with api.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Name three coastal birds."}],
        seed=21,
        temperature=0.8,
        top_p=0.95,
        max_completion_tokens=128,
        extra_body={"top_k": 0, "session_id": "birds"},
        stream=True,
        stream_options={"include_usage": True},
    ) as stream:
        for chunk in stream:
            for choice in chunk.choices:
                print(choice.delta.content or "", end="", flush=True)
            if chunk.usage is not None:
                print("\n", chunk.usage)
```

## Accepted request fields

Use uncompressed UTF-8 `application/json` up to 8 MiB. Omitted sampling options and limits inherit the server's CLI defaults. An explicit completion limit may exceed the default when the request fits the context. The server always accounts for the template and complete history before starting SSE.

| Field | Accepted values |
|---|---|
| `model` | If provided, must match `/v1/models`. Standard IT uses `gemma-4-31b-it`. The mixed checkpoint uses `gemma-4-31b-it-oq4e`. |
| `messages` | Nonempty array. Optional first `system`, then alternating `user` and `assistant`, ending in `user`. Each object has exactly `role` and `content`. |
| `content` inside a message | String or an array of `{"type":"text","text":"..."}` parts joined without a separator. System and user messages must contain non-whitespace text. |
| `max_tokens` or `max_completion_tokens` | One positive integer. Default 2,048. Prompt IDs plus this reservation must fit `--context` (maximum 262,144). No truncation. |
| `temperature` | Zero selects greedy. Otherwise 0.000001 through 2. Default 0.8. |
| `top_p`, `top_k` | Nucleus mass from 0.000001 through 1 (default 0.95), integer candidate count from 0 through 262,144 (0 disables top-k, the default). |
| `seed` | Integer from 0 through 2⁶⁴−1. Each request gets fresh randomness unless a seed is supplied here or via `--seed`. |
| `n`, `stream`, `stream_options` | `n=1`. Use boolean `stream` (default false). With streaming, the only option is boolean `include_usage`. |
| `chat_template_kwargs` | Only `enable_thinking: false`. The Gemma template and its built-in stop IDs apply. |
| `session_id` | Optional ASCII identifier matching `[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}`. Give each conversation a separate ID. |

The body session ID takes precedence. The common server also recognizes `X-ExecuTorch-Session-ID`, `session_id` and `X-Session-Affinity` headers in that order. An ID selects reusable prompt states. It does not append messages or authorize access. Send **the entire history** on every request.

Only the fields above are supported. Unknown fields, tool calls, log probabilities, penalties, custom stop strings, reasoning controls, media and structured response constraints are rejected. Asking for JSON in prose is fine, with no schema enforcement. The adapter narrows rc7’s generated request schema at `/openapi.json`. Message order, combined length and other cross-field constraints are checked on submission.

## Responses, retries and limits

- SSE chunks can contain several token IDs. Adjacent byte fallback IDs are held until their text is stable. At an output cap the final text can contain Unicode replacement characters, just as in a non-streamed completion.
- The ordinary response has one `assistant` message, `finish_reason` (`stop` for a model stop ID or `length` for the cap) and `usage`. Counts are token IDs including template, stop and any hidden control tokens. `prompt_tokens_details.cached_tokens` counts the reused prefix. Reuse does not reduce `prompt_tokens`.
- SSE sends a role chunk, visible text deltas and a final finish reason. With `include_usage` the last JSON event has `choices: []` and usage. `data: [DONE]` ends the stream. Idle heartbeats are SSE comments. A generation failure after headers can produce an error event before `[DONE]`. Do not store a partial stream as a completed assistant reply.
- HTTP requests can arrive concurrently. One worker runs one conversation on the GPU. `--queue` permits 0–32 additional waiting jobs (default 4). `--keep` retains up to 0–32 named conversations (default 2), each with up to four saved prompts. Anonymous requests leave no retained conversation. `--cache-gib` (1–48, default 24) bounds retained target KV buffers, charging shared storage once. Model, scratch and in-flight memory are additional.
- The worker re-renders the complete template. It uses only exact, same-session token prefixes. Retry can reuse the complete open prompt while it is still saved. Continuations, edits and alternate replies use the longest matching stable checkpoint. Older states can be evicted. Identical seeds need the same input, settings, software and cache history for a meaningful comparison.
- Disconnecting cancels queued work or requests a stop at the next cooperative boundary. A submitted GPU command can finish first. An interrupted turn does not commit a partial snapshot. If inference already completed before the disconnect, its prompt may be cached. Retry with the last complete history. Reset or delete an idle session to force a fresh read. No persistent session database is used.
- A normal Ctrl-C asks the worker to stop before draining connections. Clients still waiting for inference receive 503. An interrupted stream can finish with an `unavailable` error event.
- Model and context checks happen before the first event. A non-2xx response contains `error.message` and `error.type`, usually with `error.code`. Use 400/422 for input problems, 404 for unknown model, 409 for a busy session, 413 for a large body and 415 for a media type error. On 429 the queue is full and `Retry-After: 1` is returned. Wait for a busy session to drain before retrying. Worker failures return a server error. A stream stalled by a slow reader can be cancelled after 30 seconds of blocked delivery.
