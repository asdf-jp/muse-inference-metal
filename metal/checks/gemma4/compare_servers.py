"""One active, already started loopback server. Use a fresh process for each run."""

import argparse
import hashlib
import http.client
import json
import struct
from pathlib import Path
from time import perf_counter

from .examples import EXTRA, SCENES, follow, opening, user

# Client engine key -> (runtime, chart label). Keep the original three inputs
# together and restrict the additional comparisons to the standard IT task.
SAME_WEIGHTS = {
    "mlx-lm": ("MLX-LM", "MLX-LM"),
    "omlx": ("oMLX", "oMLX text · 24 GB"),
    "omlx-text": ("oMLX", "oMLX text · 48 GB"),
    "omlx-vlm": ("oMLX", "oMLX auto (VLM)"),
    "omlx-assistant": ("oMLX", "oMLX + Assistant"),
    "omlx-dflash": ("oMLX", "oMLX + DFlash"),
    "omlx-dflash2": ("oMLX", "oMLX + DFlash-2"),
    "tensorfold": ("TensorFold", "TensorFold"),
    "dflash": ("TensorFold", "TensorFold + DFlash"),
    "mlxcel": ("mlxcel", "mlxcel"),
    "basalt": ("Basalt", "Basalt"),
    "mlx-vlm": ("MLX-VLM", "MLX-VLM"),
    "mlx-vlm-mtp": ("MLX-VLM", "MLX-VLM + Assistant"),
    "mlx-vlm-block": ("MLX-VLM", "MLX-VLM + MTP block"),
    "standard": ("Muse", "Muse Standard"),
    "turbo": ("Muse", "Muse Turbo"),
}
IT_ONLY = {
    "mlx-lm-a8": ("MLX-LM", "MLX-LM · A8, step 4K"),
    "omlx-assistant2": ("oMLX", "oMLX Assistant · block 2"),
    "omlx-assistant3": ("oMLX", "oMLX Assistant · block 3"),
    "tensorfold-direct": ("TensorFold", "TensorFold · direct"),
    "mlx-vlm-a8": ("MLX-VLM", "MLX-VLM · A8, step 4K"),
    "mlx-vlm-mtp3": ("MLX-VLM", "MLX-VLM + Assistant (3)"),
    "mlxcel-kv8": ("mlxcel", "mlxcel · INT8 KV"),
    "basalt-row": ("Basalt", "Basalt · shared KV"),
    "basalt-none": ("Basalt", "Basalt · direct"),
    "basalt-pv": ("Basalt", "Basalt · PV 3.2 bpw"),
    "basalt-pv-row": ("Basalt", "Basalt PV · row"),
    "basalt-pv-q3": ("Basalt", "Basalt PV · Q3"),
    "basalt-pv-q3-row": ("Basalt", "Basalt PV · Q3, row"),
    "basalt-pv-none": ("Basalt", "Basalt PV · direct"),
    "basalt-pv-q3-none": ("Basalt", "Basalt PV · Q3, direct"),
    "basalt-pv-row-none": ("Basalt", "Basalt PV · row, direct"),
    "basalt-pv-q3-row-none": ("Basalt", "Basalt PV · Q3, row, direct"),
    "llama-q4": ("llama.cpp", "llama.cpp · Q4_0"),
    "llama-q4-4096": ("llama.cpp", "llama.cpp Q4_0 · batch 4K"),
    "llama-q4-8192": ("llama.cpp", "llama.cpp Q4_0 · batch 8K"),
    "llama-q4-kv8": ("llama.cpp", "llama.cpp · Q4_0 · KV8"),
    "llama-q4-mtp": ("llama.cpp", "llama.cpp · F16 MTP 3"),
    "llama-q4-mtpq8": ("llama.cpp", "llama.cpp · Q8 MTP 3"),
    "llama-q4-mtpq8-1": ("llama.cpp", "llama.cpp · Q8 MTP 1"),
    "llama-q4-mtp1-prob": ("llama.cpp", "llama.cpp · F16 prob 1"),
    "llama-q4-mtpq8-2-prob": ("llama.cpp", "llama.cpp · Q8 prob 2"),
    "llama-q4-mtpq8-1-4096-prob": ("llama.cpp", "llama.cpp · Q8 prob 1 · 4K"),
    "llama-q4-mtpq8-2-8192-prob": ("llama.cpp", "llama.cpp · Q8 prob 2 · 8K"),
}
ENGINES = (*SAME_WEIGHTS, *IT_ONLY)


# Exact substrings in the six synthetic scenes, in examples.py order.
# Spelling variants, negation and who a word refers to require actual reading.
TERMS = (
    ("俺", "薄紫", ("風車",)),
    ("私", "桐", ("巻き貝", "巻貝")),
    ("僕", "若草", ("三番", "3番", "３番")),
    ("あたし", "金色", ("上手",)),
    ("わし", "朱色", ("麻布",)),
    ("わたし", "空色", ("沢",)),
)


def markers(role, turn, text):
    if role < 0:
        return {}
    pronoun, changed, kept = TERMS[role]
    return dict(
        pronoun=int(pronoun in text),
        changed=int(turn == 4 and changed in text),
        retained=int(turn == 4 and any(word in text for word in kept)),
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def request(engine, model, messages, seed, maximum):
    body = dict(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=maximum,
        seed=seed,
        top_k=0,
        top_p=0.95,
        temperature=0.8,
    )
    if engine in ("standard", "turbo"):
        body["session_id"] = "comparison"
    if engine.startswith(("mlx-lm", "omlx", "mlxcel", "llama")):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if engine.startswith("omlx"):
        body.update(presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, min_p=0.0)
    if engine.startswith("mlxcel"):
        body["chat_template_kwargs"]["preserve_thinking"] = False
        body.update(min_p=0.0, repeat_penalty=1.0)
    if engine.startswith(("mlx-vlm", "basalt")):
        body.update(enable_thinking=False, min_p=0.0)
    if engine.startswith("basalt"):
        body.update(dynamic_temperature=False, repetition_penalty=1.0)
    if engine.startswith("llama"):
        body.update(min_p=0.0, repeat_penalty=1.0, cache_prompt=True)
    return body


def read_stream(reply, start, clock=perf_counter):
    pieces, times = [], []
    first = stop = usage = timings = None
    for raw in reply:
        elapsed = clock() - start
        if raw.startswith(b":") or not raw.strip():
            continue
        if not raw.startswith(b"data:"):
            raise ValueError("Unexpected SSE field")
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            break
        msg = json.loads(payload)
        if msg.get("error"):
            raise ValueError(msg["error"])
        usage = msg.get("usage") or usage
        if msg.get("timings"):
            timings = msg["timings"]
        for choice in msg.get("choices") or []:
            if choice.get("index", 0):
                raise ValueError("Unexpected second choice")
            delta = choice.get("delta", {})
            if delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                raise ValueError("Expected text with thinking off and no tools")
            piece = delta.get("content")
            if piece:
                if first is None and piece.strip():
                    first = len(pieces)
                pieces.append(piece)
                times.append(elapsed)
            stop = choice.get("finish_reason") or stop
    else:
        raise ValueError("Incomplete event stream")
    if first is None or stop not in ("stop", "length") or not usage:
        raise ValueError(f"Incomplete chat reply ({len(pieces)} pieces, {stop}, {usage})")
    return "".join(pieces), "".join(pieces[: first + 1]), dict(
        timings=timings,
        body_s=times[first],
        wall_s=elapsed,
        pieces=len(pieces),
        last_s=times[-1],
        stop=stop,
        usage=usage,
    )


def send(port, payload):
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        start = perf_counter()
        client.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(1200)!r}")
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("Expected an SSE reply")
        return read_stream(response, start)
    finally:
        client.close()


def render(tok, messages):
    return tok.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
    )


def measure(args, tok, messages, seed, maximum, role, turn):
    ids = render(tok, messages)
    payload = request(args.engine, args.model_id, messages, seed, maximum)
    answer, prefix, stats = send(args.port, payload)
    visible = tok.encode(answer, add_special_tokens=False)
    initial = tok.encode(prefix, add_special_tokens=False)
    timers = stats.pop("timings")
    usage = stats.pop("usage")
    row = dict(
        engine=args.engine,
        target=args.target,
        k=args.length,
        offset=args.offset,
        role=role,
        turn=turn,
        seed=seed,
        prompt=len(ids),
        prompt_sha=digest(struct.pack(f"<{len(ids)}I", *ids)),
        sent_sha=digest(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()),
        server_prompt=usage["prompt_tokens"],
        server_output=usage["completion_tokens"],
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        visible=len(visible),
        initial=len(initial),
        characters=len(answer),
        output_sha=digest(answer.encode()),
        **markers(role, turn, answer),
        **stats,
    )
    if args.show:
        row.update(answer=answer, prefix=prefix, usage=usage, timings=timers)
    emit(event="turn" if role >= 0 else "warmup", **row)
    return answer


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local tokenizer and template")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--target", choices=("IT", "oQ4e"), required=True)
    parser.add_argument("--length", type=int, choices=(2, 16, 32), required=True)
    parser.add_argument("--offset", type=int, choices=(0, 12345), default=0)
    parser.add_argument("--roles", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--turns", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--show", action="store_true", help="Also record synthetic replies and raw usage")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Select a loopback port")
    if args.engine in IT_ONLY and (args.target != "IT" or args.length != 32):
        parser.error("This configuration is only defined for the IT 32K comparison")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    measure(args, tok, [user("2と3の和を一文で答えて。")], 7, 32, -1, 0)
    for idx, scene in enumerate((SCENES + EXTRA)[: args.roles]):
        messages = opening(lambda msgs: render(tok, msgs), scene, args.length * 1024)
        seed = 382271 + idx * 35 + args.length + args.offset
        for i, question in enumerate(scene.requests[: args.turns]):
            if i:
                messages = follow(messages, answer, question)
            answer = measure(args, tok, messages, seed + i, 2048, idx, i)


if __name__ == "__main__":
    main()
