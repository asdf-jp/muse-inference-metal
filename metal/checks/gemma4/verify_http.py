"""Exercise a real Gemma CLI process, the rc7 HTTP app and a local HTTP client."""

import argparse
import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import httpx
from muse_inference import Client
from optimizations.gemma4.prepare import path

ROUTE = "/v1/chat/completions"


def record(event, **data):
    print(json.dumps(dict(event=event, **data), ensure_ascii=False, allow_nan=False), flush=True)


def command(args, action):
    return [
        sys.executable,
        "-B",
        "gemma4.py",
        action,
        "--model",
        str(args.model),
        "--drafts",
        str(args.drafts),
        "--draft",
        args.draft,
        "--profile",
        args.profile,
    ]


SYSTEM = "あなたは駅員です。日本語で一文だけ答えて。"
ASK = ("海行きの切符を買いたいです。", "私はどこに行きたいんでしたっけ？")
CLI_SAMPLE = dict(seed=18829, temperature=0.73, top_k=37, top_p=0.92, max_tokens=64)


def interactive(args):
    """Complete and stop the CLI before launching the server on the same device."""
    cmd = command(args, "chat") + ["--system", SYSTEM, "--context", "512"]
    for key, value in CLI_SAMPLE.items():
        cmd.extend(["--" + key.replace("_", "-"), str(value)])
    lines = [ASK[0], "潮 " * 700, ASK[1], "/reset", ASK[0], "/quit", "never sent"]
    proc = subprocess.run(
        cmd,
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        cwd=Path(__file__).resolve().parents[2],
        timeout=180,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1000:])
    config, *turns = [json.loads(line) for line in proc.stderr.splitlines() if line.startswith("{")]
    assert config["settings"]["profile"] == args.profile
    assert config["settings"]["draft"]["kind"] == args.draft
    assert "Use /reset" in proc.stderr and len(turns) == 3
    assert turns[0] == turns[2] and not turns[0]["cached"] and turns[1]["cached"] > 0
    return proc.stdout, turns


def compare_interactive(client, model, cli):
    output, rows = cli
    replies = []
    for idx, question in enumerate([*ASK, ASK[0]]):
        if idx == 2:
            client.post("/v1/sessions/terminal/reset").raise_for_status()
        if idx != 1:
            messages = [dict(role="system", content=SYSTEM)]
        messages.append(user(question))
        data = post(
            client, dict(model=model, messages=messages, session_id="terminal", **CLI_SAMPLE)
        )
        (choice,) = data["choices"]
        messages.append(choice["message"])
        replies.append(choice["message"]["content"])
        assert rows[idx] == dict(
            seed=CLI_SAMPLE["seed"],
            prompt=data["usage"]["prompt_tokens"],
            generated=data["usage"]["completion_tokens"],
            cached=cached(data),
            finish_reason=choice["finish_reason"],
        )
    first, second, again = replies
    assert first == again
    assert output == f"you> {first}\nyou> you> {second}\nyou> you> {again}\nyou> "
    assert client.delete("/v1/sessions/terminal").raise_for_status().json()["closed"]
    record("interactive", matched=True, turns=rows, overflow=True, reset=True)
    script = Path(__file__).resolve().parents[2] / "examples/text_chat.py"
    prompt = "Explain the colour of the sky in two sentences."
    example = subprocess.run(
        [sys.executable, "-B", script, "--port", str(client.base_url.port), prompt],
        text=True,
        capture_output=True,
        timeout=120,
        check=True,
    )
    assert example.stdout.strip() and model in example.stderr
    record("common_client", model=model, characters=len(example.stdout.strip()))


@contextmanager
def live(args):
    cmd = command(args, "serve") + ["--port", "0", "--queue", "1", "--keep", "2"]
    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        bufsize=0,
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
    )
    port = None
    try:

        def read():
            if not select.select([proc.stdout], [], [], 180)[0]:
                raise TimeoutError("Gemma launch timed out")
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Gemma launch failed")
            return json.loads(line)

        listener = read()
        assert listener["listening"] == "127.0.0.1"
        port = listener["port"]
        assert port >= 1024
        start_info = read()
        assert start_info["settings"]["profile"] == args.profile
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=100
        ) as client:
            assert client.get("/health").raise_for_status().json() == {"status": "ok"}
            (card,) = client.get("/v1/models").raise_for_status().json()["data"]
            assert card["context_length"] == 262144 and card["id"] == start_info["model"]
            schema = client.get("/openapi.json").raise_for_status().json()
            fields = schema["components"]["schemas"]["ChatCompletionRequest"]["properties"]
            assert card["id"] in fields["model"]["enum"]
            assert "tools" not in fields and "stop" not in fields and "top_k" in fields
            settings = client.get("/v1/gemma/settings").raise_for_status().json()
            assert settings == start_info and settings["gpu_batch"] == 1
            assert settings["settings"]["draft"]["kind"] == args.draft
            record("ready", seconds=time.monotonic() - start, port=port, **start_info)
            yield client, card["id"], proc
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        if port:
            with socket.socket() as test:
                test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                test.bind(("127.0.0.1", port))
        record("stopped", code=proc.returncode)
        if proc.returncode not in (0, 130, -signal.SIGINT):
            raise RuntimeError("Gemma exited unexpectedly")


def user(text):
    return dict(role="user", content=text)


def cached(result):
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def post(client, body, *, retry=False):
    until = time.monotonic() + 10
    while True:
        res = client.post(ROUTE, json=body)
        if not retry or res.status_code != 409 or time.monotonic() > until:
            break
        time.sleep(0.05)
    result = res.raise_for_status().json()
    assert result["object"] == "chat.completion" and result["model"] == body["model"]
    usage = result["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert 0 <= cached(result) <= usage["prompt_tokens"]
    return result


def lines(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    for line in response.iter_lines():
        if line and not line.startswith(":"):
            assert line.startswith("data: ")
            yield line[6:]


def stream(client, body, **label):
    start = time.monotonic()
    ids = set()
    result = []
    finish = usage = first = None
    with client.stream(
        "POST", ROUTE, json=dict(body, stream=True, stream_options={"include_usage": True})
    ) as response:
        response.raise_for_status()
        for line in lines(response):
            if line == "[DONE]":
                break
            chunk = json.loads(line)
            assert chunk["object"] == "chat.completion.chunk" and chunk["model"] == body["model"]
            ids.add(chunk["id"])
            if not chunk["choices"]:
                usage = chunk["usage"]
                continue
            (choice,) = chunk["choices"]
            if "content" in choice["delta"]:
                piece = choice["delta"]["content"]
                if piece.strip() and first is None:
                    first = time.monotonic() - start
                result.append(piece)
            if "finish_reason" in choice:
                assert finish is None
                finish = choice["finish_reason"]
        else:
            raise RuntimeError("Missing SSE terminator")
    assert len(ids) == 1 and finish and usage and first
    text = "".join(result)
    record(
        "stream",
        first=first,
        wall=time.monotonic() - start,
        finish=finish,
        usage=usage,
        visible_sha256=hashlib.sha256(text.encode()).hexdigest(),
        **label,
    )
    return text, finish, usage


def sampling(client, basic):
    question = [user("In one paragraph, describe the smell of a bakery before sunrise.")]
    greedy = dict(basic, temperature=0, messages=question, max_tokens=24, seed=0)
    answer = post(client, greedy)
    assert answer["usage"]["completion_tokens"] > 1
    assert answer["choices"] == post(client, dict(greedy, seed=2**64 - 1))["choices"]
    filtered = dict(greedy, temperature=0.7, top_k=32, top_p=0.89, seed=2**64 - 1)
    reply = post(client, filtered)
    (choice,) = reply["choices"]
    assert stream(client, filtered, case="filtered") == (
        choice["message"]["content"],
        choice["finish_reason"],
        reply["usage"],
    )
    record("sampling", greedy=True, max_seed=True, top_k=32, top_p=0.89)


def conversation(client, basic):
    virgin = post(client, basic)
    native = Client(
        base_url=str(client.base_url).rstrip("/") + "/v1", model=basic["model"], timings=True
    )
    got = native.chat(**basic)
    assert got["choices"] == virgin["choices"] and got["usage"] == virgin["usage"]
    assert all(got["timings"][field] > 0 for field in ("ttft_ms", "decode_tok_s", "prefill_tok_s"))
    record("muse_client", timings=got["timings"])
    (choice,) = virgin["choices"]
    assert cached(virgin) == 0 and choice["finish_reason"] == "stop"
    answer = choice["message"]
    assert answer["role"] == "assistant"
    assert stream(client, basic) == (answer["content"], choice["finish_reason"], virgin["usage"])
    one = dict(basic, session_id="A")
    two = dict(basic, session_id="B")
    parent = post(client, one)
    assert parent["choices"] == virgin["choices"] and cached(parent) == 0
    assert cached(post(client, two)) == 0 and cached(post(client, basic)) == 0
    repeat = post(client, one)
    assert cached(repeat) == repeat["usage"]["prompt_tokens"]
    assert parent["choices"] == repeat["choices"] == post(client, one)["choices"]
    prompt = [*basic["messages"], answer]
    fork = post(client, dict(one, messages=[*prompt, user("さっきの話を一言で。")]))
    branch = post(client, dict(one, messages=[*prompt, user("もう一つの案は？")]))
    assert 0 < cached(fork) == cached(branch) < cached(repeat)
    edited = post(client, dict(one, messages=[user("緑茶の香りを一言だけ。")]))
    assert cached(edited) == 0
    changed = post(
        client,
        dict(
            one,
            messages=[
                user("緑茶の香りを一言だけ。"),
                edited["choices"][0]["message"],
                user("続けて。"),
            ],
        ),
    )
    assert cached(changed) > 0
    reset = client.post("/v1/sessions/A/reset").raise_for_status().json()
    assert reset["reset"] and cached(post(client, one)) == 0
    assert cached(post(client, two)) == cached(repeat)
    assert client.delete("/v1/sessions/A").raise_for_status().json()["closed"]
    assert cached(post(client, one)) == 0
    third = post(client, dict(one, session_id="C"))
    assert cached(third) == cached(post(client, two)) == 0
    record(
        "reuse",
        parent=cached(repeat),
        continuation=cached(fork),
        branch=cached(branch),
        edited=cached(edited),
        reset=True,
        evicted=True,
    )


def long_chat(client, model_id, model, lengths):
    """Compare the first two live turns to replays using the non-stream route."""
    from transformers import AutoTokenizer

    from .examples import SCENES, follow, opening

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)

    def render(messages):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    scene = SCENES[0]
    for length in lengths:
        name = f"ja-0-{length}"
        history = opening(render, scene, length * 1024)
        for i in range(2):
            prompt = len(render(history))
            request = dict(
                model=model_id,
                messages=history,
                session_id=name,
                temperature=0.8,
                top_p=0.95,
                top_k=0,
                max_tokens=2048,
                seed=382271 + length + i,
            )
            text, finish, counts = stream(client, request, case=name, turn=i, seed=request["seed"])
            assert counts["prompt_tokens"] == prompt
            assert (counts["prompt_tokens_details"]["cached_tokens"] > 0) == bool(i)
            start = time.monotonic()
            reply = post(client, request)
            (choice,) = reply["choices"]
            assert cached(reply) == prompt
            assert choice["message"]["content"] == text and choice["finish_reason"] == finish
            assert reply["usage"]["completion_tokens"] == counts["completion_tokens"]
            record("replay", case=name, turn=i, cached=prompt, wall=time.monotonic() - start)
            if not i:
                history = follow(history, text, scene.requests[1])
        assert client.delete(f"/v1/sessions/{name}").raise_for_status().json()["closed"]


def rejection(client, basic):
    results = []
    for bad, code in (
        (dict(model="different"), 404),
        (dict(max_completion_tokens=10), 400),
        (dict(tools=[]), 400),
        (dict(top_p=0), 400),
        (dict(temperature=1.5, stream=True, max_tokens=262144), 400),
        (dict(max_tokens=262144), 400),
        (dict(messages=[user("字 " * 270000)]), 400),
        (dict(messages=[user(" " * (8 << 20))]), 413),
    ):
        res = client.post(ROUTE, json=dict(basic, **bad))
        assert res.status_code == code, (code, res.status_code)
        results.append(res.json()["error"]["code"])
    limited = dict(basic, temperature=0, top_p=1, top_k=0)
    del limited["max_tokens"]
    output = post(client, dict(limited, max_completion_tokens=1))
    assert output["choices"][0]["finish_reason"] == "length"
    assert output["usage"]["completion_tokens"] == 1
    record("errors", codes=results, one_id=True)


def fill_queue(client, pool, basic):
    """Race two distinct sessions for the one waiting slot behind a long stream."""
    contenders = {
        pool.submit(client.post, ROUTE, json=dict(basic, session_id=f"waiting-{i}"))
        for i in range(2)
    }
    done, pending = wait(contenders, timeout=10, return_when=FIRST_COMPLETED)
    assert len(done) == len(pending) == 1, "Expected one queued request and one rejection"
    response = done.pop().result()
    assert response.status_code == 429 and response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == "queue_full"
    return pending.pop(), response


def cancel(client, basic):
    """Disconnect in prefill, in decode and while another request is queued."""
    first = dict(basic, session_id="stop")
    initial = post(client, first)
    old = post(client, first)
    assert cached(initial) == 0 and cached(old) > 0
    history = [*first["messages"], initial["choices"][0]["message"]]
    long = dict(
        first,
        messages=[
            *history,
            user("控えの資料。" + "緑の柵と標識。\n" * 5000 + "資料の色だけ答えて。"),
        ],
    )

    abandoned = dict(basic, session_id="abandoned")
    with ThreadPoolExecutor(2) as pool:
        with client.stream("POST", ROUTE, json=dict(long, stream=True)) as res:
            res.raise_for_status()
            events = lines(res)
            role = json.loads(next(events))
            assert role["choices"][0]["delta"]["role"] == "assistant"
            assert client.post(ROUTE, json=first).status_code == 409
            # Leave while queued, before reply() or the SSE headers can run.
            try:
                client.post(ROUTE, json=abandoned, timeout=httpx.Timeout(5, read=0.3))
            except httpx.ReadTimeout:
                pass
            else:
                raise RuntimeError("Expected a queued disconnect")
            assert client.get("/health").status_code == 200
            queued, busy = fill_queue(client, pool, basic)
            record(
                "capacity",
                status=busy.status_code,
                retry=busy.headers.get("Retry-After"),
                closed=res.is_closed,
                queued=not queued.done(),
            )
            assert not queued.done() and client.get("/health").status_code == 200
        events.close()
        cancel_time = time.monotonic()
        admitted = queued.result(timeout=10).raise_for_status().json()
        assert admitted["choices"] == initial["choices"] and cached(admitted) == 0
    latency = time.monotonic() - cancel_time
    try:
        client.post(ROUTE, json=long, timeout=httpx.Timeout(5, read=0.3))
    except httpx.ReadTimeout:
        pass
    else:
        raise RuntimeError("Expected an early nonstream disconnect")
    again = post(client, first, retry=True)
    assert again["choices"] == old["choices"] and cached(again) == cached(old)
    question = user("商店街を訪れる五人の物語を千字で書いてください。")
    with client.stream(
        "POST", ROUTE, json=dict(first, messages=[*history, question], stream=True, max_tokens=2048)
    ) as res:
        res.raise_for_status()
        for line in lines(res):
            if "content" in json.loads(line)["choices"][0]["delta"]:
                break
        else:
            raise RuntimeError("No content before cancellation")
    again = post(client, first, retry=True)
    assert again["choices"] == old["choices"] and cached(again) == cached(old)
    fresh = post(client, abandoned)
    assert cached(fresh) == 0 and fresh["choices"] == initial["choices"]
    record("cancel", retry=True, queued_disconnect=True, next_wall=latency, busy=409, full=429)


def active_shutdown(client, basic, proc):
    """Stop the CLI during prefill, with a second connection waiting."""
    long = dict(
        basic,
        session_id="drain",
        messages=[user("窓越しの水面。\n" * 5000 + "何が見えますか？")],
        stream=True,
    )
    with ThreadPoolExecutor(2) as pool, client.stream("POST", ROUTE, json=long) as stream:
        stream.raise_for_status()
        events = lines(stream)
        assert json.loads(next(events))["choices"][0]["delta"]["role"] == "assistant"
        waiting, _ = fill_queue(client, pool, basic)
        start = time.monotonic()
        proc.send_signal(signal.SIGINT)
        error = json.loads(next(events))["error"]
        assert error["code"] == "unavailable" and next(events) == "[DONE]"
        rejected = waiting.result(timeout=10)
        assert rejected.status_code == 503 and rejected.json()["error"]["code"] == "unavailable"
        proc.wait(timeout=15)
        record("shutdown", active=error["code"], waiting=503, seconds=time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=path, required=True)
    parser.add_argument("--drafts", type=path, required=True)
    parser.add_argument("--profile", choices=("standard", "turbo"), default="standard")
    parser.add_argument("--draft", choices=("japanese", "full"), default="japanese")
    parser.add_argument(
        "--openai-python", type=path, help="Optional Python in a separate OpenAI SDK environment"
    )
    parser.add_argument(
        "--dialogue-k",
        type=int,
        nargs="+",
        choices=(8, 16, 32),
        help="Also check long SSE conversations and exact replays in Ki tokens",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Check interactive chat, overflow and reset against the live server",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    cli = interactive(args) if args.cli else None
    with live(args) as (client, model, proc):
        if cli:
            compare_interactive(client, model, cli)
        basic = dict(
            model=model,
            messages=[user("雨上がりの朝の短い挨拶を一つだけ、せりふだけで。")],
            seed=93211,
            temperature=0.8,
            top_p=0.95,
            top_k=0,
            max_tokens=512,
        )
        rejection(client, basic)
        sampling(client, basic)
        conversation(client, basic)
        cancel(client, basic)
        if args.openai_python:
            # Localhost only. The SDK should never need credentials.
            env = {
                name: value for name, value in os.environ.items() if not name.startswith("OPENAI_")
            }
            subprocess.run(
                [
                    args.openai_python,
                    "-B",
                    Path(__file__).with_name("sdk.py"),
                    str(client.base_url.port),
                    model,
                ],
                check=True,
                timeout=150,
                env=env,
            )
        if args.dialogue_k:
            long_chat(client, model, args.model, args.dialogue_k)
        active_shutdown(client, basic, proc)


if __name__ == "__main__":
    main()
