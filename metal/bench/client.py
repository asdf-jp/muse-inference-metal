"""Synchronized loopback SSE requests. Keep local IDs, release only summary hashes."""
import asyncio
from contextlib import AsyncExitStack
import datetime
import json
from time import monotonic as clock
import httpx

from .fixtures import SAMPLING, encode, sha


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def record(path, data):
    with path.open("ab") as f:
        f.write(encode(data) + b"\n")


async def stream(client, meta, body, gate, delay=0):
    result = dict(meta)
    reasoning, text, tools, chunks = [], [], [], []
    done = False
    usage = finish = None
    await gate.wait()
    if delay:
        await asyncio.sleep(delay)
    start = clock()
    result["start"] = start
    try:
        async with client.stream("POST", "/chat/completions", content=body,
                                 headers={"Content-Type": "application/json"}) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = line[5:].strip()
                if event == "[DONE]":
                    done = True
                    break
                obj = json.loads(event)
                if obj.get("error"):
                    raise ValueError(str(obj["error"])[:300])
                usage = obj.get("usage") or usage
                for choice in obj.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    reason = delta.get("reasoning_content") or ""
                    tool = delta.get("tool_calls") or []
                    if piece or reason or tool:
                        chunks.append(round((clock() - start) * 1e6))
                        if piece:
                            result.setdefault("first_answer_us", chunks[-1])
                        if reason:
                            result.setdefault("first_reason_us", chunks[-1])
                        if tool:
                            result.setdefault("first_tool_us", chunks[-1])
                        tools.extend(tool)
                        reasoning.append(reason)
                        text.append(piece)
        result["end"] = clock()
        if not done or not usage or not finish or (not chunks and meta["limit"] > 1):
            raise ValueError("Incomplete stream")
        if meta.get("required"):
            visible = "".join(text).strip()
            result["words_ok"] = all(x in visible for x in meta["required"])
            result["question_ok"] = visible.endswith("？")
        result.update(usage=usage, chunks=chunks, finish=finish, text_sha=sha("".join(text)),
                      reason_sha=sha("".join(reasoning)), tool_sha=sha(encode(tools)),
                      text_chars=sum(map(len, text)), reason_chars=sum(map(len, reasoning)))
        if "expected_call" in meta:
            from .low import inspect_calls
            result["tool_sha"], result["correct_call"] = inspect_calls(tools, meta["expected_call"])
    except Exception as exc:
        result.update(end=clock(), error=repr(exc)[:500])
    return result


def validate(row, wire):
    u = row["usage"]
    n = u["prompt_tokens"]
    new = wire["prefilled_prompt_tokens"]
    hits = wire["reused_prompt_tokens"]
    out = u["completion_tokens"]
    # Only archive.py provides the xhigh sampler sweep. Keep ordinary
    # benchmark expectations independent of the response being checked.
    archived = "archive_trial" in row
    sampling = row["archive_sampling"] if archived else SAMPLING
    if archived and sampling.get("reasoning_effort") != "xhigh":
        raise ValueError("Invalid archived reasoning setting")
    checks = {
        "input": n == wire["prompt_tokens"] == new + hits and (not row["n"] or n == row["n"]),
        "cache": u["prompt_tokens_details"]["cached_tokens"] == hits,
        "generated": out == wire["completion_tokens"] == len(wire["ids"]),
        "limit": wire["max_new_tokens"] == row["limit"] and 0 < out <= row["limit"],
        "length": row["natural"] or (out == row["limit"] and row["finish"] == "length"),
        "strength": wire["strength"] == (["512"] if archived else ["8"]),
        "sampling": all(wire[k] == sampling[k] for k in ("temperature", "top_p", "top_k")),
        "protocol": row["session"] == wire["session_id"] and wire["seed"] == row["seed"]
                    and bool(wire["ignore_eos"]) == (not row["natural"]),
        "complete": not wire["cancelled"] and not wire["code"],
        "clock": row["start"] <= wire["submitted"] <= wire["done"] <= row["end"],
    }
    if not all(checks.values()):
        raise ValueError((row["seed"], [k for k, ok in checks.items() if not ok]))


async def issue(base, folder, groups):
    offset = 0
    async with AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(httpx.AsyncClient(
            base_url=base, trust_env=False, timeout=httpx.Timeout(16000, connect=15, write=180, pool=15),
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=None)))
            for _ in range(max(len(records) for label, records in groups))]
        for label, items in groups:
            c = len(items)
            for response in await asyncio.gather(*(cli.get("/models") for cli in clients[:c])):
                response.raise_for_status()
            gate = asyncio.Event()
            jobs = [asyncio.create_task(stream(client, *item, gate,
                                               item[0].get("archive_delay_ms", 0)/1000 if c > 1 else 0))
                    for client, item in zip(clients[:c], items, strict=True)]
            await asyncio.sleep(0)
            print(utc(), folder.name, label, c, "start", flush=True)
            start = clock()
            gate.set()
            rows = await asyncio.gather(*jobs)
            end = clock()
            group = dict(label=label, c=c, start=start, end=end, wall_s=end-start,
                         utc=utc(), requests=rows)
            record(folder / "groups.jsonl", group)
            errors = [r["error"] for r in rows if "error" in r]
            if errors:
                raise RuntimeError(errors)
            wire = [json.loads(x) for x in (folder / "wire.jsonl").read_text().splitlines()[offset:]]
            by_seed = {w["seed"]: w for w in wire}
            if len(wire) != c or len(by_seed) != c:
                raise ValueError("Lost or duplicate worker completion")
            for row in rows:
                validate(row, by_seed[row["seed"]])
            offset += c
            counts = [e["reused_prompt_tokens"] for e in wire]
            print(utc(), folder.name, label, round(end-start, 3), "seconds",
                  "cached", min(counts), max(counts), flush=True)

