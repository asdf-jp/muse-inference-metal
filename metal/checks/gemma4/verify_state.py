"""Run real cache, mask, template, rollback and cancellation checks.

A maximum-context run is optional and reads the entire synthetic document.
All inference is serial. No personal logs, precomputed KV or network needed.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from optimizations.gemma4.chat import Config, Inference, Options, TextStream
from optimizations.gemma4.dialogue import prepare
from optimizations.gemma4.encoding import render_pair
from optimizations.gemma4.prepare import locate
from optimizations.gemma4.runtime import PROFILES, Sampling, TooLong, token_digest
from optimizations.gemma4.weights import LIMIT, VOCAB

from .compare import retrieval
from .examples import SCENES, follow, opening, user

SAMPLE = Sampling(0.8, 0.95, 0)


def record(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def reject(exc, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"{func.__name__} should raise {exc.__name__}")


def stream_tokens(rt):
    """The pinned decoder can replace an entire incomplete byte run."""
    backend = rt.tokenizer.backend_tokenizer
    for b in range(256):
        assert backend.id_to_token(238 + b) == f"<0x{b:02X}>"
    skip = {rt.start_channel, rt.end_channel, *rt.stop}
    ids = [i for i in range(VOCAB) if i not in skip]
    tail = [238 + b for b in "🍅猫".encode()[:-1]]
    ids.extend([*tail, rt.start_channel, 1001, rt.end_channel, 106])
    sent = []
    stream = TextStream(rt, sent.append)
    for start in range(0, len(ids), 11):
        stream.push(0, ids[start : start + 11])
    final = rt.text(ids)
    stream.finish(final)
    assert "".join(sent) == final
    assert final.endswith("\ufffd" * len(tail))
    record("stream", ids=len(ids), fallback_ids=256, chunks=len(sent))


def masked(rt, state, rows):
    """Keep a noncontiguous path fixed and replace every rejected sibling."""
    mx = rt.mx
    parents = [-1, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11][:rows]
    tokens = [2049 + i * 31 for i in range(rows)]
    path = [0, 2, 5] + ([9] if rows >= 10 else []) + ([13] if rows >= 14 else [])
    others = [token if j in path else token + 390 for j, token in enumerate(tokens)]

    def run(words):
        fork = state.fork()
        offset = fork.kv.offset
        reject(ValueError, rt.engine.tree, fork.kv, words, [-1, 1, *parents[2:]], rt.taps)
        assert fork.kv.offset == offset
        logits, hidden = rt.engine.tree(fork.kv, words, parents, rt.taps)
        assert logits.shape == (rows, VOCAB)
        assert mx.all(mx.isfinite(logits)).item() and mx.all(mx.isfinite(hidden)).item()
        reject(ValueError, fork.kv.select, [0, 1, 5])
        reject(ValueError, fork.kv.accept, 1)
        assert fork.kv.offset == offset + rows
        fork.kv.select(path)
        assert fork.kv.offset == offset + len(path)
        rt.draft.absorb([fork.draft], mx.take(hidden, mx.array(path), axis=0), [len(path)])
        fork.check()
        return fork, logits, hidden

    a, la, ha = run(tokens)
    b, lb, hb = run(others)
    # Rows outside the selected branch really must have been changed.
    assert not mx.array_equal(la[1], lb[1]).item()
    for x, y in ((la, lb), (ha, hb), (a.draft.hidden, b.draft.hidden)):
        indexes = mx.array(path if x.shape[0] == rows else [0])
        first = mx.take(x, indexes, axis=0)
        second = mx.take(y, indexes, axis=0)
        assert mx.array_equal(first.view(mx.uint16), second.view(mx.uint16)).item()
    count = rt.ext._check_same_kv(a.kv, b.kv)
    assert count > 0
    followup = [rt.draft.branches(f, 57, 6)[:2] for f in (a.draft, b.draft)]
    assert followup[0] == followup[1]
    state.check()
    record("mask", rows=rows, offset=state.kv.offset, selected=path, kv_elements=count)


def cancelled(rt, state):
    prompt = list(state.prompt)
    reject(TooLong, rt.prefill, prompt, LIMIT - len(prompt) + 1, state)
    reject(ValueError, rt.prefill, [*prompt[:-1], (prompt[-1] + 1) % VOCAB], 1, state)
    seen = []

    def fail_first(lane, block):
        seen.append(len(block))

    reject(
        InterruptedError,
        rt.generate,
        prompt,
        1,
        SAMPLE,
        prefix=state,
        notify=fail_first,
        cancel=lambda: True,
    )
    assert not seen
    reject(
        InterruptedError,
        rt.generate,
        prompt,
        1,
        SAMPLE,
        prefix=state,
        notify=fail_first,
        cancel=lambda: bool(seen),
    )
    assert seen == [1]
    seen.clear()

    def block_done(*unused):
        seen.append(True)

    # Cancel with a pending tree after sampling and before committing output.
    reject(
        InterruptedError,
        rt.generate,
        prompt,
        48,
        SAMPLE,
        seed=6711,
        prefix=state,
        cancel=lambda: len(seen) > 1,
        _trace=block_done,
    )
    assert len(seen) == 2
    polls = 0

    def cancel_read():
        nonlocal polls
        polls += 1
        return polls == 3

    reject(InterruptedError, rt.prefill, prompt + [40] * (rt.chunk + 1), 1, state, cancel_read)
    a = rt.generate(prompt, 48, SAMPLE, seed=6711, prefix=state)["lanes"][0]
    b = rt.generate(prompt, 48, SAMPLE, seed=6711, prefix=state)["lanes"][0]
    assert a["ids"] == b["ids"] and state.kv.offset == len(prompt)
    assert a["generated"] > 1
    state.check()
    record("retry", at=len(prompt), polls=polls, sha=a["output_sha"], ids=a["generated"])


def session(worker, length):
    rt = worker.rt
    prompts = opening(rt.render, SCENES[0], length)
    options = Options(128, 87)
    first = worker.reply(prompts, options, "case")
    saved = worker.saved["case"][0]
    assert saved.replay is not None
    stable = saved.kv.offset
    assert 0 < stable < first.prompt and not first.reused
    repeat = worker.reply(prompts, options, "case")
    assert first.stats.output_sha == repeat.stats.output_sha and first.content == repeat.content
    assert repeat.reused == first.prompt
    for tail in ("今日はどう？", "🪁é　<turn|>日本語", "\n二行\n 終了　", "質問<|channel>"):
        messages = follow(prompts, first.content, tail)
        slow, closed = prepare(rt, messages, 128)
        pair = render_pair(rt, messages, False, [saved])
        if pair is not None:
            assert pair[0] == slow
        assert tuple(closed[:stable]) == saved.prompt
    history = follow(prompts, first.content, SCENES[0].requests[1])
    calls = []
    cancelled = worker.saved
    reject(
        InterruptedError,
        worker.reply,
        history,
        options,
        "case",
        publish=calls.append,
        cancel=lambda: bool(calls),
    )
    assert worker.saved is cancelled and calls
    next_turn = worker.reply(history, options, "case")
    assert next_turn.reused == stable and next_turn.stats.prompt_sha == token_digest(
        rt.render(history)
    )
    branch = follow(prompts, first.content + "⋯", "これはいつのこと？")
    edited = worker.reply(branch, options, "case")
    assert edited.reused == stable and edited.stats.prompt_sha == token_digest(rt.render(branch))
    again = worker.reply(history, options, "case")
    assert again.reused == next_turn.prompt
    assert again.stats.output_sha == next_turn.stats.output_sha
    # A large addition crosses multiple complete prefill blocks. Forking
    # this branch must leave the previous short reply reproducible.
    extra = follow(
        prompts,
        first.content,
        "記録を追加します。\n" + "小雨。中庭で鍵を返却。\n" * 421 + "天気は？",
    )
    appended = worker.reply(extra, Options(48, 89), "case")
    assert appended.reused == stable and appended.prompt - stable > rt.chunk
    assert appended.stats.prompt_sha == token_digest(rt.render(extra))
    after = worker.reply(history, options, "case")
    assert after.reused == next_turn.prompt and after.stats.output_sha == next_turn.stats.output_sha
    other = worker.reply([user("試験です。こんにちは。")], Options(12, 37), "other")
    assert not other.reused
    worker.clear("other")
    assert set(worker.saved) == {"case"}
    caches = [y.kv for x in worker.saved["case"] for y in (x, x.replay) if y is not None]
    size = rt.ext.cache_storage(caches)["unique"]
    assert 0 < size <= worker.config.cache_gib << 30
    previous = worker.saved
    config = worker.config
    worker.config = replace(config, cache_gib=1)
    try:
        limited = worker._commit("case", previous["case"][0])
    finally:
        worker.config = config
    remaining = [
        state.kv
        for snapshot in limited.get("case", ())
        for state in (snapshot, snapshot.replay)
        if state is not None
    ]
    cold = rt.ext.cache_storage(remaining)["unique"] if remaining else 0
    assert 0 <= cold <= 1 << 30 and cold < size
    assert worker.saved is previous and saved.replay is not None
    record(
        "conversation",
        prompt=first.prompt,
        regenerated=again.reused,
        cached=repeat.reused,
        actual_prefix=next_turn.reused,
        edited=edited.reused,
        appended=appended.prompt - appended.reused,
        retained_kv=size,
        under_one_gib=cold,
        peak=rt.mx.get_peak_memory(),
    )
    worker.clear("case")


def boundary(rt):
    mx = rt.mx
    maximum = 32
    prompt = retrieval(rt.tokenizer, LIMIT - maximum)
    reject(TooLong, rt.prefill, prompt, maximum + 1)
    mx.reset_peak_memory()
    start = perf_counter()
    saved, used = rt.prefill(prompt, maximum)
    elapsed = perf_counter() - start
    assert not used and saved.kv.offset == len(prompt)
    record(
        "registered",
        tokens=len(prompt),
        seconds=elapsed,
        rate=len(prompt) / elapsed,
        peak=mx.get_peak_memory(),
        sealed=saved.kv.sealed_rows,
    )
    output = rt.generate(prompt, maximum, SAMPLE, seed=77, prefix=saved)
    lane = output["lanes"][0]
    assert lane["reuse"] == len(prompt) and lane["reason"] == "length"
    assert lane["generated"] == maximum
    ids = lane["ids"]
    end, used = rt.prefill(prompt + ids[:-1], 1, saved)
    assert end.kv.offset == LIMIT - 1 and used == len(prompt)
    reject(ValueError, rt.draft.context, end.draft, 1)
    scores, features = rt.engine.forward([end.kv], [[ids[-1]]], "all", rt.taps)
    rt.draft.absorb([end.draft], features, [1])
    mx.eval(scores, end.draft.arrays())
    assert scores.shape == (1, VOCAB) and mx.all(mx.isfinite(scores)).item()
    end.check()
    reject(ValueError, rt.engine.forward, [end.kv], [[17]], "last", [])
    assert end.kv.offset == end.draft.offset == LIMIT and saved.kv.offset == len(prompt)
    code = "ORBIT-3107" in rt.text(ids)
    record(
        "boundary",
        offset=end.kv.offset,
        assistant=end.draft.offset,
        peak=max(output["peak"], mx.get_peak_memory()),
        archive_key=code,
        output_sha=lane["output_sha"],
        full_logits=True,
        overflow_rejected=True,
    )
    assert code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--draft", choices=("japanese", "full"), default="japanese")
    parser.add_argument(
        "--length", type=int, default=8192, choices=(2048, 8192, 16384, 32768, 49152)
    )
    parser.add_argument(
        "--maximum-context", action="store_true", help="Read a full 262,112-ID document as well"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use active assertions")
    cfg = Config(args.model, locate(args.drafts, args.profile, args.draft), args.profile)
    worker = Inference(cfg)
    rt = worker.rt
    record("config", **rt.settings())
    stream_tokens(rt)
    for n in (512, 1023, 1024, args.length):
        state, used = rt.prefill(retrieval(rt.tokenizer, n), 128)
        assert not used and state.kv.offset == n and bool(state.kv.sealed_kind) == (n >= 1024)
        for rows in (8, 10, 12, 14, 16):
            masked(rt, state, rows)
        if n == args.length:
            cancelled(rt, state)
        del state
    session(worker, args.length)
    if args.maximum_context:
        boundary(rt)


if __name__ == "__main__":
    main()
