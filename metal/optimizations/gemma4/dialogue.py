"""Reuse only the part of a chat prompt that survives the next rendering."""

from dataclasses import replace
from time import perf_counter

from .encoding import render_pair
from .runtime import Snapshot, budget, check_cancel


def stable_prefix(prompt, closed):
    """The open generation marker and the historical assistant tag can differ."""
    stop = next(
        (i for i, (a, b) in enumerate(zip(prompt, closed)) if a != b), min(len(prompt), len(closed))
    )
    if not stop:
        raise ValueError("No reusable chat prefix")
    return prompt[:stop]


def prepare(rt, messages, maximum, thinking=False):
    """Find the shared header without relying on particular marker token IDs."""
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("A turn needs a final user message")
    prompt = rt.render(messages, thinking)
    budget(prompt, maximum)
    closed = rt.tokenizer.apply_chat_template(
        [*messages, dict(role="assistant", content="")],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=False,
        enable_thinking=thinking,
    )
    return prompt, stable_prefix(prompt, closed)


def longest(prompt, candidates):
    """Choose an explicit saved ancestor by exact token equality after rendering."""
    matches = [
        saved
        for saved in candidates
        if saved is not None and tuple(prompt[: len(saved.prompt)]) == saved.prompt
    ]
    return max(matches, key=lambda s: len(s.prompt), default=None)


def prepare_pair(rt, prompt, stable, maximum, prefix=None, cancel=None):
    """Obtain the stable and open states from one causal final prompt block.

    Their KV initially shares backing storage. Reject the open marker from the
    historical branch, including its last normalized hidden row. The draft has
    no extra mutable KV in Assistant mode. No sampled history can be reused
    after a mismatch between the open and historical tags.
    """
    check_cancel(cancel)
    if not stable or prompt[: len(stable)] != stable:
        raise ValueError("Expected an exact, nonempty chat prefix")
    suffix = len(prompt) - len(stable)
    used = len(prefix.prompt) if prefix else 0
    if not 0 < suffix < rt.chunk or used >= len(stable):
        raise ValueError("Expected a new stable prefix and an open marker")
    mx = rt.mx
    opened = rt._begin_prefill(prompt, maximum, prefix)
    while len(prompt) - opened.kv.offset > rt.chunk:
        check_cancel(cancel)
        width = min(rt.chunk, len(stable) - opened.kv.offset - 1)
        if width <= 0:
            raise RuntimeError("Insufficient stable rows")
        rt._prefill_chunk(opened, width)
    check_cancel(cancel)
    last = prompt[opened.kv.offset :]
    keep = len(last) - suffix
    if not 1 <= keep or len(last) > rt.chunk:
        raise RuntimeError("Invalid bookmark boundary")
    with rt.activation_scope(opened.kv.offset, len(last)):
        if (
            opened.kv.sealed_kind == 8
            and 12288 <= opened.kv.sealed_rows <= 40960
            and 49 <= len(last) < 1024
            and suffix < 17
        ):
            hidden = rt.engine._closing(opened.kv, last, 3)[0]
        else:
            hidden = rt.engine.forward([opened.kv], [last], "none", [60])[0]
        end = hidden.shape[0] - 1
        features = mx.take(hidden, mx.array([end - suffix, end]), axis=0)
        logits = rt.engine.project(features)
        finite = mx.all(mx.isfinite(logits))
        copies = rt.freeze_history(opened.kv, suffix)
        fork = opened.kv.fork()
        fork.accept(keep)
        copies.extend(fork.window_snapshot())
        mx.eval(features, logits, finite, *copies)
        if not finite.item():
            raise RuntimeError("Non-finite checkpoint logits")
    check_cancel(cancel)
    if fork.offset != len(stable) or opened.kv.offset != len(prompt):
        raise RuntimeError("Incorrect checkpoint position")
    saved = Snapshot(rt, tuple(stable), fork, logits[0])
    opened.logits = logits[1]
    for j, state in enumerate((saved, opened)):
        state.draft = rt.draft.new_cache(state.kv)
        state.draft.offset = len(state.prompt)
        state.draft.hidden = features[j : j + 1]
        state.check()
    check_cancel(cancel)
    return saved, opened


def turn(
    rt,
    messages,
    maximum,
    *,
    ancestors=(),
    seeds=(0,),
    cancel=None,
    on_prompt=None,
    retain_open=False,
    **options,
):
    """Always render the complete request. A miss pays for a fresh read."""
    start = perf_counter()
    check_cancel(cancel)
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("A turn needs a final user message")
    ancestors = tuple(ancestors)
    encoded = render_pair(rt, messages, False, ancestors)
    if encoded is None:
        prompt, stable = prepare(rt, messages, maximum)
    else:
        prompt, closed, encoding, rendered_reuse = encoded
        common = budget(prompt, maximum, scan=rt.scan_chat, closed=closed)
        if common == 0:
            raise ValueError("No reusable chat prefix")
        stable = prompt[:common] if common is not None else stable_prefix(prompt, closed)
    check_cancel(cancel)
    if on_prompt is not None:
        on_prompt(len(prompt))
    prefix = longest(stable, ancestors)
    tokenization = perf_counter() - start
    rt.mx.reset_peak_memory()
    submitted = perf_counter()
    gap = len(prompt) - len(stable)
    n = len(prefix.prompt) if prefix else 0
    paired = 0 < gap < rt.chunk and n < len(stable)
    replay = prefix.replay if prefix is not None and n == len(stable) else None
    if replay is not None and replay.prompt == tuple(prompt):
        # Keep the logits from the original prompt shape. Recomputing just
        # the generation marker may round differently and change the stream.
        checkpoint, opened = replace(prefix), replay
        n = len(prompt)
    elif paired:
        checkpoint, opened = prepare_pair(rt, prompt, stable, maximum, prefix, cancel)
    else:
        checkpoint, _ = rt.prefill(stable, gap + maximum, prefix, cancel)
        opened = checkpoint
    peak = rt.mx.get_peak_memory()
    barrier = perf_counter() - submitted
    (seed,) = seeds
    result = rt.generate(prompt, maximum, prefix=opened, seed=seed, cancel=cancel, **options)
    lane = result["lanes"][0]
    if lane["reuse"] != len(opened.prompt) or lane["new"] != len(prompt) - len(opened.prompt):
        raise RuntimeError("Failed to reuse the prepared chat checkpoint")
    elapsed = barrier + lane["elapsed"]
    metrics = dict(
        tokenization=tokenization,
        checkpoint_s=barrier,
        checkpoint=len(stable),
        reuse=n,
        new=len(prompt) - n,
        elapsed=elapsed,
        joint=paired,
        throughput=lane["generated"] / elapsed,
        peak=max(peak, result["peak"]),
    )
    for k in ("ttft", "body", "thought"):
        metrics[k] = None if lane[k] is None else barrier + lane[k]
    if paired and retain_open:
        check_cancel(cancel)
        rt.mx.eval(opened.kv.window_snapshot())
        checkpoint.replay = opened
        metrics["peak"] = max(metrics["peak"], rt.mx.get_peak_memory())
    if encoded is not None:
        checkpoint.encoding = encoding
        metrics["rendered_reuse"] = rendered_reuse
    check_cancel(cancel)
    return checkpoint, result, metrics
