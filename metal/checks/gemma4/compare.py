"""Independent checks against the text model in the pinned MLX-LM source.

No network access. Process one score row at a time. The baseline and the
verification path deliberately match head shapes and disable A8 activations.
Neither mode is an inference profile.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from optimizations.gemma4 import build, files, weights
from optimizations.gemma4.runtime import GREEDY, Sampling

from . import reference as upstream

SHORT = "日本の首都はどこですか。一語で答えてください。"
CODE = (
    "Write a Python implementation of a stable merge sort with type hints, "
    "a docstring and three unit tests. Output just the code."
)


def render(tokenizer, text, thinking=False):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def retrieval(
    tokenizer,
    n,
    lane=0,
    question="Repeat the archive code, then list the first 100 numbered squares.",
):
    """Construct exactly n input IDs, keeping the generation marker intact."""
    key = f"ORBIT-{3107 + 111 * lane}"
    intro = f"Read the following observatory log. Station {lane}.\n"
    note = f"\nThe archive code for this station is {key}.\n"
    tail = "\n" + question
    sentinel = "abcdef"
    wrapper = render(tokenizer, intro + sentinel + tail)

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    # Construct the document as IDs to control length, including short tails.
    anchor = encode(sentinel)
    i = next(i for i in range(len(wrapper)) if wrapper[i : i + len(anchor)] == anchor)
    suffix = wrapper[i + len(anchor) :]
    middle = encode(note)
    filler = encode(
        "".join(
            f"Record {lane}-{j}. A cold front moved east. The receiving dish tracked star {j % 19}.\n"
            for j in range(100)
        )
    )
    needed = n - i - len(suffix) - len(middle)
    if needed < 0:
        raise ValueError("Input budget too small for the fixture")
    data = (filler * (1 + needed // len(filler)))[:needed]
    point = needed // 3
    ids = wrapper[:i] + data[:point] + middle + data[point:] + suffix
    assert len(ids) == n
    return ids


def distribution(x, temperature=0.8, top_p=0.95, top_k=0):
    order = np.argsort(-x, kind="stable")
    if top_k:
        order = order[:top_k]
    scores = x[order].astype(np.float64)
    pdf = np.exp((scores - scores[0]) / temperature)
    cut = len(pdf) if top_p == 1.0 else np.searchsorted(np.cumsum(pdf), pdf.sum() * top_p) + 1
    pdf = pdf[:cut]
    pdf /= pdf.sum()
    return order[:cut], pdf


def oracle(order, pdf, u):
    if u > 0.5:
        # In the far tail, 1 - cumsum(pdf) loses the mass of rare words.
        rev = np.searchsorted(np.cumsum(pdf[::-1]), 1 - u, side="left")
        return int(order[len(order) - 1 - rev])
    return int(order[np.searchsorted(np.cumsum(pdf), u, side="right")])


def logprobs(x):
    x = x.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def measure(ref, test, target, u):
    if ref.shape != (262144,) or test.shape != ref.shape:
        raise ValueError("Expected full vocabulary")
    if not (np.isfinite(ref).all() and np.isfinite(test).all()):
        raise ArithmeticError("Non-finite scores")
    a, b = logprobs(ref), logprobs(test)
    p, q = distribution(ref), distribution(test)
    delta = np.zeros_like(a)
    delta[p[0]] = p[1]
    delta[q[0]] -= q[1]

    # Select ten even when nucleus filtering would keep fewer.
    def top(x, order):
        return set(order[:10] if len(order) >= 10 else np.argsort(-x, kind="stable")[:10])

    return dict(
        ref_entropy=float(-np.sum(np.exp(a) * a)),
        max_abs=float(abs(ref - test).max()),
        unequal=int(np.count_nonzero(ref != test)),
        kl=float(np.sum(np.exp(a) * (a - b))),
        tv=float(abs(delta).sum() / 2),
        top1=int(ref.argmax() == test.argmax()),
        top10=len(top(ref, p[0]) & top(test, q[0])),
        ref_nll=float(-a[target]),
        nll=float(-b[target]),
        ref_draw=oracle(*p, u),
        draw=oracle(*q, u),
        ref_sha=hashlib.sha256(ref.tobytes()).hexdigest(),
        sha=hashlib.sha256(test.tobytes()).hexdigest(),
    )


def summarize(rows):
    result = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("kl", "tv", "ref_nll", "nll", "top1", "top10")
    }
    result.update(
        count=len(rows),
        max_abs=max(r["max_abs"] for r in rows),
        max_kl=max(r["kl"] for r in rows),
        max_tv=max(r["tv"] for r in rows),
        mismatched=sum(r["unequal"] for r in rows),
        draw_matches=sum(r["ref_draw"] == r["draw"] for r in rows),
        bit_matches=sum(r["ref_sha"] == r["sha"] for r in rows),
    )
    result.update(
        delta_nll=result["nll"] - result["ref_nll"],
        kl_above_015=sum(r["kl"] > 0.15 for r in rows),
        kl_p99=float(np.quantile([r["kl"] for r in rows], 0.99)),
    )
    return result


def kernels(ext):
    import mlx.core as mx
    from mlx_lm.layers.rope import ProportionalRoPE
    from mlx_lm.models.gemma4_text.layers import geglu
    from mlx_lm.models.gemma4_text.model import logit_softcap

    # Compare both Q and K to independent rotate-half arithmetic and to
    # MLX-LM. Pair products at unequal positions catch a shared wrong rotation.
    points = [0, 1, 1024, 131071, 262143]
    dims = [0, 63, 64, 127, 256, 319, 320]
    basis = np.eye(512, dtype=np.float32)[dims][:, None, :]
    rope = ProportionalRoPE(512, 128, base=1.0e6)
    rotated, expected, legacy = [], [], []
    for pos in points:
        x = mx.array(basis)
        ours = np.asarray(ext.rope(x, pos))
        np.testing.assert_array_equal(ours, np.asarray(rope(x, offset=pos)))
        old = mx.fast.rope(
            x, 128, traditional=False, scale=1.0, base=None, freqs=rope._freqs[:64], offset=pos
        )
        # Reuse the FP32 frequency values but apply the pair geometry in NumPy.
        angle = np.float32(pos) * (1 / np.asarray(rope._freqs[:64]))
        correct = basis.copy()
        i, j = basis[..., :64], basis[..., 256:320]
        correct[..., :64] = i * np.cos(angle) - j * np.sin(angle)
        correct[..., 256:320] = i * np.sin(angle) + j * np.cos(angle)
        np.testing.assert_allclose(ours, correct, rtol=0, atol=2e-5)
        rotated.extend(ours[:, 0])
        expected.extend(correct[:, 0])
        legacy.append(float(np.max(abs(np.asarray(old) - ours))))

    def dots(a):
        return np.asarray(a) @ np.asarray(a).T

    error = float(abs(dots(expected) - dots(rotated)).max())
    assert error < 0.00005 and legacy[1] > 0.8
    mx.random.seed(19)

    def rand(shape):
        return mx.random.normal(shape=shape, dtype=mx.bfloat16)

    for n in (1, 2, 4, 8, 16, 256, 512, 1024):
        x, y = rand((n, 5376)), rand((n, 5376))
        a, b, scale = rand((5376,)), rand((5376,)), rand((1,))
        g, u = rand((n, 21504)) * 3, rand((n, 21504))
        assert mx.array_equal(ext.softcap(x), logit_softcap(30.0, x)).item()
        assert mx.array_equal(ext.geglu(g, u), geglu(g, u)).item()
        if ext.turbo:
            h = (x + mx.fast.rms_norm(y, a, 1e-6)) * scale
            h1, h2 = ext.bridge(x, y, a, b, scale)
            assert mx.array_equal(h1, h).item()
            assert mx.array_equal(h2, mx.fast.rms_norm(h, b, 1e-6)).item()
            assert mx.array_equal(ext.activation(g, u), geglu(g, u)).item()
    draws = verifier_draws = calibration_values = 0
    shortlist = np.arange(0, 262144, 8)
    uniforms = [0.0, 0.1153456, 0.923124, 0.9999999999]
    for s in (mx.zeros((262144,), mx.bfloat16), rand((262144,)), rand((262144,)) * 5):
        for k in (0, 1, 64, 1000):
            for p in (0.95, 1.0):
                order, prob = distribution(np.asarray(s.astype(mx.float32)), 0.8, p, k)
                for u in uniforms:
                    assert ext.draw(s, 0.8, p, k, u) == oracle(order, prob, u)
                    draws += 1
                if ext.turbo:
                    all_rows = mx.broadcast_to(s, (len(uniforms), 262144))
                    assert ext.draw_rows(all_rows, uniforms, 0.8, p, k) == [
                        oracle(order, prob, u) for u in uniforms
                    ]
                    verifier_draws += len(uniforms)
                    if not k and p == 0.95:
                        full = np.zeros(262144)
                        full[order] = prob
                        dense = ext.shortlist_probabilities(s[None], 0.8, p, k, shortlist.tolist())
                        np.testing.assert_allclose(dense[0], full[shortlist], rtol=1e-11, atol=0)
                        calibration_values += len(shortlist)
    for value in (float("nan"), float("inf"), float("-inf")):
        bad = mx.full((262144,), value, dtype=mx.bfloat16)
        with np.testing.assert_raises(RuntimeError):
            ext.draw(bad, 0.8, 0.95, 0, 0.3)
        if ext.turbo:
            with np.testing.assert_raises(RuntimeError):
                ext.draw_rows(mx.stack([s, bad]), [0.2, 0.3], 0.8, 0.95, 0)
    print(
        json.dumps(
            dict(
                test="primitives",
                rope_dots_max=error,
                legacy_delta=legacy,
                draws=draws,
                verifier_draws=verifier_draws,
                calibration_values=calibration_values,
                turbo=ext.turbo,
            )
        ),
        flush=True,
    )


def fixtures(t, long):
    for key, question, answer in [
        ("short", SHORT, "東京<turn|>"),
        (
            "code",
            CODE,
            "```python\nfrom typing import List\n\ndef merge_sort(items: List[int]) -> List[int]:\n    if len(items) <= 1:\n        return items\n",
        ),
        (
            "ja",
            "列車を待っている二人の短い会話を書いてください。",
            "「次の列車、もうすぐ来るかな」\n「あと五分くらいだよ。ほら、向こうの信号が青になった」",
        ),
    ]:
        yield key, render(t, question), t.encode(answer, add_special_tokens=False)
    for n in (1023, 1024, 1025, 2047, *long):
        yield (
            f"doc{n}",
            retrieval(t, n),
            t.encode("ORBIT-3107\n0, 1, 4, 9, 16, 25, 36, 49", add_special_tokens=False),
        )


def reference(path):
    import mlx_lm
    from mlx_lm.utils import load_model

    if mlx_lm.__version__ != upstream.VERSION:
        raise RuntimeError("Use the pinned MLX-LM comparison source")
    return load_model(path)[0]


def last_logits(ref, prompt, cache):
    """Never allocate prompt length × vocabulary scores."""
    import mlx.core as mx
    from mlx_lm.models.gemma4_text.model import logit_softcap

    body = ref.model.language_model
    for i in range(0, len(prompt), 1024):
        hidden = body(mx.array([prompt[i : i + 1024]]), cache=cache)
        mx.eval(hidden)
    return logit_softcap(30.0, body.embed_tokens.as_linear(hidden[:, -1, :]))[0]


def full(row):
    import mlx.core as mx

    values = np.asarray(row.astype(mx.float32))
    if values.shape != (weights.VOCAB,) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid full-vocabulary row")
    return values


def compare(args, ext):
    import mlx.core as mx
    from transformers import AutoTokenizer

    files.verify(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ref = reference(args.model)
    engine = ext.Engine(*weights.load(args.model), args.path)
    rng = np.random.default_rng(20261228)
    rows = []
    for key, prompt, continuation in fixtures(tokenizer, args.long):
        state = ext.Cache(len(prompt) + len(continuation))
        gold = ref.make_cache()
        history = prompt + continuation
        start = 0
        blocks = [1024] * (len(prompt) // 1024)
        if len(prompt) % 1024:
            blocks.append(len(prompt) % 1024)
        left = len(continuation) - 1
        for width in [1, 1, 2, 4, 8, 16]:
            n = min(width, left)
            if n:
                blocks.append(n)
                left -= n
        blocks.extend([1] * left)
        for n in blocks:
            ids = history[start : start + n]
            a = ref(mx.array([ids]), cache=gold)[0]
            mx.eval(a)
            z = engine.forward([state], [ids], "all", [])[0]
            mx.eval(z)
            assert state.offset == gold[0].offset == gold[5].offset == start + n
            for i in range(max(0, len(prompt) - 1 - start), n):
                row = start + i
                u = float(rng.random())
                result = measure(full(a[i]), full(z[i]), history[row + 1], u)
                assert ext.draw(z[i], 0.8, 0.95, 0, u) == result["draw"]
                result.update(key=key, row=row, shape=n, target=history[row + 1])
                rows.append(result)
                if result["ref_sha"] != result["sha"] or result["ref_draw"] != result["draw"]:
                    raise AssertionError(result)
            start += n
            del a, z
        print(json.dumps(dict(done=key, count=len(rows))), flush=True)

    sampled = Sampling(0.8, 0.95, 0)
    for i, (question, cfg) in enumerate(
        (
            (SHORT, GREEDY),
            (CODE, GREEDY),
            ("春の匂いを五つ挙げて。", sampled),
            ("Describe the night sky.", sampled),
            ("How does snow melt?", Sampling(0.7, 1.0, 64)),
        )
    ):
        prompt = render(tokenizer, question)
        state, gold = ext.Cache(len(prompt) + 32), ref.make_cache()
        a = last_logits(ref, prompt, gold)
        z = engine.forward([state], [prompt], "last", [])[0][0]
        output = []
        for _ in range(32):
            u = float(rng.random())
            first, second = full(a), full(z)
            if first.tobytes() != second.tobytes():
                raise AssertionError((i, output, "differing generation scores"))
            if cfg.temperature:
                oracle_id = oracle(*distribution(first, **vars(cfg)), u)
                pick = ext.draw(z, cfg.temperature, cfg.top_p, cfg.top_k, u)
            else:
                oracle_id, pick = int(first.argmax()), int(mx.argmax(z).item())
            assert pick == oracle_id
            output.append(pick)
            if pick in (1, 50, 106) or len(output) == 32:
                break
            a = ref(mx.array([[pick]]), cache=gold)[0, -1]
            z = engine.forward([state], [[pick]], "last", [])[0][0]
        print(json.dumps(dict(free=i, sampling=vars(cfg), ids=output)), flush=True)
    print(json.dumps(dict(summary=summarize(rows), peak=mx.get_peak_memory())))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--path", choices=("baseline", "check"), default="check")
    ap.add_argument("--long", nargs="*", type=int, default=[8192])
    ap.add_argument(
        "--reference", type=Path, default=upstream.ARCHIVE, help="Verified MLX-LM tar.gz"
    )
    args = ap.parse_args()
    with upstream.pinned(args.reference):
        run(args)


def run(args):
    os.environ["MLX_ENABLE_INT8_QMM"] = "0"
    import mlx.core as mx

    mx.set_cache_limit(4 << 30)
    ext, info = build.native("baseline" if args.path == "baseline" else "turbo")
    print(json.dumps(dict(path=args.path, files=info["files"])), flush=True)
    kernels(ext)
    compare(args, ext)


if __name__ == "__main__":
    main()
