"""Measure served, sampled paths against sequential, teacher-forced MLX-LM.

The MLX-LM reference sees the full template and the same preceding output
IDs. Only the generated path is retained in host memory, bounded to 128 rows.
Use --fixed for independent, synthetic continuations shared across profiles.
Collecting scores synchronizes the GPU. Do not use these timings as a benchmark.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from optimizations.gemma4 import weights
from optimizations.gemma4.dialogue import prepare, prepare_pair, turn
from optimizations.gemma4.prepare import locate
from optimizations.gemma4.runtime import PROFILES, Runtime, Sampling, draw_positions, token_digest

from . import reference as upstream
from .compare import CODE, SHORT, full, last_logits, measure, reference, summarize
from .examples import ENGLISH, SCENES, opening, user

CAP = 128


def prompts(rt, lengths):
    for key, question, reply in (
        ("short", SHORT, "東京"),
        (
            "code",
            CODE,
            "def merge_sort(xs: list[int]) -> list[int]:\n"
            '    """Sort a list without changing the order of equal items."""\n'
            "    if len(xs) < 2:\n"
            "        return xs.copy()\n"
            "    mid = len(xs) // 2\n"
            "    left, right = merge_sort(xs[:mid]), merge_sort(xs[mid:])\n"
            "    result = []\n"
            "    i = j = 0\n"
            "    while i < len(left) and j < len(right):\n",
        ),
        (
            "english",
            ENGLISH[0],
            "I started keeping a notebook the winter they put in the new lamp. Just a school "
            "exercise book, with a multiplication table on the back cover. I wrote down the time "
            "each ship came in, how the wind was blowing, and what I could hear from the gallery. "
            "It was easy to tell a trawler from a ferry. Then I learned to tell the trawlers apart. "
            "One had a little rattle just as it cleared the wall.",
        ),
        (
            "json",
            "Return only JSON with the keys city and season, for autumn in Osaka.",
            '{"city": "Osaka", "season": "autumn"}',
        ),
        (
            "ja",
            "露店の店主として、名物のお菓子を紹介して。私の発言は書かずに。",
            "おひとつ、焼きたてをどうぞ。見てください、この薄い皮。"
            "この町の石畳にそっくりでしょう。餡に刻んだ栗を混ぜて、"
            "仕上げに塩をほんの少し。熱いうちに半分に割ってみてください。",
        ),
    ):
        yield key, [user(question)], reply
    examples = (
        "ああ、俺が脚立から落ちかけたときのやつだ。ほら、右下の白いところ、"
        "あれ、糊の跡なんだよ。急いで拭いたら色まで落ちちゃってさ。"
        "もうずいぶん経つのに、あの日のフィルムの匂いまで思い出すな。"
        "……今度は俺が下で支えるから、一緒に貼り直さないか？",
        "晴れた日には、川が大きく曲がるところまで見えるんですよ。"
        "私、朝いちばんにここの窓を開けて、岩肌に光が差すのを眺めるのが好きなんです。"
        "あんなに高いところにも、手元の標本のような貝が眠っているかもしれない。"
        "そう考えると、少し不思議な気持ちになりませんか。",
    )
    for n in lengths:
        for j, scene in enumerate(SCENES):
            yield f"rp{n}-{j}", opening(rt.render, scene, n), examples[j]


@contextmanager
def precise(mx):
    with mx.config.scoped_update(MLX_ENABLE_INT8_QMM=0, GEMMA4_CUSTOM_A8=0):
        yield


def fixed_rows(rt, history, answer, uniforms):
    """Force labels only after scoring. Keep the planner blind to future labels.

    For this score-only check the last tree is proposed with the same capacity
    as an interior step, even if the synthetic passage ends partway through it.
    The independent draw is checked but never used to select the next label.
    """
    prompt, stable = prepare(rt, history, CAP + 16)
    labels = rt.tokenizer.encode(answer, add_special_tokens=False)
    assert 0 < len(labels) <= CAP and rt.stop.isdisjoint(labels)
    _, opened = prepare_pair(rt, prompt, stable, CAP + 16)
    state, reused = rt.prefill(prompt, CAP + 16, opened)
    assert reused == len(prompt)
    del opened
    mx = rt.mx
    sample = (0.8, 0.95, 0)
    draw = rt.ext.draw(state.logits, *sample, float(uniforms[0]))
    path = [(full(state.logits).copy(), labels[0], 1, 0, draw)]
    past = rt.ext.ConfirmedSuffix(prompt)
    if rt.tree_buffers and reused >= 8192 and state.kv.sealed_kind == 8:
        rt.ext._resume_tail(state.kv, 256, 256)
    completed = []
    cursor = 0
    while len(path) < len(labels):
        start = len(path)
        pending = labels[start - 1]
        past.extend(labels[cursor:start])
        cursor = start
        ids, parents, _ = rt.draft.frontier(state.draft, pending, 16, past, completed)
        width = len(ids) + 1
        edges = {(p, w): i for i, (p, w) in enumerate(zip(parents[1:], ids, strict=True), 1)}
        assert len(edges) == len(ids) and parents[0] == -1 and 2 <= width <= 16
        with rt._verification_scope(parents, True, width):
            logits, hidden = rt.engine.tree(state.kv, [pending, *ids], parents, rt.taps)
            mx.eval(logits, hidden)
        assert logits.shape == (width, weights.VOCAB) and mx.all(mx.isfinite(logits)).item()
        draws = rt.ext.draw_rows(logits, draw_positions(uniforms, start, width, parents), *sample)
        committed = []
        node = 0
        while node is not None and len(path) < len(labels):
            label = labels[len(path)]
            path.append((full(logits[node]).copy(), label, width, node, draws[node]))
            committed.append(node)
            node = edges.get((node, label))
        completed.append(len(committed))
        state.kv.select(committed)
        state.draft.hidden = hidden[committed[-1] : committed[-1] + 1]
        state.draft.offset += len(committed)
        mx.eval(state.draft.hidden)
        state.check()
        assert state.kv.offset == len(prompt) + len(path) - 1
    assert [row[1] for row in path] == labels
    return path


def generated_rows(rt, history, seed, uniforms):
    mx = rt.mx
    path = []

    def trace(scores, parents, sampled, committed):
        assert len(sampled) == len(parents) == scores.shape[0]
        assert scores.shape[1] == weights.VOCAB
        assert mx.all(mx.isfinite(scores)).item()
        times = draw_positions(uniforms, len(path), len(parents), parents)
        last = -1
        for i in committed:
            assert parents[i] == last
            assert uniforms[len(path)] == times[i]
            last = i
            path.append((full(scores[i]).copy(), sampled[i], len(parents), i, sampled[i]))

    saved, result, _ = turn(
        rt, history, CAP, seeds=(seed,), sampling=Sampling(0.8, 0.95, 0), _trace=trace
    )
    saved.check()
    lane = result["lanes"][0]
    assert lane["ids"] == [v[1] for v in path]
    assert lane["prompt_sha"] == token_digest(rt.render(history))
    assert 0 < len(path) <= CAP
    return path


def review(rt, ref, key, history, seed, answer):
    mx = rt.mx
    prompt = rt.render(history)
    rng = np.random.Generator(np.random.PCG64(seed))
    uniforms = rng.random(CAP + 16)
    path = (
        fixed_rows(rt, history, answer, uniforms)
        if answer is not None
        else generated_rows(rt, history, seed, uniforms)
    )
    gold = ref.make_cache()
    with precise(mx):
        scores = last_logits(ref, prompt, gold)
        for i, (test, target, width, node, draw) in enumerate(path):
            first = full(scores)
            x = measure(first, test, target, float(uniforms[i]))
            if x["draw"] != draw:
                raise AssertionError((key, i, "incorrect target draw"))
            # NLL uses the supplied label in fixed mode and the emitted ID otherwise.
            x.update(case=key, position=len(prompt) + i, target=target, width=width, node=node)
            print(json.dumps(x, allow_nan=False))
            yield x
            if i + 1 < len(path):
                scores = ref(mx.array([[target]]), cache=gold)[0, -1]
    print(
        json.dumps(
            dict(
                done=key,
                prompt=len(prompt),
                positions=len(path),
                sha=token_digest([row[1] for row in path]),
                fixed=answer is not None,
            )
        ),
        flush=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--drafts", type=Path, required=True)
    ap.add_argument("--profile", choices=PROFILES, default="standard")
    ap.add_argument("--draft", choices=["japanese", "full"], default="japanese")
    ap.add_argument("--long", nargs="*", type=int, default=[16384, 32768])
    ap.add_argument(
        "--fixed",
        action="store_true",
        help="Force synthetic continuation IDs for matched comparisons",
    )
    ap.add_argument(
        "--reference", type=Path, default=upstream.ARCHIVE, help="Verified MLX-LM tar.gz"
    )
    args = ap.parse_args()
    with upstream.pinned(args.reference):
        run(args)


def run(args):
    rt = Runtime(args.model, locate(args.drafts, args.profile, args.draft), profile=args.profile)
    print(json.dumps(rt.settings()), flush=True)
    with precise(rt.mx):
        ref = reference(args.model)
    rows = []
    for i, (key, history, example) in enumerate(prompts(rt, args.long)):
        rows.extend(review(rt, ref, key, history, 9087 + i, example if args.fixed else None))
    print(
        json.dumps(
            dict(summary=summarize(rows), fixed=args.fixed, peak=rt.mx.get_peak_memory()),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
