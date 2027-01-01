"""Synthetic, serial chat benchmark for the two supported profiles.

Wall time includes rendering, UTF-8 decoding and session management. Count
only IDs after the first against their own decode interval. The second and
later messages use the text actually returned. No token or score files.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

from optimizations.gemma4.chat import Config, Inference, Options
from optimizations.gemma4.prepare import locate
from optimizations.gemma4.runtime import PROFILES

from .examples import ENGLISH, EXTRA, SCENES, follow, opening, user


def record(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def cases(rt, args):
    if args.language in ("all", "english"):
        yield "en", [user(ENGLISH[0])], ENGLISH, 9713 + args.seed_offset
    if args.language != "english":
        scenes = SCENES + EXTRA if args.extra_scenes else SCENES
        for k in args.lengths:
            for idx, s in enumerate(scenes):
                yield (
                    f"ja-{idx}-{k}",
                    opening(rt.render, s, k * 1024),
                    s.requests,
                    382271 + idx * 35 + k + args.seed_offset,
                )


def benchmark(worker, key, messages, requests, seed, show):
    rows = []
    worker.clear("example")
    answer = ""
    for i, question in enumerate(requests):
        if i:
            messages = follow(messages, answer, question)
        options = Options(seed=seed + i)
        body = None

        def text(piece):
            nonlocal body
            if body is None and piece.strip():
                body = perf_counter() - start

        start = perf_counter()
        result = worker.reply(messages, options, "example", publish=text)
        wall = perf_counter() - start
        answer = result.content
        stats = result.stats
        if stats is None:
            raise RuntimeError("Missing benchmark statistics")
        if i and result.reused <= 0:
            raise RuntimeError("Unexpected prompt miss")
        counted = result.generated - 1
        row = dict(
            case=key,
            turn=i,
            seed=result.seed,
            prompt=result.prompt,
            prompt_sha=stats.prompt_sha,
            reused=result.reused,
            new=result.prompt - result.reused,
            render_s=stats.render_s,
            checkpoint_s=stats.checkpoint_s,
            ttft_s=result.prefill_s + stats.render_s,
            body_s=body,
            wall_s=wall,
            generated=result.generated,
            characters=len(answer),
            output_sha=stats.output_sha,
            visible_sha256=hashlib.sha256(answer.encode()).hexdigest(),
            calls=stats.calls,
            accepted=stats.accepted,
            proposed=stats.proposed,
            decode_ids=counted,
            decode_s=result.decode_s,
            rate=counted / result.decode_s if counted else None,
            stop=result.reason,
            peak=stats.peak,
        )
        rows.append(row)
        record("turn", **row, **(dict(text=answer) if show else {}))
    return rows


def total(key, rows):
    ids = sum(r["decode_ids"] for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    calls = sum(r["calls"] for r in rows)
    first = [r for r in rows if not r["turn"]]
    rates = [r["rate"] for r in rows if r["rate"] is not None]
    record(
        "summary",
        group=key,
        turns=len(rows),
        warmup_included=False,
        decode_ids=ids,
        decode_s=seconds,
        rate=ids / seconds if seconds else None,
        median=statistics.median(rates) if rates else None,
        first_prefill=sum(r["new"] for r in first) / sum(r["checkpoint_s"] for r in first),
        verified=calls,
        per_call=ids / calls if calls else None,
        wall_s=sum(r["wall_s"] for r in rows),
        stopped=sum(r["stop"] == "stop" for r in rows),
        characters=sum(r["characters"] for r in rows),
        peak=max(r["peak"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--draft", choices=["japanese", "full"], default="japanese")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        choices=(2, 8, 16, 32),
        default=[16, 32],
        help="Approximate prompt lengths in Ki tokens",
    )
    parser.add_argument("--language", choices=("english", "japanese", "all"), default="all")
    parser.add_argument("--show-text", action="store_true")
    parser.add_argument("--extra-scenes", action="store_true", help="Add four more Japanese roles")
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.seed_offset <= 2**64 - 1 - 383000:
        parser.error("Out of range seed offset")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("Specify each length only once")
    cfg = Config(args.model, locate(args.drafts, args.profile, args.draft), args.profile)
    start = perf_counter()
    worker = Inference(cfg)
    record("ready", seconds=perf_counter() - start, settings=worker.rt.settings())
    worker.reply([user("七足す一は？　答えだけ。")], Options(32, 1999))
    groups = {}
    for case, history, questions, seed in cases(worker.rt, args):
        rows = benchmark(worker, case, history, questions, seed, args.show_text)
        group = "en" if case == "en" else "ja-" + case.split("-")[-1]
        groups.setdefault(group, []).extend(rows)
    for key, rows in groups.items():
        total(key, rows)
        if key.startswith("ja-"):
            total(key + "-free", [r for r in rows if r["turn"] in (0, 1, 3)])


if __name__ == "__main__":
    main()
