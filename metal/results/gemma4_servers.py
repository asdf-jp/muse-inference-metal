"""Pool one complete, balanced set of Gemma SSE runs and check the published figures."""

import argparse
import csv
import io
import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import mean, median, quantiles

from checks.gemma4.compare_servers import IT_ONLY, SAME_WEIGHTS, digest, markers

from .gemma4 import DATA, finish, rule
from .overview import COLORS, _canvas

CONFIGS = {**SAME_WEIGHTS, **IT_ONLY}
RUNTIMES = {engine: family for engine, (family, _) in CONFIGS.items()}
LABELS = {engine: name for engine, (_, name) in CONFIGS.items()}
MATCHED = {engine: LABELS[engine] for engine in SAME_WEIGHTS}
CELLS = (("IT", 32), ("oQ4e", 16), ("oQ4e", 32))
SEEDS = (0, 12345)
PAIRS = tuple(product(SEEDS, range(6), range(5)))
INTS = (
    "k", "offset", "role", "turn", "seed", "prompt", "server_prompt", "cached",
    "server_output", "visible", "initial", "characters", "pieces", "pronoun", "changed", "retained",
)
TIMES = ("body_s", "wall_s")
KEYS = ("engine", "target", *INTS, *TIMES, "stop", "prompt_sha", "sent_sha", "output_sha")


def from_json(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            trial = [json.loads(line) for line in stream]
            if len(trial) != 31 or trial[0]["event"] != "warmup":
                raise ValueError(f"Expected a warm-up and 30 turns in {path}")
            warm = trial[0]
            if (warm["role"], warm["turn"], warm["seed"]) != (-1, 0, 7):
                raise ValueError(f"Unexpected warm-up in {path}")
            for i, row in enumerate(trial[1:]):
                if (
                    row["event"] != "turn"
                    or (row["role"], row["turn"]) != divmod(i, 5)
                    or any(row[k] != warm[k] for k in ("target", "k", "engine", "offset"))
                ):
                    raise ValueError(f"Unexpected turn in {path}")
                if "answer" in row:
                    answer = row["answer"]
                    if len(answer) != row["characters"] or digest(answer.encode()) != row["output_sha"]:
                        raise ValueError(f"Text disagrees with its length or hash in {path}")
                    meta = markers(row["role"], row["turn"], answer)
                    if any(row.get(k, v) != v for k, v in meta.items()):
                        raise ValueError(f"Text markers disagree in {path}")
                    row.update(meta)
                yield row


def load(rows, *, single=False):
    """Reject incomplete trials and inconsistent inputs. Never select replies by length."""
    runs = {}
    seen = {}
    for raw in rows:
        row = {k: raw[k] for k in KEYS}
        for key in INTS:
            if not re.fullmatch(r"[0-9]+", str(row[key])):
                raise ValueError(f"Expected a nonnegative integer for {key}")
            row[key] = int(row[key])
        for key in TIMES:
            row[key] = round(float(row[key]), 9)
        group = (row["target"], row["k"], row["engine"])
        point = (row["offset"], row["role"], row["turn"])
        sample = runs.setdefault(group, {})
        if point in sample:
            raise ValueError(f"Duplicate turn {group} {point}")
        sample[point] = row
        if (
            any(not re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("sent_sha", "prompt_sha", "output_sha"))
            or row["stop"] not in ("stop", "length")
            or row["seed"] != 382271 + 35 * row["role"] + row["k"] + row["offset"] + row["turn"]
            or not (0 < row["body_s"] < row["wall_s"] < math.inf)
            or not (0 < row["initial"] <= row["visible"])
            or not (0 < row["server_output"] <= 2048)
            or not (0 <= row["cached"] <= row["server_prompt"])
            or row["prompt"] != row["server_prompt"]
            or min(row["characters"], row["pieces"]) < 1
            or row["pronoun"] > 1
            or max(row["retained"], row["changed"]) > int(row["turn"] == 4)
        ):
            raise ValueError(f"Unexpected measurements {group} {point}")
        if row["turn"] == 0:
            key = (row["target"], row["k"], row["role"])
            fingerprint = (row["prompt"], row["sent_sha"], row["prompt_sha"])
            if (
                not 0 <= 1024 * row["k"] - row["prompt"] <= 80
                or row["cached"] > 64
                or seen.setdefault(key, fingerprint) != fingerprint
            ):
                raise ValueError(f"Unexpected opening prompt {group} {point}")

    expected = {(target, k, engine) for target, k in CELLS for engine in MATCHED}
    expected.update(("IT", 32, engine) for engine in IT_ONLY)
    if single:
        if len(runs) != 1 or not set(runs) <= expected:
            raise ValueError("Expected one known configuration, target and opening length")
    elif set(runs) != expected:
        raise ValueError("Expected every configuration and input in the full comparison")
    if any(set(r) != set(PAIRS) for r in runs.values()):
        raise ValueError("Expected both series of all six five-turn roles per configuration and input")
    return runs


def rate(rows):
    return sum(r["visible"] - r["initial"] for r in rows) / sum(r["wall_s"] - r["body_s"] for r in rows)


def summarize(sample):
    data = [sample[p] for p in PAIRS]
    first = [r for r in data if not r["turn"]]
    later = [r for r in data if r["turn"]]
    next_ms = [r["body_s"] * 1000 for r in later]
    pairs = [r["wall_s"] + sample[r["offset"], r["role"], 1]["wall_s"] for r in first]
    return dict(
        replies=len(data),
        prompt=sum(r["prompt"] for r in first),
        first_s=mean(r["body_s"] for r in first),
        input_rate=sum(r["prompt"] for r in first) / sum(r["body_s"] for r in first),
        visible_rate=rate(data),
        free_rate=rate([r for r in data if r["turn"] in (0, 1, 3)]),
        two_s=mean(pairs),
        five_s=sum(r["wall_s"] for r in data) / len(first),
        next_ms=median(next_ms),
        next_p90=quantiles(next_ms, n=10, method="inclusive")[8],
        hits=sum(r["cached"] > 0 for r in later),
        cached_pct=100 * sum(r["cached"] for r in later) / sum(r["prompt"] for r in later),
        cached_median=median(r["cached"] for r in later),
        characters=sum(r["characters"] for r in data),
        in_range=sum(120 <= r["characters"] <= 200 for r in data),
        pronoun=sum(r["pronoun"] for r in data),
        changed=sum(r["changed"] for r in data),
        both=sum(r["changed"] and r["retained"] for r in data),
        rate_seed_a=rate(data[:30]),
        rate_seed_b=rate(data[30:]),
        visible=sum(r["visible"] for r in data),
        after_first=sum(r["visible"] - r["initial"] for r in data),
        stream_s=sum(r["wall_s"] - r["body_s"] for r in data),
        stops=sum(r["stop"] == "stop" for r in data),
    )


def serialize(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def color(engine):
    return {"standard": COLORS["exact"], "turbo": COLORS["turbo"]}.get(engine, COLORS["official"])


def bar(svg, label, x, y, right, value, peak, engine, pattern):
    length = (right - x - 80) * value / peak
    fill = color(engine)
    svg.append(f'<rect x="{x}" y="{y - 16}" width="{length:.2f}" height="17" rx="4" fill="{fill}"/>')
    label(right, y, format(value, pattern), 22, fill, 700, "end")


def waiting(stats):
    group = stats["oQ4e", 32]
    title = "Two Japanese replies at 32K"
    desc = "Gemma 4 31B IT (oQ4e). Mean time to finish both replies, in seconds. " + " ".join(
        f'{name} {group[engine]["two_s"]:.2f}.' for engine, name in MATCHED.items()
    )
    footer = 159 + 40 * len(MATCHED)
    svg, label = _canvas(title, desc, footer + 83)
    label(36, 48, title, 33, "#ffffff", 700)
    label(36, 82, "Gemma 4 31B IT (oQ4e)   ·   M5 Ultra (80 GPU cores)   ·   One active chat over HTTP", 20)
    label(36, 130, "Runtime", 19)
    label(300, 130, "Both replies (s)  ↓", 20, "#ffffff", 700)
    label(787, 130, "First text  ↓", 19, align="end")
    label(962, 130, "Later text  ↓", 19, align="end")
    rule(svg, 146)
    peak = max(row["two_s"] for row in group.values())
    for i, (engine, name) in enumerate(MATCHED.items()):
        y = 181 + i * 40
        r = group[engine]
        label(36, y, name, 22, color(engine), 600)
        bar(svg, label, 300, y, 631, r["two_s"], peak, engine, ".2f")
        label(787, y, f'{r["first_s"]:.2f} s', 22, color(engine), 600, "end")
        delay = r["next_ms"]
        readable = f"{delay / 1000:.2f} s" if delay >= 1000 else f"{delay:.1f} ms"
        label(962, y, readable, 22, color(engine), 600, "end")
    rule(svg, footer)
    label(36, footer + 32, "Both replies and first text include the initial read (mean of 12 chats per configuration).", 19)
    label(36, footer + 62, "Later text is the median wait for visible text on 48 follow-ups. Model load excluded.", 19)
    return finish(svg)


def rates(stats):
    title = "Japanese chat over HTTP"
    desc = "Gemma 4 31B IT. Input to first text and visible output in tok/s, respectively. " + " ".join(
        f'{model} {k}K {MATCHED[engine]} {row["input_rate"]:,.0f} and {row["visible_rate"]:.2f}.'
        for (model, k), group in stats.items() for engine, row in group.items()
    )
    section = 104 + 33 * len(MATCHED)
    footer = 66 + 2 * section
    svg, label = _canvas(title, desc, footer + 85)
    label(36, 48, title, 33, "#ffffff", 700)
    label(962, 46, "Gemma 4 31B IT   ·   M5 Ultra (80 GPU cores)", 20, align="end")
    for i, (key, heading, pattern) in enumerate((
        ("input_rate", "Input to first text", ",.0f"),
        ("visible_rate", "Visible reply", ".2f"),
    )):
        top = 103 + section * i
        label(36, top, heading, 24, "#ffffff", 700)
        label(36, top + 30, "tok/s  ↑", 19)
        rule(svg, top + 45)
        for j, (engine, name) in enumerate(MATCHED.items()):
            label(36, top + 78 + j * 33, name, 21, color(engine), 600)
        peak = max(row[key] for cell in stats.values() for row in cell.values())
        for n, (target, k) in enumerate(CELLS):
            x = 275 + 238 * n
            label(x, top + 29, f"{target}   {k}K", 22, "#ffffff", 700)
            for j, engine in enumerate(MATCHED):
                y = top + 78 + 33 * j
                bar(svg, label, x, y, x + 211, stats[target, k][engine][key], peak, engine, pattern)
    rule(svg, footer)
    label(36, footer + 32, "6 roles × 2 seeds × 5 turns per configuration. Input uses only the 12 opening prompts.", 19)
    label(36, footer + 61, "Visible reply counts text after the first nonblank chunk. Both rates include streaming overhead.", 19)
    return finish(svg)


def best_measured(table):
    """A single configuration supplies every metric for each runtime."""
    winners = {}
    for engine, stats in table.items():
        family = RUNTIMES[engine]
        incumbent = winners.get(family)
        if incumbent is None or stats["visible_rate"] > table[incumbent]["visible_rate"]:
            winners[family] = engine
    return sorted(winners.values(), key=lambda name: -table[name]["visible_rate"])


def it_weights(engine):
    """File format for the standard IT task, independent of the drafter precision."""
    if engine.startswith("llama-"):
        return "GGUF Q4_0"
    if engine.startswith("basalt-pv"):
        return "PV-MACaQ 3.2 bpw"
    return "MLX 4-bit"


def chart_label(engine):
    if engine.startswith("llama-q4-mtp"):
        # Always identify the target here. The tables give draft precision and mode.
        limit = "1" if "-mtp1" in engine or "mtpq8-1" in engine else ("2" if "mtpq8-2" in engine else "3")
        return f"llama.cpp Q4_0 · MTP {limit}"
    return LABELS[engine]


def comparison(table, *, choose_best):
    if choose_best:
        engines = best_measured(table)
        title = "Fastest measured replies by runtime"
        caption = "Gemma 4 31B IT   ·   32K   ·   M5 Ultra"
        note = "Each row shows the setting with the highest visible reply rate across 60 replies for that runtime."
        detail = "Weights vary. Follow-up shows the median wait for text across 48 later turns on that setting."
        labels = {name: chart_label(name) for name in engines}
    else:
        engines = list(MATCHED)
        title = "Same target weights"
        caption = "Gemma 4 31B   ·   Heretic ARA oQ4e   ·   32K   ·   M5 Ultra"
        note = "Same target files and opening messages. Each server continues with its own replies."
        detail = "Input runs to the first visible text. Later turns show the median wait for text across 48 follow-ups."
        labels = MATCHED
    desc = caption + ". Japanese chat over HTTP. " + " ".join(
        f'{LABELS[name]} ({it_weights(name) if choose_best else "oQ4e"}): '
        f'{table[name]["input_rate"]:,.0f} input tok/s, '
        f'{table[name]["visible_rate"]:.2f} reply tok/s, {table[name]["next_ms"]:,.1f} ms on later turns.'
        for name in engines
    )
    row_height = 41 if choose_best else 37
    footer = 132 + row_height * len(engines)
    svg, label = _canvas(title, desc, footer + 87)
    label(36, 47, title, 32, "#ffffff", 700)
    label(962, 45, caption, 19, align="end")
    label(36, 98, "Server and settings", 19)
    label(320, 98, "Input (tok/s)  ↑", 20, "#ffffff", 700)
    label(560, 98, "Reply (tok/s)  ↑", 20, "#ffffff", 700)
    label(962, 98, "Follow-up  ↓", 19, align="end")
    rule(svg, 114)
    for i, engine in enumerate(engines):
        y = 149 + row_height * i
        r = table[engine]
        label(36, y, labels[engine], 21, color(engine), 600)
        for key, x, fmt in (("input_rate", 320, ",.0f"), ("visible_rate", 560, ".2f")):
            peak = max(table[name][key] for name in engines)
            bar(svg, label, x, y, x + 212, r[key], peak, engine, fmt)
        delay = r["next_ms"]
        readable = f"{delay / 1000:.2f} s" if delay >= 1000 else f"{delay:.1f} ms"
        label(962, y, readable, 22, color(engine), 600, "end")
    rule(svg, footer)
    label(36, footer + 32, note, 19)
    label(36, footer + 62, detail, 19)
    return finish(svg)


def outputs(runs):
    stats = {cell: {} for cell in CELLS}
    turns = []
    summary = {}
    for target, k in CELLS:
        for engine in (LABELS if target == "IT" else MATCHED):
            sample = runs[target, k, engine]
            turns.extend(sample[p] for p in PAIRS)
            agg = summarize(sample)
            stats[target, k][engine] = agg
            row = {key: f"{v:.9g}" if isinstance(v, float) else v for key, v in agg.items()}
            summary[target, k, engine] = dict(target=target, k=k, engine=engine, **row)
    it = stats["IT", 32]
    winners = best_measured(it)
    same = {cell: {e: table[e] for e in MATCHED} for cell, table in stats.items()}
    return {
        "server-turns.csv": serialize(turns),
        "servers.csv": serialize([v for (_, _, e), v in summary.items() if e in MATCHED]),
        "server-variants.csv": serialize([
            dict(runtime=RUNTIMES[e], weights=it_weights(e), selected=int(e in winners), **summary["IT", 32, e])
            for e in it
        ]),
        "server-fastest.csv": serialize([
            dict(runtime=RUNTIMES[e], weights=it_weights(e), **summary["IT", 32, e]) for e in winners
        ]),
        "server-same.svg": comparison(same["oQ4e", 32], choose_best=False),
        "server-fastest.svg": comparison(it, choose_best=True),
        "server-wait.svg": waiting(same),
        "server-rates.svg": rates(same),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--runs", type=Path, nargs="+", help="Full set of new JSONL trials")
    inputs.add_argument(
        "--series", type=Path, nargs=2, metavar=("OFFSET_0", "OFFSET_12345"),
        help="Summarize one configuration and input from two complete JSONL trials",
    )
    parser.add_argument("--out", type=Path, help="Write a new directory. By default, verify committed files.")
    args = parser.parse_args()
    if args.series:
        if args.out:
            parser.error("--series prints one JSON summary and cannot be used with --out")
        series = load(from_json(args.series), single=True)
        (target, k, engine), sample = next(iter(series.items()))
        print(json.dumps(dict(target=target, k=k, engine=engine, **summarize(sample)), indent=2))
        return
    if args.runs:
        runs = load(from_json(args.runs))
    else:
        with (DATA / "server-turns.csv").open(encoding="utf-8", newline="") as src:
            runs = load(csv.DictReader(src))
    files = outputs(runs)
    if args.out:
        args.out.mkdir(parents=True)
    for name, value in files.items():
        if args.out:
            (args.out / name).write_text(value, encoding="utf-8")
        elif (DATA / name).read_text(encoding="utf-8") != value:
            raise SystemExit(f"Recheck {name} against server-turns.csv")


if __name__ == "__main__":
    main()
