"""Human-readable tables generated from the three measurement CSVs."""
import json
from pathlib import Path

from .charts import NAMES, number, draw
from .tables import ORDER

PHASES = [
    ("shared", "Eight readers, one registered document"),
    ("first", "One reader, cold"),
    ("repeat", "One reader, same prompt and new seed"),
    ("independent", "Eight unregistered documents"),
    ("personal", "Eight readers, each replaying a different document"),
    ("shared_anon", "Additional control with anonymous sessions at 512K"),
]


def spread(row, metric, scale=1):
    values = [row[metric + "_" + p] for p in ("median", "min", "max")]
    if values[0] is None:
        return "–"
    mid, lo, hi = [number(v*scale) for v in values]
    return mid if row[metric + "_n"] == 1 else f"{mid} [{lo}–{hi}]"


def field(row, key):
    return number(row[key+"_median"])


def cells(*values):
    return "| " + " | ".join(str(x) for x in values) + " |"


def header(*names):
    return [cells(*names), cells("---", *(["---:"]*(len(names)-1)))]


def select(summary, phase):
    return sorted([r for r in summary if r["phase"] == phase],
                  key=lambda r: (r["k"], ORDER[r["engine"]]))


def tag(row):
    return f'{row["k"]}K · {NAMES[row.get("engine") or row["variant"]]}'


def fixed(data):
    sections = []
    for phase, title in PHASES:
        cohort = select(data, phase)
        if not cohort:
            continue
        sections += [f"## {title}", ""]
        if phase == "shared":
            sections += ["![Aggregate generation speed and elapsed time](shared.svg)", "",
                         "A fresh registration precedes each group. Only the eight questions are timed below. "
                         "The 512K groups use named sessions and a single registration token.", ""]
        if phase == "first":
            sections += ["![Cold prefill and generation rate](solo.svg)", ""]
        if phase == "independent":
            sections += ["Generation and pending prefill can overlap for different users. Aggregate decode here "
                         "includes remaining prefill. Use the subsequent replays for a generation-heavy comparison.", ""]
        if phase == "personal":
            if any(r["k"] == 512 for r in cohort):
                sections += ["![512K histories after prefill](long.svg)", ""]
            sections += ["Each user repeats the same prompt and seed. The personal replay uses one new token per user.", ""]
        if phase == "shared_anon":
            sections += ["Exact and Turbo only. An anonymous owner generates 256 tokens and repeats once "
                         "before the eight questions. This changes both the registration and session setup.", ""]
        sections += header("Per user · engine", "n", "New / reused per group", "Effective prefill",
                           "Aggregate decode", "Mean individual", "End-to-end rate")
        for r in cohort:
            counts = f'{r["new_median"]:,.0f} / {r["cached_median"]:,.0f}'
            sections.append(cells(tag(r), r["n"], counts, spread(r,"prefill_tps"), spread(r,"decode_tps"),
                                  spread(r,"individual_tps"), spread(r,"total_tps")))
        sections += [""] + header("Per user · engine", "TTFT first / last", "TTFT mean",
                                  "Answer mean", "Answers seen", "All done", "Peak GiB")
        for r in cohort:
            ttft = field(r, "first_s") + " / " + field(r, "last_s")
            bodies = f'{r["total_bodies"]}/{r["total_c"]}'
            sections.append(cells(tag(r), ttft, spread(r, "mean_s"), spread(r, "mean_body_s"),
                                  bodies, spread(r, "wall_s"), spread(r, "peak_gib")))
        sections += [""]
    return sections


def cost_table(costs):
    if not select(costs, "shared"):
        return []
    lines = ["## Cost of registration", "", "![Registration and combined time](cost.svg)", "",
             "Each row adds one timed registration to eight generated responses. "
             "It excludes server start, idle gaps and the optional one-reader replay. "
             "The last column substitutes a 256-output first read at the same trial index. "
             "At 512K that is a separate measurement. Its sum is a cost estimate.", ""]
    lines += header("Input · runtime", "n", "Owner tokens", "Register", "Shared", "Combined",
                    "2,048 / combined", "With 256 instead")
    for r in select(costs, "shared"):
        lines.append(cells(tag(r), r["n"], 1 if r["k"] == 512 else 256,
                           *(spread(r, name) for name in ("owner_s", "shared_s", "with_owner_s",
                                                         "with_owner_tps", "with_256_s"))))
    return lines + [""]


def official_label(runs):
    """Identify the measured worker, even when rendering historical CSVs."""
    observed = {row["worker_sha"] for row in runs if row["engine"] == "official"}
    if not observed:
        return "Meta"
    root = Path(__file__).resolve().parents[1]
    key = "muse_glimmer_batching_worker"
    legacy = json.loads((root / "docs/data/compatibility/legacy-builds.json").read_text())
    wheel = json.loads((root / "wheel.lock.json").read_text())
    if observed == {legacy["official"][key]}:
        return "Meta rc6"
    if observed == {wheel["files"]["_native/" + key]}:
        return "Meta " + wheel["version"].removeprefix("0.1.0")
    raise ValueError("Unknown or mixed official worker hashes")


def paired(pairs):
    selected = [r for r in pairs if r["phase"] == "shared" and r["reference"] == "official"]
    if not selected:
        return []
    lines = [f"## Matched shared trials relative to {NAMES['official']}", "",
             "Each ratio uses one matching set of questions and seeds. Values above 1 favour the custom build. "
             "Latency ratios invert the direction of rate ratios. "
             "A win means a lower wall time, irrespective of the absolute margin.", ""]
    lines += header("Input · runtime", "Pairs", "All done", "Faster groups", "Including setup", "Mean TTFT", "Decode", "Mean individual")
    for r in selected:
        lines.append(cells(tag(r), r["waves"], spread(r, "wall_s")+"×", r["wall_s_wins"],
                           *(spread(r, s)+"×" for s in ("with_owner_s","mean_s","decode_tps","individual_tps"))))
    return lines + ["", "See [all paired ratios](ratios.csv) and [individual matches](pairs.csv). "
                    "Within-runtime cache savings have a different denominator.", ""]


def natural(data):
    cohort = select(data, "rp")
    if not cohort:
        return []
    lines = ["## Japanese role play, natural stopping", "",
             "![First response text and completion](rp.svg)", "",
             "One observation is one scene and seed. Output length varies. "
             "Terms checks two required phrases. The punctuation check asks whether the answer ends with a full-width question mark.",
             ""]
    lines += header("Runtime", "n", "TTFT", "Answer", "Done", "Generated", "Reasoning", "Visible tokens", "Decode")
    for r in cohort:
        lines.append(cells(NAMES[r["engine"]],r["n"],*(spread(r, name) for name in (
            "first_s", "mean_body_s", "wall_s", "generated", "mean_reason_tokens",
            "mean_answer_tokens","decode_tps"))))
    lines += [""] + header("Runtime", "Scenes × seeds", "Natural stop", "Limit", "Answer", "Terms", "Final ？", "？ + closing mark", "Peak GiB")
    for r in cohort:
        lines.append(cells(NAMES[r["engine"]], f'{r["n"]//r["trials"]} × {r["trials"]}',
                           *(r["total_"+k] for k in ("natural_stop","finish_length","bodies",
                                                    "correct_words","questions","quoted_questions")), spread(r,"peak_gib")))
    return lines + [""]


def concurrency(data):
    if not any(r["phase"] in ("shared", "independent", "personal", "shared_anon") for r in data):
        return []
    lines = ["## Where streams overlap", "",
             "Peak counts reflect observed request intervals. The interval with all eight active starts "
             "at the last first event and ends at the first completion. Overlap does not identify GPU batch size.",
             ""]
    lines += header("Input · runtime", "Cache", "Peak POSTs", "Peak pending", "Peak worker streams",
                    "All eight streaming, s", "Submission span, ms")
    for phase in ("shared", "independent", "personal", "shared_anon"):
        for r in select(data, phase):
            lines.append(cells(tag(r), phase, *(spread(r, name) for name in (
                "active_peak","pending_peak","native_peak","all_native_stream_s","submission_span_ms"))))
    return lines + [""]


def links(target, entries):
    return " · ".join(f"[{title}]({name})" for title, name in entries if (target/name).is_file())


def render(target, runs, waves, requests, grouped, costs, pairs):
    from .explorer import build
    from .readers import plot
    from .overview import overview, throughput
    NAMES["official"] = official_label(runs)
    overview(target, grouped, pairs, NAMES["official"])
    throughput(target, grouped, pairs, NAMES["official"])
    draw(target, grouped, costs)
    plot(target, requests)
    build(target, grouped, costs)
    navigation = links(target, [("Interactive comparison", "compare.html"), ("512K readers", "readers.svg"),
                                ("64K independent inputs", "private.svg"), ("Per-request values", "individual.csv")])
    title = "Benchmark results"
    if NAMES["official"] != "Meta":
        title += " · " + NAMES["official"] + " reference"
    lines = ["# " + title, "", navigation, "",
             f'{len(runs)} server launches · {len(waves)} measured intervals · {len(requests):,} requests.',
             "", "Numbers in brackets span the minimum and maximum across trials. "
             "The central value is the median. A single observation has no bracket. "
             "K means 1,024 input positions per request. Times are seconds and rates are tokens per second. "
             "Each server accepts eight requests, even in one-reader tests.", "",
             "Fixed workloads force 256 output IDs per reader. Registration can use just one ID. Role play stops naturally or at its limit. "
             "TTFT includes reasoning. Answer time averages only readers who received visible text within each group. "
             "A group with no visible answer has no answer time.", "",
             "Effective prefill divides fresh input tokens by the time until every reader has received a first notification. "
             "With a small number of fresh tokens it mostly measures cache and transport overhead. "
             "Aggregate decode counts output after the first ID per reader, from the earliest first notification "
             "to the last completion. End-to-end rate includes all outputs and starts at submission.", ""]
    lines += fixed(grouped) + cost_table(costs) + paired(pairs) + natural(grouped) + concurrency(grouped)
    files = links(target, [("Wave summaries", "summary.csv"), ("Per trial", "waves.csv"),
                           ("Charges", "charges.csv"), ("Charge summaries", "charge_summary.csv")])
    lines += ["## Recompute", "", files,
              "", "See `docs/protocol.md` in the source tree for commands, measurement limits and the three input CSVs.",
              "", "Quarter and three-quarter quantiles, denominators and ranges are in the CSVs. "
              "The figures use separate linear axes and start at zero. "
              "One-point controls have no estimate of variation.", ""]
    (target/"README.md").write_text("\n".join(lines), encoding="utf-8")
