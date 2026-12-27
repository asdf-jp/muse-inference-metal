"""Extract a public, path-free request and measurement dataset from local runs."""
import csv
import json
import math
from pathlib import Path

from bench.client import validate
from .channels import measure
from bench.fixtures import sha, encode


def lines(path):
    with path.open() as f:
        return [json.loads(s) for s in f if s.strip()]


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_table(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tick(row, name):
    us = row.get(name)
    return None if us is None else row["start"] + us / 1e6


def timing(row, group, wire):
    base = group["start"]

    def rel(stamp):
        return round(stamp - base, 9) if stamp is not None else None
    ttft = next(iter(row["chunks"]), None)
    first = rel(None if ttft is None else row["start"] + ttft / 1e6)
    end = rel(row["end"])
    require(first is None or 0 < first <= end, "Non-monotonic SSE time")
    # A forced one-token header can be flushed to SSE content without a
    # complete recipient. It is solely an input charge, never an answer.
    body = rel(tick(row, "first_answer_us")) if row["limit"] > 1 else None
    require(body is None or first <= body <= end, "Non-monotonic answer time")
    return dict(start_s=rel(row["start"]), ttft_s=first, body_s=body,
                reasoning_s=rel(tick(row, "first_reason_us")), done_s=end,
                chunks=len(row["chunks"]), worker_submitted_s=rel(wire["submitted"]),
                worker_first_s=rel(wire.get("first_piece")), worker_done_s=rel(wire["done"]),
                prefill_ms=wire.get("prefill_ms"), decode_ms=wire.get("decode_ms"),
                observer_us=wire.get("observe_us"))


def window(samples, start, end, initial):
    subset = [row for row in samples if start <= row["clock"] <= end]
    fields = dict(samples=len(subset), peak_gib=None, peak_rss_gib=None, max_level=None,
                  max_swap_delta_mib=None, max_swapout_delta_mib=None, max_compressor_delta_gib=None,
                  min_free_file_gib=None, disk_free_min_gib=None)
    if subset:
        fields.update(peak_gib=max(s["physical"] for s in subset),
                      peak_rss_gib=max(s["rss"] for s in subset),
                      max_level=max(s["level"] for s in subset),
                      max_swap_delta_mib=max(0, max(s["swap_mib"] for s in subset)-initial["swap_mib"]),
                      max_swapout_delta_mib=max(s["swapout_mib"] for s in subset)-initial["initial"][3],
                      disk_free_min_gib=min(s["disk"] for s in subset),
                      max_compressor_delta_gib=max(0, max(s["compressed"] for s in subset)-initial["initial"][2]),
                      min_free_file_gib=min(s["free"]+s["file"] for s in subset))
    return fields


def extract_run(folder):
    plan = load(folder / "plan.json")
    boot = load(folder / "server.json")
    limits = load(folder / "limits.json")
    stop = load(folder / "stop.json")
    done = load(folder / "complete.json")
    require(stop["stopped"] and not stop["errors"] and done["cache_valid"], "Unverified shutdown")
    ident = {key: plan[key] for key in ("engine", "k", "job", "trial")}
    key = "-".join(str(x) for x in ident.values())
    require(folder.name == key and boot["kind"] == plan["engine"], f"Wrong engine or tag: {key}")
    for field in ("cap", "context", "keep", "capture"):
        require(plan["slots"][field] == boot[field], f"Wrong {field}")
    ident = {"run": key, **ident}
    with (folder / "memory.csv").open() as f:
        samples = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    require(samples and all(math.isfinite(v) for s in samples for v in s.values()), "Bad memory data")
    require(all(s["level"] == 1 for s in samples), "Pressure event")
    run = dict(**ident, worker_sha=boot["executable"], metallib_sha=boot["metallib"],
               cap=boot["cap"], keep=boot["keep"], capture=boot["capture"],
               context=boot["context"], setup_utc=plan["utc"], end_utc=done["utc"],
               load_s=boot["load_s"], seconds=stop["seconds"], limit_gib=limits["limit"],
               harness_sha=sha(encode(sorted(plan["code"].items()))),
               **window(samples, 0, math.inf, limits))
    require(max(run["peak_gib"],run["peak_rss_gib"]) <= limits["limit"]
            and run["max_swap_delta_mib"] <= 32 and run["max_swapout_delta_mib"] <= 32
            and run["max_compressor_delta_gib"] <= 6 and run["disk_free_min_gib"] >= 10
            and run["min_free_file_gib"] >= 28, "Memory budget exceeded")
    wire = lines(folder / "wire.jsonl")
    groups = lines(folder / "groups.jsonl")
    require(len(groups) == len(plan["request_sha"]), "Wrong number of groups")
    windows, rows = [], []
    for i, group in enumerate(groups):
        c, label = group["c"], group["label"]
        require(len(group["requests"]) == c, "Wrong user count")
        require(plan["request_sha"][label] == [r["request_sha"] for r in group["requests"]],
                "Request mismatch")
        completions = {w["seed"]: w for w in wire[:c]}
        wire = wire[c:]
        require(len(completions) == c, "Incomplete or duplicate wire events")
        phase = "rp" if plan["job"] == "rp" else label
        names = {v["session_id"] for v in completions.values()}
        named = None not in names
        require(len(names) == (c if named else 1), "Mixed, missing or reused session names")
        if phase == "shared" and plan["k"] == 512 and not named:
            phase = "shared_anon"
        base = dict(**ident, phase=phase, group=i, label=label, c=c, named=int(named))
        windows.append(dict(**base, end_utc=group["utc"], wall_s=group["wall_s"],
                            **window(samples, group["start"], group["end"], limits)))
        for row in group["requests"]:
            w = completions[row["seed"]]
            validate(row, w)
            require(sha(encode(w["ids"])) == w["id_sha"], "Bad ID digest")
            details = row["usage"].get("completion_tokens_details") or {}
            counts = measure(w["ids"], row)
            if phase == "register":
                counts["answer_match"] = counts["reason_match"] = None
            require(details.get("reasoning_tokens", counts["reason_tokens"]) == counts["reason_tokens"],
                    "Inconsistent reasoning usage")
            rows.append(dict(**base, index=row["index"], seed=row["seed"],
                             request_sha=row["request_sha"], prompt_sha=w["prompt_sha"],
                             id_sha=w["id_sha"], answer_sha=row["text_sha"], reasoning_sha=row["reason_sha"],
                             strength=w["strength"][0], top_k=w["top_k"], top_p=w["top_p"],
                             temperature=w["temperature"], prompt=w["prompt_tokens"],
                             new=w["prefilled_prompt_tokens"], cached=w["reused_prompt_tokens"],
                             generated=w["completion_tokens"], limit=row["limit"], finish=row["finish"],
                             natural=int(row["natural"]), **counts,
                             answer_chars=row["text_chars"], reasoning_chars=row["reason_chars"],
                             words=int(row["words_ok"]) if "words_ok" in row else None,
                             question=int(row["question_ok"]) if "question_ok" in row else None,
                             **timing(row, group, w)))
    require(not wire, "Unmatched completions")
    return run, windows, rows


def extract(raw, out):
    launches, windows, requests = [], [], []
    for flag in sorted(raw.glob("*/complete.json")):
        run, groups, rows = extract_run(flag.parent)
        launches.append(run)
        windows.extend(groups)
        requests.extend(rows)
    if not launches:
        raise ValueError("No completed runs")
    for name, data in (("launches", launches), ("windows", windows), ("requests", requests)):
        write_table(out / (name + ".csv"), data)
    print(len(launches), "worker runs,", len(windows), "waves,", len(requests), "requests")

