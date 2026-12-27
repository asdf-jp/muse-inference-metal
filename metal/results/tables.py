"""All figures and grouped statistics can be rebuilt offline from three small CSVs."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
from math import floor

TEXT = {"run", "engine", "reference", "variant", "job", "phase", "label", "finish", "setup_utc", "end_utc"}
ORDER = {"official": 0, "exact": 1, "turbo": 2}


def convert(key, value):
    if value == "":
        return None
    if key in TEXT or key.endswith("_sha"):
        return value
    return float(value) if "." in value or "e" in value.lower() else int(value)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: convert(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def table(path, data):
    if not data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantile(samples, p):
    """Inclusive linear interpolation (Hyndman–Fan type 7); one item stays one item."""
    x = sorted(samples)
    pos = p*(len(x)-1)
    i = floor(pos)
    return x[i] + (pos-i)*(x[min(i+1, len(x)-1)]-x[i])


def nonempty(data):
    return [s for s in data if s is not None]


def avg(xs):
    numbers = nonempty(xs)
    return mean(numbers) if numbers else None


def wave(row, participants):
    c = row["c"]
    require(len(participants) == c and len({r["index"] for r in participants}) == c, "Repeated user")
    first = nonempty(r["ttft_s"] for r in participants)
    bodies = nonempty(r["body_s"] for r in participants)
    ending = [r["done_s"] for r in participants]
    per = nonempty(r["decode_tps"] for r in participants)
    fresh = sum(r["new"] for r in participants)
    hits = sum(r["cached"] for r in participants)
    generated = sum(r["generated"] for r in participants)
    wall = row["wall_s"]
    require(len(first) == c or row["phase"] == "register", "Missing first emission")
    require(max(ending) <= wall + 1.e-6, "Completion outside wave")
    # Arrival span measures overlap at the client. This is not GPU batch size.
    overlap = max(0, min(ending) - max(first)) if first else 0
    native = [r for r in participants if r["worker_first_s"] is not None]
    native_overlap = (max(0, min(r["worker_done_s"] for r in native)
                          - max(r["worker_first_s"] for r in native)) if len(native) == c else None)
    post_span = max(r["start_s"] for r in participants) - min(r["start_s"] for r in participants)
    submit_span = (max(r["worker_submitted_s"] for r in participants)
                   - min(r["worker_submitted_s"] for r in participants))
    def peak(t0, t1):
        active = [r for r in participants if r[t0] is not None]
        return max((sum(t[t0] <= r[t0] < t[t1] for t in active) for r in active), default=0)
    return dict(**row, prompt=fresh + hits, new=fresh, cached=hits, reuse_pct=100*hits/(hits+fresh),
                generated=generated, prefill_tps=fresh/max(first) if first else None,
                decode_tps=(generated-c)/(wall-min(first)) if first and generated > c else None,
                individual_tps=avg(per), individual_min=min(per) if per else None,
                individual_max=max(per) if per else None,
                total_tps=generated/wall, first_s=min(first) if first else None, mean_s=avg(first),
                last_s=max(first) if first else None, bodies=len(bodies), mean_body_s=avg(bodies),
                first_body_s=min(bodies) if bodies else None, last_body_s=max(bodies) if bodies else None,
                post_span_ms=1000*post_span, submission_span_ms=1000*submit_span,
                active_peak=peak("start_s","done_s"), pending_peak=peak("worker_submitted_s","worker_done_s"),
                stream_peak=peak("ttft_s","done_s"), native_peak=peak("worker_first_s","worker_done_s"),
                all_stream_s=overlap, all_native_stream_s=native_overlap,
                started_early=int(min(ending) < max(first)) if first else None,
                natural_stop=sum(r["natural"] and r["finish"] == "stop" for r in participants),
                finish_length=sum(r["finish"] == "length" for r in participants),
                correct_words=sum(r["words"] or 0 for r in participants),
                questions=sum(r["question"] or 0 for r in participants),
                quoted_questions=sum(r.get("quoted_question") or 0 for r in participants),
                mean_reason_tokens=avg(r["reason_tokens"] for r in participants),
                mean_answer_tokens=avg(r["answer_tokens"] for r in participants),
                mean_after_eot=avg(r["after_eot"] for r in participants),
                mean_chars=mean(r["answer_chars"] for r in participants))


def compute(root):
    runs = read_csv(root / "launches.csv")
    windows = read_csv(root / "windows.csv")
    requests = read_csv(root / "requests.csv")
    configs = {r["run"]: r for r in runs}
    require(len(configs) == len(runs), "Duplicate launch")
    hashes = defaultdict(set)
    for v in runs:
        hashes[v["engine"]].add((v["worker_sha"], v["metallib_sha"]))
        require(v["cap"] == 8 and v["max_level"] == 1, "Wrong cap or memory pressure")
        require(v["max_swap_delta_mib"] <= 32 and v["max_swapout_delta_mib"] <= 32
                and v["max_compressor_delta_gib"] <= 6 and v["min_free_file_gib"] >= 28
                and max(v["peak_gib"], v["peak_rss_gib"]) <= v["limit_gib"], "Unsafe run")
        require(v["engine"] in ORDER and v["end_utc"] > v["setup_utc"], "Bad launch")
    ordered = sorted(runs, key=lambda x: x["setup_utc"])
    require(all(a["end_utc"] <= b["setup_utc"] for a,b in zip(ordered,ordered[1:])),
            "Overlapping launches")
    require(all(len(p) == 1 for p in hashes.values()), "Mixed builds")
    groups = defaultdict(list)
    identity = defaultdict(set)
    for r in requests:
        k, p = r["k"], r["phase"]
        require(r["new"] + r["cached"] == r["prompt"] and min(r["new"],r["cached"]) >= 0,
                "Prompt accounting")
        require(sum(r[f] for f in ("reason_tokens", "answer_tokens", "other_tokens", "frame_tokens",
                                   "after_eot")) == r["generated"], "Output accounting")
        require(r["start_s"] <= r["worker_submitted_s"] <= r["worker_done_s"] <= r["done_s"],
                "Unexpected worker clock")
        if r["body_s"] is not None:
            require(r["ttft_s"] <= r["body_s"] <= r["done_s"], "Invalid body start")
        require((r["strength"], r["temperature"], r["top_p"], r["top_k"]) == (8, 1, .95, 64),
                "Sampling mismatch")
        if p != "rp":
            expected = {"register": 0, "first": 0, "repeat": 1, "shared": 13, "shared_anon": 13,
                        "independent": 0, "personal": 1}[p]
            hits = k*1024 - expected if expected else 0
            require(r["prompt"] == k*1024 and r["cached"] == hits, "Input or cache mismatch")
            require(r["generated"] == (1 if p == "register" else 256) and r["finish"] == "length",
                    "Fixed output mismatch")
        else:
            require(r["natural"] == 1 and r["limit"] == 16384, "Wrong natural setting")
        key = k, p, r["trial"], r["index"]
        identity[key].add((r["request_sha"], r["prompt_sha"], r["seed"]))
        t, end = r["ttft_s"], r["done_s"]
        r["decode_tps"] = (r["generated"]-1)/(end-t) if t and end>t and r["generated"]>1 else None
        groups[r["run"], r["group"]].append(r)
    require(all(len(s) == 1 for s in identity.values()), "Cross-engine input mismatch")
    waves = []
    seen = set()
    for w in windows:
        require(w["run"] in configs, "Unrecognized worker")
        require(all(configs[w["run"]][field] == w[field] for field in ("engine","k","job","trial")),
                "Mismatched launch metadata")
        pts = groups.pop((w["run"], w["group"]))
        require(all(all(t[k] == w[k] for k in ("trial", "k", "engine", "phase", "c", "named"))
                    for t in pts), "Mismatched wave metadata")
        key = w["engine"], w["k"], w["phase"], w["label"], w["trial"]
        require(key not in seen, f"Duplicate trial {key}")
        seen.add(key)
        waves.append(wave(w, pts))
    require(not groups, "Extra requests")
    return runs, waves, requests


def charges(waves):
    by = {(x["engine"], x["k"], x["trial"], x["phase"]): x for x in waves}
    costs = []
    for w in waves:
        if w["phase"] not in ("shared", "shared_anon"):
            continue
        arm, k, i = key = (w["engine"], w["k"], w["trial"])
        register = "register" if k == 512 and w["phase"] == "shared" else "first"
        prep = by[key + (register,)]
        require(prep["run"] == w["run"], "No matching registration")
        normal = by.get(key + ("first",))
        private = by.get(key + ("independent",))
        total = prep["wall_s"] + w["wall_s"]
        costs.append(dict(engine=arm, k=k, phase=w["phase"], trial=i,
                          owner_outputs=prep["generated"], owner_s=prep["wall_s"],
                          shared_s=w["wall_s"], with_owner_s=total, with_owner_tps=w["generated"]/total,
                          with_256_s=normal["wall_s"] + w["wall_s"] if normal else None,
                          independent_s=private["wall_s"] if private else None,
                          independent_over_owner=private["wall_s"]/total if private else None))
    return costs


METRICS = ("prompt", "new", "cached", "reuse_pct", "generated", "prefill_tps", "decode_tps",
           "individual_tps", "individual_min", "individual_max", "total_tps", "first_s", "mean_s",
           "last_s", "bodies", "mean_body_s", "first_body_s", "last_body_s", "wall_s",
           "peak_gib", "peak_rss_gib", "mean_reason_tokens", "mean_answer_tokens", "mean_after_eot", "mean_chars", "all_stream_s",
           "all_native_stream_s", "active_peak", "pending_peak", "stream_peak", "native_peak",
           "post_span_ms", "submission_span_ms")
COSTS = ("owner_s", "shared_s", "with_owner_s", "with_owner_tps", "with_256_s",
         "independent_s", "independent_over_owner")


def grouped(rows, metrics):
    buckets = defaultdict(list)
    for x in rows:
        buckets[x["k"], x["phase"], x["engine"]].append(x)
    out = []
    for (k, phase, arm), values in sorted(buckets.items(), key=lambda p:
                                          (p[0][0], p[0][1], ORDER[p[0][2]])):
        r = dict(k=k, phase=phase, engine=arm, n=len(values),
                 trials=len({v["trial"] for v in values}))
        for name in metrics:
            samples = nonempty(v[name] for v in values)
            r[name + "_n"] = len(samples)
            for suffix, q in (("min", 0), ("q1", .25), ("median", .5), ("q3", .75), ("max", 1)):
                r[name + "_" + suffix] = quantile(samples, q) if samples else None
        if metrics == METRICS:
            for field in ("bodies", "natural_stop", "finish_length", "correct_words", "questions", "quoted_questions", "c"):
                r["total_" + field] = sum(x[field] for x in values)
        out.append(r)
    return out


def summarize(root, target):
    runs, waves, requests = compute(root)
    costs = charges(waves)
    rollup = grouped(waves, METRICS)
    cost_summary = grouped(costs, COSTS)
    for name, rows in (("waves", waves), ("individual", requests), ("summary", rollup),
                       ("charges", costs), ("charge_summary", cost_summary)):
        table(target / (name + ".csv"), rows)
    return runs, waves, requests, rollup, cost_summary

