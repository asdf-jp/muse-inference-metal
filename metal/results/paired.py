"""Use trials as units. Pair identical questions and seeds, never individual response fragments."""
from collections import defaultdict
from statistics import median
from .tables import charges, nonempty, require, table

PAIRS = [("official", "exact"), ("official", "turbo"), ("exact", "turbo")]
TIME = ("first_s", "mean_s", "last_s", "wall_s", "peak_gib")
RATE = ("prefill_tps", "decode_tps", "individual_tps", "total_tps")
KEY = ("k", "phase", "label", "trial")


def compare(waves, requests, target):
    billed = {(x["engine"], x["k"], x["phase"], x["trial"]): x for x in charges(waves)}
    sets = defaultdict(dict)
    payloads = defaultdict(dict)
    for r in requests:
        key = tuple(r[v] for v in KEY)
        payloads[key, r["engine"]][r["index"]] = r
    for w in waves:
        k = tuple(w[v] for v in KEY)
        sets[k][w["engine"]] = w
    pairs, rollup = [], []
    ratios = defaultdict(list)
    for k, arms in sorted(sets.items()):
        for base, other in PAIRS:
            if base not in arms or other not in arms:
                continue
            a, b = arms[base], arms[other]
            left, right = payloads[k, base], payloads[k, other]
            require(left.keys() == right.keys(), "Unmatched users")
            for i in left:
                for field in ("seed", "request_sha", "prompt_sha", "limit", "natural"):
                    require(left[i][field] == right[i][field], "Pair differs in " + field)
            def matches(*fields):
                return sum(all(left[i][f] == right[i][f] for f in fields) for i in left)
            row = dict(zip(KEY, k))
            row.update(reference=base, variant=other, n=len(left),
                       same_cache=matches("new", "cached"), same_ids=matches("id_sha"),
                       same_fields=matches("reasoning_sha", "answer_sha", "finish"),
                       both_body=int(a["bodies"] == a["c"] and b["bodies"] == b["c"]))
            for metric in ("with_owner_s", "with_256_s"):
                if k[1] in ("shared", "shared_anon"):
                    x, y = (billed[e, k[0], k[1], k[3]][metric] for e in (base, other))
                    row[metric + "_ratio"] = x / y if x and y else None
                else:
                    row[metric + "_ratio"] = None
            for metric in TIME + RATE:
                x, y = a[metric], b[metric]
                row[metric+"_ratio"] = (x/y if metric in TIME else y/x) if x and y else None
            row["mean_body_s_ratio"] = a["mean_body_s"]/b["mean_body_s"] if row["both_body"] else None
            pairs.append(row)
            ratios[k[0], k[1], base, other].append(row)
    for (k, phase, base, other), rows in sorted(ratios.items()):
        out = dict(k=k, phase=phase, reference=base, variant=other, waves=len(rows))
        for field in ("n", "same_cache", "same_ids", "same_fields", "both_body"):
            out[field] = sum(r[field] for r in rows)
        for field in TIME + RATE + ("mean_body_s", "with_owner_s", "with_256_s"):
            vals = nonempty(v[field+"_ratio"] for v in rows)
            out[field + "_n"] = len(vals)
            out[field + "_wins"] = sum(x > 1 for x in vals)
            for name, fn in (("min", min), ("median", median), ("max", max)):
                out[field+"_"+name] = fn(vals) if vals else None
        rollup.append(out)
    table(target/"pairs.csv", pairs)
    table(target/"ratios.csv", rollup)
    return rollup


def full_check(runs, waves, requests):
    from bench.schedule import schedule
    expected = {key.replace(":", "-") for key in schedule("all")}
    actual = {r["run"] for r in runs}
    require(expected == actual, f"Incomplete run manifest: {sorted(expected ^ actual)}")
    labels = defaultdict(list)
    counts = defaultdict(list)
    for w in waves:
        labels[w["run"]].append(w["phase"])
        counts[w["k"], w["phase"], w["engine"]].append(w["trial"])
    for run in runs:
        job, k = run["job"], run["k"]
        stock_long = k == 512 and run["engine"] == "official"
        expected = {
            "rp": ["rp"] * 4,
            "solo": ["first", "repeat"],
            "shared": (["register", "shared"] if stock_long else
                       ["first", "repeat", "shared_anon" if k == 512 else "shared"]),
            "register": ["register", "shared"],
            "private": ["independent", "personal"]
        }[job]
        require(labels[run["run"]] == expected, "Incomplete " + run["run"])
        ctx = 786432 if stock_long else 327680 if run["engine"] == "official" else 1048576
        require((run["context"], run["keep"], run["capture"]) ==
                (ctx, 1 if stock_long else 8, int(stock_long)), "Launch config")
    for (k, phase, engine), trials in counts.items():
        expected = (list(range(3))*4 if phase == "rp" else [0]
                    if k == 512 and phase in ("independent", "personal") else list(range(5)))
        require(sorted(trials) == sorted(expected), "Repetition count")
    for engine in ("official", "exact", "turbo"):
        block = [r for r in requests if r["engine"] == engine and r["k"] == 512
                 and r["phase"] == "shared"]
        require(len(block) == len({r["seed"] for r in block}) ==
                len({r["prompt_sha"] for r in block}) == 40, "Repeated question or seed")
    payloads = defaultdict(dict)
    for r in requests:
        k = r["k"]
        c = 8 if r["phase"] in ("shared", "shared_anon", "independent", "personal") else 1
        require(r["c"] == c, "Wrong cohort")
        require(r["named"] == int(k == 512 and c == 8 and r["phase"] != "shared_anon"),
                "Wrong session type")
        if r["phase"] != "rp":
            payloads[r["engine"], k, r["trial"], r["index"]][r["phase"]] = r
    for arms in payloads.values():
        for a, b in (("shared", "shared_anon"), ("shared", "independent"),
                     ("independent", "personal")):
            if a in arms and b in arms:
                require(arms[a]["seed"] == arms[b]["seed"], "Different seed")
                require((arms[a]["prompt_sha"] == arms[b]["prompt_sha"]) == (b != "independent"),
                        "Shared source mismatch")
    print("Verified full campaign and paired inputs")
