"""Combine complete benchmark JSONL files from one configuration into timing CSV."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles


def read(stream):
    settings = None
    cases = defaultdict(list)
    totals = {}
    for line in stream:
        row = json.loads(line)
        if row["event"] == "ready" and settings is None:
            settings = row["settings"]
        elif row["event"] == "turn" and settings and not totals:
            turns = cases[row["case"]]
            if row["turn"] != len(turns) or row["decode_ids"] != row["generated"] - 1:
                raise ValueError("Missing or inconsistent turn")
            row.pop("text", None)
            turns.append(row)
        elif row["event"] == "summary" and row["group"] not in totals:
            totals[row["group"]] = row["turns"], row["decode_ids"]
        else:
            raise ValueError("Use one benchmark per file")
    groups = defaultdict(list)
    for case, rows in cases.items():
        if len(rows) != (2 if case == "en" else 5):
            raise ValueError("Incomplete conversation")
        name = "en" if case == "en" else "ja-" + case.split("-")[-1]
        groups[name].extend(rows)
        if name != "en":
            groups[name + "-free"].extend(rows[i] for i in (0, 1, 3))
    counted = {
        key: (len(rows), sum(row["decode_ids"] for row in rows)) for key, rows in groups.items()
    }
    if not cases or counted != totals:
        raise ValueError("Missing or inconsistent benchmark totals")
    return (settings, set(cases)), groups


def p90(values):
    if len(values) < 2:
        return values[0] if values else None
    return quantiles(values, n=10, method="inclusive")[8]


def summary(rows):
    """Aggregate elapsed times with their own numerators, including capped replies."""
    first = [r for r in rows if not r["turn"]]
    later = [r for r in rows if r["turn"]]
    second = [r for r in later if r["turn"] == 1]
    pair = [a["wall_s"] + b["wall_s"] for a, b in zip(first, second, strict=True)]

    def visible(group, scale):
        return [scale * r["body_s"] for r in group if r["body_s"] is not None]

    early = visible(first, 1)
    body = visible(later, 1000)
    ids = sum(r["decode_ids"] for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    calls = sum(r["calls"] for r in rows)
    initial = sum(r["prompt"] for r in first)
    checkpoint = sum(r["checkpoint_s"] for r in first)
    return dict(
        turns=len(rows),
        completed=sum(r["stop"] == "stop" for r in rows),
        decode_ids=ids,
        decode_s=seconds,
        rate=ids / seconds if seconds else None,
        ms_per_id=1000 * seconds / ids if ids else None,
        calls=calls,
        per_call=ids / calls if calls else None,
        ms_call=1000 * seconds / calls if calls else None,
        chars=sum(r["characters"] for r in rows),
        first_ids=initial,
        first_s=checkpoint,
        prefill=initial / checkpoint if checkpoint else None,
        ttft=mean(r["ttft_s"] for r in first),
        first_body=mean(early) if early else None,
        later_ttft_ms=1000 * median(r["ttft_s"] for r in later),
        body_ms=median(body) if body else None,
        body_p90_ms=p90(body),
        two_s=mean(pair),
        pair_p90_s=p90(pair),
        wall_s=sum(r["wall_s"] for r in rows),
        mlx_gib=max(r["peak"] for r in rows) / 2**30,
    )


def combine(paths):
    merged = defaultdict(list)
    identity = None
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            key, groups = read(stream)
        if identity is not None and identity != key:
            raise ValueError("Use identical settings, binaries and workloads for pooled timings")
        identity = key
        for group, rows in groups.items():
            merged[group].extend(rows)
    return [dict(group=name.removeprefix("ja-"), **summary(rows)) for name, rows in merged.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        result = combine(args.logs)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
