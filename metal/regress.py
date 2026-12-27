"""Compare a clean build to a trusted local baseline or the locked official wheel."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from scripts.core import (DEFAULT_WORK, WORKER, checked, check_python, model, read, save, stock)
from bench.worker import server, exclusive
from bench.client import issue
from bench.fixtures import common, first, request, wave, voyage, encode, sha


def cases(cap, long):
    groups = [("first", first(8)), ("repeat", first(8, repeat=True))]
    if cap == 8:
        groups.append(("shared", wave(8, 0)))
    else:
        groups.append(("edit", [wave(8, 0)[0]]))
        code = voyage(2048, 1, 47021, "\nWrite a Python function to check for missing log entries.")
        groups += [("code", [request(2048, code, 17204, limit=128)]),
                   ("natural", [request(None, "あなたは灯台守です。『白い帆』を含む二文で船長を港へ案内してください。",
                                        72109, limit=2048, natural=True)])]
    if long:
        groups += [("long", [request(131072, common(128), 993410, limit=128)]),
                   ("long-repeat", [request(131072, common(128), 993411, limit=128)])]
        if cap == 8:
            groups.append(("long-shared", wave(128, 2)))
    return groups


def responses(folder):
    entries = [json.loads(x) for x in (folder / "wire.jsonl").read_text().splitlines()]
    result = {}
    for line in (folder / "groups.jsonl").read_text().splitlines():
        group = json.loads(line)
        c = group["c"]
        info = {w["seed"]: w for w in entries[:c]}
        entries = entries[c:]
        for r in group["requests"]:
            key = group["label"], r["index"]
            w = info[r["seed"]]
            result[key] = dict(request=r["request_sha"], prompt=w["prompt_sha"], ids=w["ids"],
                               reason=r["reason_sha"], body=r["text_sha"], tools=r["tool_sha"],
                               finish=r["finish"], cache=w["reused_prompt_tokens"])
    if entries:
        raise ValueError("Unexpected wire rows")
    return result


def compare(before, after):
    a, b = responses(before), responses(after)
    if a.keys() != b.keys() or not a:
        raise ValueError("Different request sets")
    records = []
    for k, row in a.items():
        now = b[k]
        ids, other = row["ids"], now["ids"]
        diff = next((i for i, (x, y) in enumerate(zip(ids, other)) if x != y),
                    None if len(ids) == len(other) else min(len(ids), len(other)))
        same = {key: row[key] == now[key] for key in row}
        records.append(dict(case=k[0], index=k[1], n=len(ids), request=row["request"],
                            ref=sha(encode(ids)), result=sha(encode(other)), first_diff=diff,
                            match=all(same.values()), same=same))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--models", type=Path)
    p.add_argument("--variant", choices=("exact", "turbo"), default="exact")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, choices=(1, 8), default=1)
    p.add_argument("--long", action="store_true")
    p.add_argument("--baseline", type=Path, help="Trusted frozen muse_inference package for the same variant")
    p.add_argument("--sha256", help="Expected native worker hash of that local baseline")
    args = p.parse_args()
    check_python()
    stock()
    work, out = args.work.resolve(), args.out.resolve()
    pte = model((args.models or work / "models").resolve())
    baseline = args.baseline.resolve() if args.baseline else None
    if baseline:
        if not args.sha256 or baseline.name != "muse_inference":
            p.error("Pass a trusted frozen muse_inference directory and its --sha256")
        checked(baseline / "_native" / WORKER, args.sha256)
    elif args.variant != "exact":
        p.error("Turbo is not expected to match the official wheel. Use a trusted frozen Turbo baseline.")
    out.mkdir(parents=True)
    workload = cases(args.cap, args.long)
    with exclusive(work):
        for name, kind, prior in (("before", args.variant if baseline else "official", baseline),
                                  ("after", args.variant, None)):
            path = out / name
            path.mkdir()
            context = 327680 if kind == "official" and args.cap == 8 else 1048576
            with server(path, work, kind, pte, context, args.cap, args.cap,
                        frozen=prior, estimate=80 if args.long else 40) as base:
                asyncio.run(issue(base, path, workload))
    result = compare(out / "before", out / "after")
    save(out / "diff.json", result)
    print("All fields matched", sum(r["match"] for r in result), "/", len(result))
    print("Generated ID sequences matched", sum(r["same"]["ids"] for r in result), "/", len(result))
    if not all(r["match"] for r in result):
        print("See", out / "diff.json")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

