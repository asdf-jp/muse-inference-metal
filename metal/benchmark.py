"""Launch a single synthetic workload or a serial list of cases on one Mac."""
import argparse
import asyncio
import json
from pathlib import Path
import traceback

from bench.client import issue, utc
from bench.fixtures import SAMPLING, common, first, ids, OVERHEAD, request, wave
from bench.worker import exclusive, server
from scripts.core import DEFAULT_WORK, PROJECT, check_python, digest, model, read, save, stock


def descriptor(key):
    try:
        engine, length, job, serial = key.split(":")
        k, trial = int(length), int(serial)
    except ValueError:
        raise ValueError("Use engine:K:job:trial, e.g. turbo:512:shared:0") from None
    if (engine not in ("official", "exact", "turbo") or k not in (8, 64, 512)
            or job not in ("solo", "shared", "private", "register", "rp")
            or not 0 <= trial < 5 or (job == "rp" and k != 8)):
        raise ValueError(f"Unknown benchmark case: {key}")
    return engine, k, job, trial


def make_groups(engine, k, job, trial):
    stock_long = engine == "official" and k == 512
    # For the primary, one-token registration and the long private control,
    # keep all eight user IDs identical across engines. The extra 256-token
    # registration on custom engines exercises the anonymous cache path.
    named = stock_long or (k == 512 and job in ("register", "private"))
    if job == "rp":
        from bench.roleplay import scenes
        return scenes(trial)
    if job == "private":
        independent = wave(k, trial, shared=False, named=named, batch=trial)
        return [("independent", independent), ("personal", independent)]
    # Anchor each trial on the same long document. The per-process cold seed
    # and the eight questions and seeds vary across trials. Trial 0 reproduces
    # the original request bytes for the 2026-12 low evaluation.
    if len(ids(common(k))) + OVERHEAD != k*1024:
        raise ValueError("Invalid base length")
    initial = first(k, register=True) if job == "register" or (stock_long and job == "shared") else None
    if initial is not None:
        groups = [("register", initial)]
    else:
        seed0 = first(k)[0][0]["seed"] + trial * 50000
        groups = [(name, [request(k*1024, common(k), seed0 + add)])
                  for name, add in (("first", 0), ("repeat", 103))]
    if job != "solo":
        groups.append(("shared", wave(k, trial, named=named)))
    return groups


def capacity(engine, k, job):
    if engine == "official" and k == 512:
        return dict(context=786432, cap=8, keep=1, capture=True, estimate=136)
    ctx = 327680 if engine == "official" else 1048576
    return dict(context=ctx, cap=8, keep=8, capture=False, estimate=85 if k == 512 else 50)


def inspect_result(out, k, job):
    raw = [json.loads(s) for s in (out / "wire.jsonl").read_text().splitlines()]
    for s in (out / "groups.jsonl").read_text().splitlines():
        group = json.loads(s)
        c = group["c"]
        part, raw = raw[:c], raw[c:]
        if job == "rp":
            continue
        target = {"register": 0, "first": 0, "repeat": k*1024 - 1, "shared": k*1024 - 13,
                  "independent": 0, "personal": k*1024 - 1}[group["label"]]
        actual = [r["reused_prompt_tokens"] for r in part]
        if actual != [target]*c:
            raise ValueError(f"Unexpected cache behavior in {group['label']}: {actual}, expected {target}")
    if raw:
        raise ValueError("Extra worker messages")


def run_case(work, out, pte, case):
    engine, k, job, trial = case
    slots = capacity(engine, k, job)
    groups = make_groups(*case)
    folder = out / f"{engine}-{k}-{job}-{trial}"
    folder.mkdir()
    payloads = {name: [r["request_sha"] for r, b in records] for name, records in groups}
    src = [PROJECT / "benchmark.py", *sorted((PROJECT / "bench").glob("*.py"))]
    save(folder / "plan.json", dict(engine=engine, k=k, job=job, trial=trial, utc=utc(),
                                     slots=slots, sampling=SAMPLING, request_sha=payloads,
                                     code={str(f.relative_to(PROJECT)): digest(f) for f in src}))
    try:
        print(utc(), folder.name, "loading", flush=True)
        with server(folder, work, engine, pte, **slots) as base:
            asyncio.run(issue(base, folder, groups))
        stopped = read(folder / "stop.json")
        if not stopped["stopped"] or stopped["errors"]:
            raise RuntimeError("Worker did not exit cleanly")
        inspect_result(folder, k, job)
        save(folder / "complete.json", dict(utc=utc(), cache_valid=True))
        print(utc(), folder.name, "validated", flush=True)
    except BaseException as exc:
        save(folder / "failure.json", dict(utc=utc(), exception=repr(exc), details=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Private local directory for raw measurements")
    parser.add_argument("cases", nargs="*", type=descriptor, help="engine:K:job:trial")
    parser.add_argument("--set", choices=("warm512", "solo512", "short", "private512", "natural", "all"))
    parser.add_argument("--resume", action="store_true", help="Skip complete, validated cases in an unchanged setup")
    args = parser.parse_args()
    if bool(args.set) == bool(args.cases):
        parser.error("Give either one --set or one or more individual cases")
    if args.set:
        from bench.schedule import schedule
        args.cases = [descriptor(key) for key in schedule(args.set)]
    work, out = args.work.resolve(), args.out.resolve()
    check_python()
    stock()
    pte = model((args.models or work / "models").resolve())
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    if len(set(args.cases)) != len(args.cases):
        parser.error("Use each case only once in an output directory")
    with exclusive(work):
        for case in args.cases:
            folder = out / "-".join(map(str, case))
            if args.resume and (folder / "complete.json").exists():
                from bench.worker import package
                from scripts.core import WORKER
                config = read(folder / "server.json")
                if (not read(folder / "stop.json")["stopped"]
                        or digest(package(work, case[0]) / "_native" / WORKER) != config["executable"]):
                    raise ValueError(f"Cannot resume from {folder}")
                expected = {label: [x["request_sha"] for x, _ in items]
                            for label, items in make_groups(*case)}
                if expected != read(folder / "plan.json")["request_sha"]:
                    raise ValueError(f"Requests changed in {folder}")
                inspect_result(folder, case[1], case[2])
                print("Already verified", folder.name, flush=True)
                continue
            run_case(work, out, pte, case)


if __name__ == "__main__":
    main()
