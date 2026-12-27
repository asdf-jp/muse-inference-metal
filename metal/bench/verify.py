"""Ordinary official outputs supply the history. Observation is never used for timing."""
import asyncio
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import tempfile

from scripts.core import WORKER, digest, model, read, save
from .client import issue, validate
from .fixtures import encode, first, request, sha, voyage, wave
from .worker import exclusive, package, server

VOCAB = 202048
WIDTH = VOCAB * 4


@dataclass(frozen=True)
class Run:
    name: str
    kind: str
    cap: int
    keep: int
    decode_control: int | None = None

    @property
    def instrumented(self):
        return self.kind.startswith("test-")


def plan(suite, k, trial=None):
    if suite == "archive":
        from .archive import groups as historic, metadata
        if trial not in metadata():
            raise ValueError("Choose a trial from the trial column of docs/data/compatibility/legacy.csv")
        groups = historic(trial)
    elif suite == "single":
        from regress import cases
        groups = cases(1, False)
    elif suite in ("shared", "bridge", "serial"):
        groups = [("first", first(k)), ("repeat", first(k, repeat=True)),
                  ("shared", wave(k, 0))]
        if suite=="serial":
            # Keep the native eight-slot control unchanged. Only the HTTP
            # dispatch pattern is different from the bridge experiment.
            groups=arrange(groups,1)
    elif suite == "independent":
        groups = [("private", wave(8, 4, shared=False, batch=15))]
    elif suite == "boundary":
        # Each request has its own new input, sent alone with prefix storage off.
        sizes = (480, 504, 505, 510, 511, 512, 513, 1008, 1022, 8192)
        groups = [(f"n{n}", [request(n, voyage(n, i, 83205), 974120+n, limit=128)])
                  for i, n in enumerate(sizes)]
    else:
        raise ValueError(suite)
    seeds = [meta["seed"] for _, items in groups for meta, _ in items]
    if len(set(seeds)) != len(seeds):
        raise ValueError("The native observer requires a unique seed per request")
    if suite in ("boundary","bridge","serial"):
        # Hold context and storage fixed across slot counts for these two controls.
        keep = 0 if suite == "boundary" else 8
        runs = [
            Run("rc1", "official", 1, keep),
            Run("rc8", "official", 8, keep),
            Run("rc8-d8", "official", 8, keep, 8),
            Run("rc8-d1", "official", 8, keep, 1),
            Run("exact", "exact", 8, keep),
            Run("ref-trace", "test-reference", 1, keep),
            Run("rc8-d8-trace", "test-reference", 8, keep, 8),
            Run("rc8-d1-trace", "test-reference", 8, keep, 1),
            Run("exact-trace", "test-exact", 8, keep),
        ]
        return groups, runs, 327680
    if suite == "archive":
        cap = max(len(items) for _,items in groups)
        return groups, [Run("rc1","official",1,1), Run("exact","exact",cap,1),
                        Run("ref-trace","test-reference",1,1),
                        Run("exact-trace","test-exact",cap,1)], 1048576
    cap = 1 if suite == "single" else 8
    storage = suite != "independent"
    return groups, [Run("rc1", "official", 1, int(storage)), Run("exact", "exact", cap, cap*storage),
                    Run("ref-trace", "test-reference", 1, int(storage)),
                    Run("exact-trace", "test-exact", cap, cap*storage)], 1048576


def arrange(groups, cap):
    if cap == 1:
        return [(label, [entry]) for label, entries in groups for entry in entries]
    if max(len(items) for _, items in groups) > cap:
        raise ValueError("Wave larger than slot count")
    return groups


def records(folder):
    wire = [json.loads(line) for line in (folder/"wire.jsonl").read_text().splitlines()]
    by = {w["seed"]:w for w in wire}
    if len(by) != len(wire):
        raise ValueError("Ambiguous trace seeds")
    rows = {}
    for line in (folder/"groups.jsonl").read_text().splitlines():
        group = json.loads(line)
        if len(group["requests"]) != group["c"]:
            raise ValueError("Incomplete HTTP group")
        for r in group["requests"]:
            seed = r["seed"]
            w = by.pop(seed)
            validate(r, w)
            if sha(encode(w["ids"])) != w["id_sha"]:
                raise ValueError("Broken ID digest")
            rows[seed] = dict(label=group["label"], index=r["index"], c=group["c"],
                              prompt=w["prompt_tokens"], cached=w["reused_prompt_tokens"],
                              request_sha=r["request_sha"], prompt_sha=w["prompt_sha"],
                              ids=w["ids"], id_sha=w["id_sha"], reason_sha=r["reason_sha"],
                              body_sha=r["text_sha"], tool_sha=r["tool_sha"], finish=r["finish"])
    if by or not rows:
        raise ValueError("Empty or extra worker responses")
    return rows


def check_requests(rows, groups):
    expected = [(m["seed"], m["request_sha"], label, m["index"], len(group))
                for label, group in groups for m, _ in group]
    if [(s,r["request_sha"],r["label"],r["index"],r["c"]) for s,r in rows.items()] != expected:
        raise ValueError("Request order or identity changed")


def difference(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                None if len(a)==len(b) else min(len(a),len(b)))


def ordinary(ref, candidate, run):
    if ref.keys() != candidate.keys():
        raise ValueError("Unexpected seed set")
    info = []
    for seed,a in ref.items():
        b = candidate[seed]
        for key in ("request_sha","prompt_sha","prompt","label","index"):
            if a[key] != b[key]:
                raise ValueError((seed, key, "different inputs"))
        first_diff = difference(a["ids"], b["ids"])
        info.append(dict(run=run.name, kind=run.kind, cap=run.cap, keep=run.keep,
                         decodes=run.decode_control or run.cap, c=b["c"], seed=seed,
                         label=b["label"], index=b["index"], prompt=b["prompt"],
                         request_sha=b["request_sha"], prompt_sha=b["prompt_sha"],
                         cached_ref=a["cached"], cached=b["cached"],
                         n_ref=len(a["ids"]), n=len(b["ids"]), ids_equal=int(first_diff is None),
                         ref_sha=a["id_sha"], id_sha=b["id_sha"], first_diff=first_diff,
                         reason_equal=int(a["reason_sha"]==b["reason_sha"]),
                         body_equal=int(a["body_sha"]==b["body_sha"]),
                         tools_equal=int(a["tool_sha"]==b["tool_sha"]),
                         finish_ref=a["finish"], finish=b["finish"]))
    return info


def agrees(r):
    return (r["ids_equal"] and r["reason_equal"] and r["body_equal"] and r["tools_equal"]
            and r["finish"]==r["finish_ref"] and r["cached"]==r["cached_ref"])


def teacher(rows, out):
    targets = {}
    for seed, r in rows.items():
        for i, token in enumerate(r["ids"]):
            key = seed, r["prompt"]+i
            if key in targets or not 0 <= token < VOCAB:
                raise ValueError((key,token))
            targets[key] = token
    if not targets:
        raise ValueError("No teacher output")
    with out.open("x") as f:
        for (s,pos), token in targets.items():
            print(s,pos,token,1,file=f)
    return targets


def draws(folder, path, targets):
    rows = {}
    with (folder/"draws.csv").open() as f:
        for row in csv.DictReader(f):
            r = {k:(int(v) if k!="sha256" else v) for k,v in row.items()}
            key = r["seed"],r["position"]
            if (key in rows or targets.get(key) != r["forced"] or not 0 <= r["draw"] < VOCAB
                    or not 0 <= r["row"] < r["rows"]):
                raise ValueError((key,"invalid draw"))
            rows[key] = r
    if (rows.keys() != targets.keys() or sorted(r["serial"] for r in rows.values()) != list(range(len(targets)))
            or path.stat().st_size != len(targets)*WIDTH):
        raise ValueError("Missing or repeated score rows")
    return rows


def load_row(f,r):
    data = os.pread(f.fileno(), WIDTH, r["serial"]*WIDTH)
    if len(data) != WIDTH or sha(data)!=r["sha256"]:
        raise ValueError("Raw score row failed its recorded checksum")
    return data


def input_chunks(folder, rows):
    """Reconstruct the actual unshared prefill, excluding later generated tokens."""
    blocks = {s:[] for s in rows}
    with (folder/"events.csv").open() as f:
        for r in csv.DictReader(f):
            if r["stage"] != "input":
                continue
            seed, pos, n = int(r["seed"]), int(r["position"]), int(r["n"])
            if pos < rows[seed]["prompt"]:
                blocks[seed].append((pos, n, r["hash"]))
    for s, items in blocks.items():
        pos = rows[s]["cached"]
        for offset,n,_ in items:
            if offset != pos or n <= 0:
                raise ValueError((s,"gap in prompt",offset,n,pos))
            pos+=n
        if pos != rows[s]["prompt"]:
            raise ValueError((s,"unaccounted prefill",pos,rows[s]["prompt"]))
    return blocks


def score_report(label, reference, observed, baseline, candidate, original):
    import numpy as np
    result = []
    path_a, rows_a, blocks_a = baseline
    path_b, rows_b, blocks_b = candidate
    with path_a.open("rb") as a, path_b.open("rb") as b:
        for seed, r in reference.items():
            ra,rb = blocks_a[seed],blocks_b[seed]
            first_bit = first_draw = None
            matches = draws_same = joined = 0
            left,right = hashlib.sha256(),hashlib.sha256()
            shapes = set()
            for i, token in enumerate(r["ids"]):
                key = seed, r["prompt"]+i
                x,y = rows_a[key],rows_b[key]
                if x["draw"]!=token:
                    raise ValueError((key,"observed reference disagrees with unmodified distribution wheel"))
                if x["draw"]==y["draw"]:
                    draws_same+=1
                elif first_draw is None:
                    first_draw=i
                lvec, rvec = load_row(a,x),load_row(b,y)
                if not np.isfinite(np.frombuffer(lvec, "<f4")).all() or not np.isfinite(np.frombuffer(rvec, "<f4")).all():
                    raise ValueError((key,"nonfinite score"))
                left.update(lvec)
                right.update(rvec)
                if lvec==rvec:
                    matches+=1
                elif first_bit is None:
                    first_bit=i
                shapes.add(y["rows"])
                joined+=int(y["rows"]>8)
            sizes = [v[1] for v in rb]
            expected = difference(r["ids"], original[seed]["ids"])
            result.append(dict(run=label, seed=seed, prompt=r["prompt"], label=r["label"],
                               index=r["index"], c=observed[seed]["c"], positions=len(r["ids"]),
                               bytes_per_side=len(r["ids"])*WIDTH, ref_blocks=len(ra),
                               ref_max=max(x[1] for x in ra), blocks=len(rb), chunk_max=max(sizes),
                               first_chunk=sizes[0], last_chunk=sizes[-1], same_chunks=int(ra==rb),
                               input_blocks_sha=sha(encode(rb)), multi_owner_rows=joined,
                               model_rows=" ".join(map(str,sorted(shapes))),
                               score_equal=matches, draw_equal=draws_same, first_score_diff=first_bit,
                               first_draw_diff=first_draw, first_free_diff=expected,
                               same_divergence=int(expected==first_draw),
                               fp32_ref_sha=left.hexdigest(), fp32_sha=right.hexdigest()))
    return result


def csv_out(folder, name, rows):
    with (folder/name).open("x", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def confirm_controls(out, free):
    for names in (("rc8-d8", "rc8-d1"), ("rc8-d8-trace", "rc8-d1-trace")):
        left,right = [read(out/name/"server.json") for name in names]
        def normalized(r):
            return [a for a in shlex.split(r["command"]) if not a.startswith("--max_decode_sequences=")]
        if (left["executable"]!=right["executable"] or left["metallib"]!=right["metallib"]
                or normalized(left)!=normalized(right)):
            raise ValueError("Unexpected difference in one-flag control")
    for row in free["rc8"]:
        seed = row["seed"]
        replay, = (r for r in free["rc8-d8"] if r["seed"]==seed)
        for name in ("request_sha","prompt_sha","id_sha","cached","finish"):
            if row[name]!=replay[name]:
                raise ValueError((seed,"control launcher did not reproduce stock CLI",name))


def verify(work, models, out, suite, k, trial=None):
    groups, runs, context = plan(suite,k,trial)
    archive = suite=="archive"
    if archive:
        from .archive import check_history
    estimate = 82 if k==512 else 48
    if archive:
        longest = max(meta["n"] for _,items in groups for meta,_ in items)
        estimate = 96 if longest>262144 or runs[1].cap>8 else 64
    pte = model(models)
    out.mkdir(parents=True, exist_ok=False)
    teacher_file = out/"history.txt"
    packages = {r.kind:package(work,r.kind) for r in runs}
    workers = {v:digest(d/"_native"/WORKER) for v,d in packages.items()}
    save(out/"plan.json",dict(suite=suite,k=None if archive else k,trial=trial,context=context,runs=[vars(r) for r in runs],
                              workers=workers, fixtures=[m for _,g in groups for m,_ in g]))
    failures = []
    fixed, free, free_results = {},{},{}
    ref = base_scores = targets = None
    with exclusive(work), tempfile.TemporaryDirectory(prefix="rows-",dir=out) as tmp:
        for run in runs:
            folder = out/run.name
            folder.mkdir()
            trace = None
            if run.instrumented:
                path = Path(tmp)/(run.name+".fp32")
                if shutil.disk_usage(out).free < len(targets)*WIDTH + 18*2**30:
                    raise OSError("Insufficient free disk space to validate score rows")
                trace = dict(OX_EVENTS=str(folder), OX_RAW=str(path), OX_TEACHER=str(teacher_file))
            dispatch = arrange(groups, run.cap)
            with server(folder, work, run.kind, pte, context, run.cap, run.keep,
                        trace=trace, estimate=estimate,
                        decode_control=run.decode_control) as addr:
                asyncio.run(issue(addr, folder, dispatch))
            if (not read(folder/"stop.json")["stopped"]
                    or read(folder/"server.json")["executable"] != workers[run.kind]):
                raise ValueError("Worker changed during comparison or failed to stop")
            result=records(folder)
            check_requests(result, dispatch)
            if not run.keep and any(r["cached"] for r in result.values()):
                raise ValueError("Unexpected prefix reuse")
            if run.name=="rc1":
                ref = result
                targets = teacher(ref, teacher_file)
            pairs = ordinary(ref,result,run)
            if not run.instrumented:
                free[run.name]=pairs
                free_results[run.name]=result
                count=sum(agrees(r) for r in pairs)
                print(run.name,"free matches",count,"/",len(pairs),flush=True)
                if count!=len(pairs) and run.name not in ("rc8","rc8-d8"):
                    failures.append(run.name)
                continue
            if not all(agrees(r) for r in pairs):
                raise ValueError((run.name,"teacher replay failed to emit the same fields, IDs or reuse"))
            data = path,draws(folder,path,targets),input_chunks(folder,result)
            if archive:
                history=check_history(trial,free_results["rc1"],data[1])
                csv_out(folder,"history_check.csv",history)
                if not all(r["same_free"] and r["same_rows"] for r in history):
                    failures.append(run.name+" vs archive")
            if run.name=="ref-trace":
                base_scores=data
                continue
            source = run.name.removesuffix("-trace")
            panel=score_report(run.name,ref,result,base_scores,data,free_results[source])
            fixed[run.name]=panel
            count=sum(r["score_equal"] for r in panel)
            drawn=sum(r["draw_equal"] for r in panel)
            print(run.name,"complete FP32 matches",count,"pre-override draws",drawn,
                  "/",len(targets),flush=True)
            if (count!=len(targets) or drawn!=len(targets)) and run.name!="rc8-d8-trace":
                failures.append(run.name)
            if not all(r["same_divergence"] for r in panel):
                failures.append(run.name+" first draw disagreement")
            # Only temporary files below our own unique directory are removed.
            path.unlink()
        if suite in ("boundary","bridge","serial"):
            try:
                confirm_controls(out,free)
            except ValueError as exc:
                # Preserve evidence even when timing causes two otherwise
                # identical scheduler launches to diverge. Keep the failure.
                failures.append(str(exc))
    csv_out(out,"ordinary.csv",[r for group in free.values() for r in group])
    csv_out(out,"fixed.csv",[r for group in fixed.values() for r in group])
    save(out/"summary.json",dict(suite=suite,k=None if archive else k,trial=trial,workers=workers,requests=len(ref),
                                  positions=len(targets),vocab=VOCAB,failures=failures,
                                  expected_comparisons=list(fixed)))
    if failures:
        raise ValueError(("Compatibility check failed",failures))
    print("Verified",suite,trial or k,len(targets),"positions per comparison",flush=True)

