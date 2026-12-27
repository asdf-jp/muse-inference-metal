"""Recompute compatibility counts from the supplied tables, without running a model.

These checks cross-reference the saved digests and counters. Reproduce the raw
comparison with verify_scores.py, replay_low.py or regress.py.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from statistics import mean
from collections import defaultdict
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent / "docs" / "data"
VOCAB = 202048
MEASURED_KEY = ("k","phase","trial","label","index","seed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, *names):
    by = {}
    for r in rows:
        key = tuple(r[name] for name in names)
        require(key not in by, f"Duplicate record: {key}")
        by[key] = r
    return by


def split(rows, *names):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[name] for name in names)].append(r)
    return by


def read(file):
    with file.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    require(records and all(None not in row and None not in row.values() for row in records),
            f"Bad table: {file.name}")
    for row in records:
        for field, value in row.items():
            if field.endswith("_sha") or field in ("worker","metallib","req","chain","ref_chain","score_digest_chain"):
                require(re.fullmatch("[0-9a-f]{64}", value), f"Bad digest: {file.name} {field}")
    return records


def total(rows, name):
    return sum(int(r[name]) for r in rows)


def turbo_numerics(root=DATA):
    """Compare archived Exact and Turbo score samples."""
    rows=read(root/"history"/"turbo-numerics.csv")
    unique(rows,"size","seed","position")
    sizes={k[0]:len(g) for k,g in split(rows,"size").items()}
    require(sizes=={"8K":428,"64K":428,"128K":709,"256K":733,"512K":396,"1M":392}, "Missing score rows")
    for r in rows:
        require(all(r[k] in ("0","1") for k in
                    ("row_equal","same_argmax","same_draw","same_replayed_draw","same_turbo_draw")),
                "Invalid Turbo indicators")
        require(0<=float(r["tv"])<=1 and 0<=float(r["overlap64"])<=1
                and all(math.isfinite(float(r[k])) for k in ("kl","abs_max","rms")), "Invalid distances")
    panel={k:total(rows,k) for k in ("row_equal","same_argmax","same_draw","same_replayed_draw","same_turbo_draw")}
    for k in ("tv","overlap64","kl"):
        panel[k]=mean(float(r[k]) for r in rows)
    panel["positions"]=len(rows)
    return panel


def agree(row):
    same = row["id_sha"] == row["ref_sha"]
    require(same == (row["ids_equal"] == "1") == (not row["first_diff"]), "Free ID disagreement")
    if same:
        require(row["n_ref"] == row["n"], "Matching ID digest with different lengths")
    else:
        require(0 <= int(row["first_diff"]) <= min(int(row["n"]), int(row["n_ref"])), "Bad first index")
    return same


def fields(row):
    return (all(row[k] == "1" for k in ("reason_equal","body_equal","tools_equal"))
            and row["finish_ref"] == row["finish"] and row["cached_ref"] == row["cached"])


def mismatch_ranges(s, n):
    indices = []
    for piece in s.split():
        bounds = piece.split("..")
        require(len(bounds) <= 2, "Too many endpoints")
        a,b = int(bounds[0]),int(bounds[-1])
        require(0 <= a <= b < n and (not indices or indices[-1] < a), "Overlapping or invalid range")
        indices.extend(range(a,b+1))
    return indices


def chunk_sizes(s):
    sizes=[]
    for token in s.split():
        count,_,size = token.rpartition("x")
        a,b = int(count or 1),int(size)
        require(0 < a <= 1048576 and 0 < b <= 512, "Impossible block")
        sizes.extend([b]*a)
    return sizes


def compare_runs(runs, requests):
    """Check ordinary output arrays and export offsets, never the sequences."""
    byarm=split(read(requests),"engine")
    arrays={}
    for rows in byarm.values():
        for (tag,),panel in split(rows,"run").items():
            require(Path(tag).name==tag and tag not in ("",".",".."),"Bad run name")
            with (runs/tag/"wire.jsonl").open(encoding="utf-8") as f:
                queue=[json.loads(line) for line in f]
            for (g,),group in sorted(split(panel,"group").items(),key=lambda x:int(x[0][0])):
                selected,queue=queue[:len(group)],queue[len(group):]
                wires=unique(selected,"seed")
                for row in group:
                    wire=wires.pop((int(row["seed"]),))
                    ids=wire["ids"]
                    digest=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
                    require(len(ids)==int(row["generated"]) and digest==wire["id_sha"]==row["id_sha"]
                            and row["prompt_sha"]==wire["prompt_sha"]
                            and int(row["cached"])==wire["reused_prompt_tokens"],"Incorrect raw wire match")
                    arrays[tag,g,row["seed"]]=ids
            require(not queue,"Extra completions")
    def get(r):
        return arrays[r["run"],r["group"],r["seed"]]
    anchor=unique(byarm["official",],*MEASURED_KEY)
    result=[]
    for arm in ("exact","turbo"):
        candidate=unique(byarm[arm,],*MEASURED_KEY)
        for key,a in anchor.items():
            b=candidate[key]
            require(all(a[f]==b[f] for f in ("request_sha","prompt_sha","cached","prompt")), "Unmatched input")
            left,right=get(a),get(b)
            common=next((i for i,(u,v) in enumerate(zip(left,right)) if u!=v),min(len(left),len(right)))
            result.append(dict(engine=arm,**dict(zip(MEASURED_KEY,key)),ref_run=a["run"],run=b["run"],
                               ref_sha=a["id_sha"],id_sha=b["id_sha"],n_ref=len(left),n=len(right),
                               equal=int(left==right),prefix_ids=common,
                               first_diff="" if left==right else common))
    require(result,"No pairs to compare")
    return result


def fixed_check(r, free):
    n=int(r["positions"])
    require(n==int(free["n_ref"]) and int(r["bytes_per_side"])==n*VOCAB*4, "Bad score size")
    require(all(r[k]==free[k] for k in ("c","label","index","prompt","seed")), "Trace paired with wrong run")
    require(r["first_free_diff"]==free["first_diff"], "Free first divergence changed")
    for metric in ("score","draw"):
        diff=mismatch_ranges(r[metric+"_mismatch"],n)
        first=str(diff[0]) if diff else ""
        require(len(diff)==n-int(r[metric+"_equal"]) and r["first_"+metric+"_diff"]==first, "Bad match count")
        if metric=="score":
            require((not diff)==(r["fp32_ref_sha"]==r["fp32_sha"])==(r["ref_chain"]==r["chain"]),
                    "Score digests contradict the full-row comparison")
        else:
            require((first==free["first_diff"])==(r["same_divergence"]=="1"), "Bad divergence flag")
    require(0 <= int(r["multi_owner_rows"]) <= n, "Invalid joined count")
    for prefix,suffix in (("ref_","_ref"),("","")):
        sizes=chunk_sizes(r[prefix+"chunks"])
        require(len(sizes)==int(r[prefix+"blocks"]) and
                sum(sizes)==int(free["prompt"])-int(free["cached"+suffix]), "Bad chunk coverage")
        require(max(sizes)==int(r["ref_max" if prefix else "chunk_max"]), "Wrong block maximum")
    if r["same_chunks"]=="1":
        require(r["chunks"]==r["ref_chunks"], "Wrong shared block claim")


def control_evidence(path, direct, traces):
    order=read(path/"order.csv")
    calls=read(path/"calls.csv")
    at=unique(order,"suite","run","seed")
    byrun=split(order,"suite","run")
    panels=unique(traces,"suite","run","seed")
    require(len(byrun)==29 and len(order)==290,"Incomplete scheduler experiments")
    for (suite,run),rows in byrun.items():
        require(sorted(int(r["submitted_rank"]) for r in rows)==list(range(10)),"Bad submission order")
        if suite=="ordinary8":
            continue
        for row in rows:
            match="rc1" if run.endswith("-trace") else run
            ref=direct[suite+"-8",match,row["seed"]]
            require(all(row[k]==ref[k] for k in ("request_sha","prompt_sha","cached","id_sha","label","index")),
                    "Scheduler control input or forced output changed")
    for (suite,run,seed),items in split(calls,"suite","run","seed").items():
        r=at[suite,run,seed]
        require(all(x["submitted_rank"]==r["submitted_rank"] and int(x["offset"])+int(x["length"])<=int(x["rows"])
                    for x in items),"Incorrect call shape or rank")
        require(sum(int(x["length"]) for x in items)==int(items[0]["prompt"])-int(r["cached"])
                and sum(int(x["last"]) for x in items)==1 and items[-1]["last"]=="1","Bad prompt slices")
        if run=="ref-trace":
            continue
        p=panels[suite+"-8",run,seed]
        require([int(x["length"]) for x in items]==chunk_sizes(p["chunks"]),"Incorrect trace partition")
        x=items[-1]
        require(x["first_changed"]==p["first_score_diff"],"Bad first change locator")
        if x["first_changed"]!="":
            require(int(x["row"])<int(x["score_rows"]) and int(x["ref_row"])<int(x["ref_score_rows"])
                    and x["score_rows"] in p["model_rows"].split(),"Bad logit shape")
    require(len(split(calls,"suite","run","seed"))==120,"Missing control traces")
    for previous,current in (("before","rc8"),("after","exact")):
        same=0
        for a in byrun["ordinary8",previous]:
            b=at["bridge",current,a["seed"]]
            require(all(a[k]==b[k] for k in ("request_sha","prompt_sha","cached","label","index")),
                    "Ordinary repeat was not the same request")
            same+=int(a["id_sha"]==b["id_sha"])
        require(same==(3 if previous=="before" else 10),"Recorded free repeat result changed")
    for name in ("rc1","rc8","rc8-d1","rc8-d8","exact"):
        for a in byrun["bridge",name]:
            b=at["serial",name,a["seed"]]
            require(all(a[k]==b[k] for k in ("request_sha","prompt_sha","cached","label","index")),
                    "Serial and simultaneous controls do not have the same inputs")


def summarize(root=DATA):
    out=[]
    path=root/"compatibility"
    def add(test, ref, target, rows, matches, nref, n, *,
            scored="", scores="", draws="", joined="", http="", details=""):
        require(0 <= matches <= len(rows) and nref > 0 and n > 0, "Bad summary")
        out.append(dict(test=test, reference=ref, candidate=target, requests=len(rows),
                        identical_request_bodies=http, same_id_sequences=matches,
                        ref_ids=nref, candidate_ids=n, fixed_positions=scored,
                        fp32_rows_equal=scores, draws_equal=draws, rows_over_eight=joined, note=details))
    legacy=read(path/"legacy.csv")
    historical=unique(legacy,"trial","seed")
    retraced=set()
    for r in legacy:
        require(r["official_cap"]==r["keep"]=="1" and int(r["prompt"])==int(r["cached"])+int(r["new"]),
                "Wrong legacy cache metadata")
        require(r["free_equal"]=="1" and r["draw_equal"]==r["full_equal"]==r["ids"], "Wrong legacy claim")
    for (cap,),rows in split(legacy,"exact_cap").items():
        n=total(rows,"ids")
        add("archive-xhigh-cap"+cap,"rc6/1","exact/"+cap,rows,total(rows,"free_equal"),n,n,
            scored=n,scores=total(rows,"full_equal"),draws=total(rows,"draw_equal"),joined=total(rows,"packed"),
            details="Archived sequences and observer scores")
    require(len(legacy)==306 and total(legacy,"ids")==71551, "Incomplete historical evidence")

    old=read(root/"history/solo.csv")
    by=unique(old,"arm","label")
    first=[r for r in old if r["arm"]=="official"]
    require(len(first)==23 and len(by)==69,"Incomplete solo record")
    for tag in ("exact","turbo"):
        b=[by[tag,r["label"]] for r in first]
        for a,c in zip(first,b):
            require(all(a[k]==c[k] for k in ("seed","limit","req","prompt","cached")), "Unpaired historical solo")
        add("archive-low","rc6/1",tag+"/1",b,sum(a["id_sha"]==c["id_sha"] for a,c in zip(first,b)),
            total(first,"total"),total(b,"total"),http=len(b),details="Separate ID replay")
    workers=unique(read(path/"workers.csv"),"suite","run")
    provenance=json.loads((root/"review-builds.json").read_text())
    old_builds=json.loads((path/"legacy-builds.json").read_text())
    known={name:provenance[name]["worker"] for name in ("exact","turbo")}
    observers=json.loads((path/"observers.json").read_text())
    known.update({name:observers[name]["worker"] for name in ("test-exact","test-reference")})
    known["official"]=old_builds["official"]["muse_glimmer_batching_worker"]
    for r in workers.values():
        require(known[r["kind"]]==r["worker"], "Worker hash changed")
        expected={**provenance,**observers}.get(r["kind"],{}).get("metallib",old_builds["official"]["mlx.metallib"])
        require(r["metallib"]==expected,"Unexpected Metal library")
        strength="512" if r["suite"].startswith("restore-") else "8"
        require(r["strength"]==strength and r["stopped"]=="1" and r["dflash"]=="7",
                "Wrong worker configuration")
    require(len(known)==len(set(known.values()))==5, "Unexpected worker identity")
    def record_check(suite,run,rows):
        worker=workers.pop((suite,run))
        require(len(rows)==int(worker["requests"]) and total(rows,"n")==int(worker["tokens"]),
                f"Wrong record count: {suite} {run}")
        return worker
    replay=read(path/"replay.csv")
    ids=unique(replay,"engine","label")
    for (section,engine),rows in split(replay,"section","engine").items():
        w=record_check("low23",section+"-"+engine,rows)
        require(w["cap"]==w["keep"]=="1" and w["kind"]==engine,"Not a solo replay")
    for engine in ("official","exact","turbo"):
        rows=[r for r in replay if r["engine"]==engine]
        require(len(rows)==23,"Incomplete archived request replay")
        for r in rows:
            a=ids["official",r["label"]]
            require(r["reference"]==engine, "Mismatched archived variant")
            b=by[engine,r["label"]]
            require(all(a[k]==r[k] for k in ("seed","request_sha","prompt_sha","prompt")), "Mismatched replay")
            require((a["id_sha"]==r["id_sha"])==(r["same_ids"]=="1"), "Replay agreement changed")
            require(all(a[k]==r[k] for k in ("reason_sha","body_sha","tool_sha","finish","cached"))==
                    (r["same_fields"]=="1"), "Different replay fields")
            require(r["matches_archive"]=="1" and b["req"]==r["request_sha"] and b["id_sha"]==r["id_sha"]
                    and b["cached"]==r["cached"] and b["total"]==r["n"], "Replay differs from archive")
        if engine!="official":
            add("replay-low","rc6/1",engine+"/1",rows,total(rows,"same_ids"),total(first,"total"),
                total(rows,"n"),http=len(rows),details="Normal binaries, generated IDs")
    for (suite,),rows in split(read(path/"regress.csv"),"suite").items():
        base=workers.pop((suite,"before"))
        w=record_check(suite,"after",rows)
        require(int(base["requests"])==len(rows) and int(base["tokens"])==total(rows,"n_ref"), "Bad reference")
        add(suite,"rc6/"+base["cap"],"exact/"+w["cap"],rows,sum(agree(r) for r in rows),
            total(rows,"n_ref"),total(rows,"n"),http=len(rows),details="Ordinary workers only")

    normal=read(path/"ordinary.csv")
    traces=read(path/"fixed.csv")
    direct=unique(normal,"suite","run","seed")
    control_evidence(path,direct,traces)
    remaining=unique(traces,"suite","run","seed")
    for (suite,run),rows in split(normal,"suite","run").items():
        w=record_check(suite,run,rows)
        require(all(w[k]==r[k] for r in rows for k in ("kind","cap","keep","decodes")), "Worker mismatch")
        for r in rows:
            ref=direct[suite,"rc1",r["seed"]]
            require(r["ref_sha"]==ref["id_sha"] and all(r[k]==ref[k] for k in
                    ("request_sha","prompt_sha","index","label","cached_ref","prompt","n_ref")), "Wrong reference")
        if run=="rc1":
            record_check(suite,"ref-trace",rows)
            continue
        matches=sum(agree(r) for r in rows)
        nominal="rc6/8" if run=="rc8" else run+"/"+w["cap"]
        kws={}
        if run!="rc8":
            key=run+"-trace"
            trace_worker=workers.pop((suite,key))
            panel=[]
            for row in rows:
                r=remaining.pop((suite,key,row["seed"]))
                fixed_check(r,row)
                panel.append(r)
            n=total(panel,"positions")
            require(n==int(trace_worker["tokens"]) and len(panel)==int(trace_worker["requests"]), "Trace coverage")
            require(all(w[k]==trace_worker[k] for k in ("cap","keep","context","decodes","strength")),
                    "Trace settings differ")
            if suite.startswith("restore-"):
                require(run=="exact" and w["keep"]=="1","Wrong historical candidate")
                for free,trace in zip(rows,panel):
                    trial=suite.removeprefix("restore-")
                    key=(trial,trace["seed"])
                    previous=historical[key]
                    require(previous["request_sha"]==free["request_sha"]
                            and previous["id_sha"]==free["ref_sha"]==free["id_sha"]
                            and previous["score_digest_chain"]==trace["ref_chain"]==trace["chain"]
                            and previous["ids"]==free["n"] and previous["max_tokens"]!= ""
                            and previous["cached"]==free["cached"] and previous["prompt"]==free["prompt"]
                            and previous["finish"]==free["finish"] and previous["exact_c"]==free["c"]
                            and previous["exact_cap"]==w["cap"], f"Historical discrepancy: {key}")
                    retraced.add(key)
            kws=dict(scored=n,scores=total(panel,"score_equal"),draws=total(panel,"draw_equal"),
                     joined=total(panel,"multi_owner_rows"))
        if run=="exact" or (run=="rc8-d1" and suite!="bridge-8"):
            require(all(agree(r) and fields(r) for r in rows) and kws["scores"]==kws["draws"]==kws["scored"],
                    f"Inspect compatibility mismatch: {suite} {run}")
        if run=="rc8-d1" and suite=="bridge-8":
            require(all(agree(r)==(r["c"]=="1") for r in rows),"Eight-slot arrival control changed")
        if run=="rc8-d8":
            for r in rows:
                stock=direct[suite,"rc8",r["seed"]]
                require(all(r[k]==stock[k] for k in ("id_sha","prompt_sha","cached","finish")), "D8 control failure")
        add(suite,"rc6/1",nominal,rows,matches,total(rows,"n_ref"),total(rows,"n"),
            http=len(rows),details="Ordered cap-one reference",**kws)
    require(not remaining and not workers,"Unpaired controls or worker records")
    require(retraced==historical.keys(),"Missing historical replays")

    diffs=unique(read(path/"measured-differences.csv"),"engine",*MEASURED_KEY)
    for folder in ("history", "measured"):
        old=folder=="history"
        raw=read(root/folder/"requests.csv")
        byarm=split(raw,"engine")
        keys=("k","phase","index","seed") if old else MEASURED_KEY
        refs=unique(byarm["official",],*keys)
        require(len(refs)==(78 if old else 343),"Unexpected eight-slot campaign")
        for target in ("exact", "turbo"):
            cand=unique(byarm[target,],*keys)
            require(all(cand[x]["phase"]=="shared_anon" for x in cand.keys()-refs.keys()),"Unpaired panel")
            panels=defaultdict(list)
            for key,a in refs.items():
                b=cand[key]
                require(all(a[f]==b[f] for f in ("seed","prompt","prompt_sha","new","cached")), "Input difference")
                if not old:
                    require(a["request_sha"]==b["request_sha"], "HTTP payload changed")
                    d=diffs.pop((target,*key))
                    require((a["run"],b["run"],a["id_sha"],b["id_sha"],a["generated"],b["generated"])==
                            (d["ref_run"],d["run"],d["ref_sha"],d["id_sha"],d["n_ref"],d["n"]),
                            "Incorrect divergence join")
                    same=d["ref_sha"]==d["id_sha"]
                    require((d["equal"]=="1")==same and (d["first_diff"]=="")==same
                            and (d["n_ref"] if same else d["first_diff"])==d["prefix_ids"]
                            and 0<=int(d["prefix_ids"])<=min(int(d["n"]),int(d["n_ref"])),
                            "Bad first free difference")
                else:
                    require((a["named"]==b["named"])==(a["request_sha"]==b["request_sha"]),
                            "Unexpected historical request difference")
                label="fixed-"+a["k"] if a["phase"] not in ("rp","register") else a["phase"]
                panels[label].append((a,b))
            for label,pairs in sorted(panels.items()):
                a,b=zip(*pairs)
                add(folder+"-"+label,"rc6/8",target+"/8",a,
                    sum(x["id_sha"]==y["id_sha"] for x,y in pairs),total(a,"generated"),total(b,"generated"),
                    http=sum(x["request_sha"]==y["request_sha"] for x,y in pairs),
                    details="Matched prompt and seed. Archived digest" if old else "Direct free ID array comparison")
    require(not diffs,"Unused divergence rows")
    return out


def render(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="Write the CSV to a new file instead of checking the supplied summary")
    p.add_argument("--runs",type=Path,help="Compare a complete timing campaign's raw ID arrays instead of the summaries")
    p.add_argument("--requests",type=Path,help="requests.csv for --runs, defaults to the bundled campaign")
    args=p.parse_args()
    if args.runs:
        rows=compare_runs(args.runs,args.requests or DATA/"measured"/"requests.csv")
        if args.out:
            with args.out.open("x",encoding="utf-8",newline="") as f:
                f.write(render(rows))
        else:
            stored=(DATA/"compatibility"/"measured-differences.csv").read_text(encoding="utf-8")
            require(render(rows)==stored,"Divergence file differs")
        print(len(rows),"pairs compared")
        return
    if args.requests:
        p.error("--requests requires --runs")
    print("Historical Turbo control",json.dumps(turbo_numerics(),sort_keys=True))
    rows=summarize()
    result=render(rows)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as f:
            f.write(result)
    else:
        require(result==(DATA/"compatibility"/"summary.csv").read_text(encoding="utf-8"),
                "Recomputed file differs from the supplied summary")
    print(f"{'Panel':<24} {'Reference':<11} {'Candidate':<14} {'ID sequences':>12} {'FP32 rows':>14} {'Draws':>14}")
    for r in rows:
        def count(col, denom):
            return f"{r[col]}/{r[denom]}" if r[denom]!="" else "-"
        print(f"{r['test']:<24} {r['reference']:<11} {r['candidate']:<14} "
              f"{count('same_id_sequences','requests'):>12} {count('fp32_rows_equal','fixed_positions'):>14} "
              f"{count('draws_equal','fixed_positions'):>14}")


if __name__=="__main__":
    main()
