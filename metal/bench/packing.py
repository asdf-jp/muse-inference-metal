"""Re-create prompt-call sizes for the paired eight-slot launch controls.

Run after verify_scores.py. Preserve a failing diagnostic run for this analysis.
Only numeric metadata about the synthetic prompts and call layout is exported.
Native events and HTTP payloads stay local.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from .verify import csv_out, records


def table(p):
    with p.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def shapes(folder,rows):
    """Group per-session input slices with their following decoder call."""
    calls=[]
    pending=[]
    count=defaultdict(int)
    serial=0
    with (folder/"events.csv").open(encoding="utf-8",newline="") as f:
        for event in csv.DictReader(f):
            if event["stage"]=="input":
                pending.append(tuple(int(event[k]) for k in ("seed","position","n","rows")))
            if event["stage"]!="prompt":
                continue
            serial+=1
            n,outputs,slices=map(int,(event["n"],event["a"],event["b"]))
            if (not pending or len(pending)!=slices or n!=sum(x[2] for x in pending)
                    or outputs!=sum(x[3] for x in pending) or int(event["seed"])!=pending[0][0]):
                raise ValueError("Missing or unaligned text slices")
            offset=0
            for seed,pos,length,produces in pending:
                r=rows[seed]
                if pos<r["prompt"]:
                    if pos!=r["cached"]+count[seed] or pos+length>r["prompt"]:
                        raise ValueError("Bad absolute prompt position")
                    count[seed]+=length
                    calls.append(dict(call=serial,rows=n,slices=slices,selected=outputs,
                                      seed=seed,position=pos,offset=offset,length=length,last=produces))
                offset+=length
            pending=[]
    if pending or any(r["cached"]+count[s]!=r["prompt"] for s,r in rows.items()):
        raise ValueError("Incomplete input coverage")
    return calls


def extract(folder):
    meta=json.loads((folder/"plan.json").read_text())
    suite=meta["suite"]
    if suite not in ("bridge","serial","boundary"):
        raise ValueError("Use a bridge, serial or boundary control")
    panel=table(folder/"fixed.csv")
    by={(r["run"],int(r["seed"])):r for r in panel}
    def draws(run):
        return {(int(r["seed"]),int(r["position"])):r for r in table(folder/run/"draws.csv")}
    reference=draws("ref-trace")
    data=[]
    for run in ("ref-trace","rc8-d8-trace","rc8-d1-trace","exact-trace"):
        path=folder/run
        entries=records(path)
        sampled=draws(run)
        wire=[json.loads(line) for line in (path/"wire.jsonl").read_text().splitlines()]
        order={w["seed"]:i for i,w in enumerate(sorted(wire,key=lambda w:w["submitted"]))}
        for record in shapes(path,entries):
            seed=record["seed"]
            r=entries[seed]
            if run!="ref-trace" and (run,seed) not in by:
                raise ValueError("Missing associated comparison")
            delta={field:"" for field in ("first_changed","ref_score_rows","ref_row","score_rows","row")}
            if run!="ref-trace" and record["last"]:
                change=by[run,seed]["first_score_diff"]
                if change!="":
                    key=seed,r["prompt"]+int(change)
                    a,b=reference[key],sampled[key]
                    if a["sha256"]==b["sha256"]:
                        raise ValueError("Unexpected divergence marker")
                    delta.update(first_changed=change,ref_score_rows=a["rows"],ref_row=a["row"],
                                 score_rows=b["rows"],row=b["row"])
            data.append(dict(suite=suite,run=run,c=r["c"],label=r["label"],index=r["index"],submitted_rank=order[seed],
                             cached=r["cached"],prompt=r["prompt"],**record,**delta))
    return data


def arrivals(path,label,run):
    responses=records(path)
    selected=sorted((json.loads(line) for line in (path/"wire.jsonl").read_text().splitlines()),
                    key=lambda item:item["submitted"])
    rows=[]
    for rank,item in enumerate(selected):
        s=item["seed"]
        r=responses[s]
        rows.append(dict(suite=label,run=run,submitted_rank=rank,seed=s,index=r["index"],label=r["label"],
                         c=r["c"],request_sha=r["request_sha"],prompt_sha=r["prompt_sha"],
                         cached=r["cached"],id_sha=r["id_sha"]))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="New output CSV file")
    p.add_argument("--order",type=Path,help="Also export send ranks from the worker client")
    p.add_argument("--same-cap",type=Path,help="Include the earlier regress.py --cap 8 folder in --order")
    p.add_argument("controls",nargs="+",type=Path)
    args=p.parse_args()
    if args.same_cap and not args.order:
        p.error("--same-cap requires --order")
    rows=[row for folder in args.controls for row in extract(folder)]
    if args.order:
        order=[]
        if args.same_cap:
            for run in ("before","after"):
                order.extend(arrivals(args.same_cap/run,"ordinary8",run))
        for folder in args.controls:
            meta=json.loads((folder/"plan.json").read_text())
            for run in meta["runs"]:
                name=run["name"]
                order.extend(arrivals(folder/name,meta["suite"],name))
        csv_out(args.order.parent,args.order.name,order)
    csv_out(args.out.parent,args.out.name,rows)
    print("Verified",len(rows),"input slices")


if __name__=="__main__":
    main()
