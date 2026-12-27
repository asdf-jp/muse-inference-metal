"""Replay the 23 one-slot low controls. Synthetic tool calls are never executed."""
import argparse
import asyncio
import json
from pathlib import Path

from bench.client import issue
from bench.fixtures import encode, sha
from bench.low import SECTIONS, groups, history
from bench.verify import csv_out
from bench.worker import exclusive, server
from regress import responses
from scripts.core import DEFAULT_WORK, check_python, model, read, save, stock


def inspect(folder, kind, section):
    old=history(kind)
    # Look up by label, not seed. The last tool call deliberately repeats a seed.
    checked=responses(folder)
    results={}
    for line in (folder/"groups.jsonl").read_text().splitlines():
        g=json.loads(line)
        label=g["label"]
        req,=g["requests"]
        if g["c"]!=1:
            raise ValueError("Expected single-reader history")
        entry=checked[label,req["index"]]
        prev=old[label]
        if req["request_sha"]!=prev["req"] or str(req["seed"])!=prev["seed"] or label in results:
            raise ValueError("Request mismatch or duplicate")
        results[label]=dict(
            engine=kind, reference=kind, section=section, label=label, seed=req["seed"],
            prompt=req["usage"]["prompt_tokens"], cached=entry["cache"], n=len(entry["ids"]),
            request_sha=entry["request"], prompt_sha=entry["prompt"], id_sha=sha(encode(entry["ids"])),
            reason_sha=entry["reason"], body_sha=entry["body"], tool_sha=entry["tools"],
            finish=entry["finish"], visible_chars=req["text_chars"],
            call_correct=req.get("correct_call",""), call_only=req["text_chars"]==0 if section=="tools" else "")
        a=results[label]
        a["matches_archive"]=int(
            a["id_sha"]==prev["id_sha"] and a["n"]==int(prev["total"]) and a["cached"]==int(prev["cached"])
            and a["finish"]==prev["finish"] and a["prompt"]==int(prev["prompt"])
            and a["visible_chars"]==int(prev["body_chars"]))
    if list(results)!=[k for k,r in old.items() if r["section"]==section]:
        raise ValueError("Incomplete archive replay")
    return results,checked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=DEFAULT_WORK)
    p.add_argument("--models",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--section",choices=SECTIONS,help="Only one section. Default runs all four.")
    p.add_argument("--include-turbo",action="store_true")
    a=p.parse_args()
    check_python()
    stock()
    work=a.work.expanduser().resolve()
    pte=model((a.models or work/"models").expanduser().resolve())
    out=a.out.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=False)
    profiles=("official","exact","turbo") if a.include_turbo else ("official","exact")
    records=[]
    hashes={}
    with exclusive(work):
        for section in ([a.section] if a.section else SECTIONS):
            plan=groups(section)
            for kind in profiles:
                run=out/f"{section}-{kind}"
                run.mkdir()
                with server(run,work,kind,pte,1048576,1,1,estimate=52) as addr:
                    asyncio.run(issue(addr,run,plan))
                started,stopped=read(run/"server.json"),read(run/"stop.json")
                if not stopped["stopped"] or hashes.setdefault(kind,started["executable"])!=started["executable"]:
                    raise ValueError("Worker failed to stop or changed during experiment")
                by,result=inspect(run,kind,section)
                if kind=="official":
                    source=result
                if result.keys()!=source.keys():
                    raise ValueError("Request keys changed")
                for key, row in result.items():
                    ref=source[key]
                    if row["request"]!=ref["request"] or row["prompt"]!=ref["prompt"]:
                        raise ValueError("Different input bytes")
                    by[key[0]].update(same_ids=int(ref["ids"]==row["ids"]),
                                      same_fields=int(all(ref[k]==row[k] for k in ref if k!="ids")))
                records.extend(by.values())
                print(section,kind,"matching archived ID/length/status/cache records",
                      sum(r["matches_archive"] for r in by.values()),"/",len(by),flush=True)
    csv_out(out,"replay.csv",records)
    save(out/"workers.json",hashes)
    errors=[(r["engine"],r["label"]) for r in records if not r["matches_archive"]
            or (r["engine"]=="exact" and not (r["same_fields"] and r["same_ids"]))]
    if errors:
        raise ValueError(("Inspect the replay CSV",errors))
    print("Replayed",len(records)//len(profiles),"requests per runtime.")


if __name__=="__main__":
    main()
