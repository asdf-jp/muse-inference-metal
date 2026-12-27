"""Synthetic one-slot requests used for the earlier 23-request low check."""
import csv
import json
from pathlib import Path
import random

from scripts.core import PROJECT
from .fixtures import common, encode, ids, request, sha, tokenizer, voyage
from .roleplay import scenes

SECTIONS = ("ja", "en", "rp", "tools")
EN = "\nUsing these notes as background, write a 3000 word adventure novel in English. Begin immediately.\nChapter One\nThe ship"


def history(arm):
    with (PROJECT/"docs/data/history/solo.csv").open(encoding="utf-8") as f:
        return {r["label"]:r for r in csv.DictReader(f) if r["arm"]==arm}


def inventory_tasks():
    # These definitions describe fictional functions. No function is executed.
    def schema(name, item):
        return dict(type="function",function=dict(
            name=name,description=item+"の在庫を調べる。倉庫番号warehouseと資材コードcodeで検索。",
            parameters=dict(type="object",properties=dict(warehouse=dict(type="integer"),code=dict(type="string")),
                            required=["warehouse","code"],additionalProperties=False)))
    tools=[schema("check_cloth","布地"),schema("check_spool","糸巻き")]
    source = voyage(131072,0,324)
    days = "\n".join(x for x in source.splitlines() if x.startswith("Day ") and x.endswith("."))
    notes = tokenizer().decode(ids(days)[:65536])
    for batch in (1,2):
        rng = random.Random(430911+3*745)
        for i in range(4):
            item,name = ("布地","check_cloth") if i%2 else ("糸巻き","check_spool")
            first = rng.randrange(1,4)+i
            code = f'BOX-{rng.randrange(401,971)}-{rng.choice("QRTL")}'
            revised = rng.randrange(8,13)+i
            question = (f"{first}番倉庫の{item}、資材コードは{code}です。在庫を確認してください。"
                        f"倉庫番号は{revised}番に訂正します。訂正後の倉庫に対する照会を1回だけ呼び出し、本文は書かずに待ってください。")
            text = "無関係の気象資料です。\n"+notes+"\n\n資料ここまで。\n"+question
            meta,raw = request(None,text,83972+349*(batch+1)+i,natural=True,limit=8192,tools=tools,tool_choice="auto")
            meta["expected_call"]=[name,dict(warehouse=revised,code=code)]
            yield f"tool{i+1}-{batch}",[(meta,raw)]
    yield "tool4-retry",[(meta,raw)]


def groups(section):
    if section in ("ja","en"):
        text = common(8) if section=="ja" else voyage(8192,1,958038,EN)
        base = 31920070+1003*(section=="en")
        items = [(section+"-"+label,[request(8192,text,base+delta,limit=limit)])
                 for label,delta,limit in (("cold",0,256),("repeat",103,256),("warm1",206,160),
                                            ("warm2",207,160),("warm3",208,160))]
    elif section=="rp":
        items=scenes(0)
    elif section=="tools":
        items=list(inventory_tasks())
    else:
        raise ValueError(section)
    official=history("official")
    if [k for k,_ in items]!=[k for k,r in official.items() if r["section"]==section]:
        raise ValueError("Request order changed")
    for k,[(meta,raw)] in items:
        if sha(raw)!=official[k]["req"] or meta["seed"]!=int(official[k]["seed"]):
            raise ValueError("Request differs from the recorded one: "+k)
    return items


def inspect_calls(pieces, expected):
    # The server assigns fresh call IDs. Exclude just that transport field from
    # the stream digest. Count correctness separately from byte agreement.
    clean = [{k:v for k,v in part.items() if k!="id"} for part in pieces]
    digest = sha(encode(clean))
    if not clean or any(d.get("index",0)!=0 or d.get("type","function")!="function" for d in clean):
        return digest, False
    if len({d["id"] for d in pieces if d.get("id")})>1:
        return digest, False
    def unique(pairs):
        if len({key for key,_ in pairs}) != len(pairs):
            raise ValueError("Repeated argument")
        return dict(pairs)
    name="".join(d.get("function",{}).get("name","") for d in clean)
    args="".join(d.get("function",{}).get("arguments","") for d in clean)
    try:
        data=json.loads(args,object_pairs_hook=unique)
    except ValueError:
        return digest, False
    return digest, (name == expected[0] and data == expected[1] and type(data["warehouse"]) is int)

