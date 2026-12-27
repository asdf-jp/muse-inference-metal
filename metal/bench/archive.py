"""Reconstruct the historical xhigh request bodies locally, using only synthetic inputs.

Run python -m bench.archive to hash them all. There is no model load or HTTP.
The CSV supplies the scheduling groups, sampling parameters, output limits and seeds.
"""
import argparse
import csv
import hashlib
import json
from itertools import groupby
import random

from .fixtures import TAIL, fit, request, sha, voyage, encode
from .low import EN, inventory_tasks
from .roleplay import ROLES
from scripts.core import PROJECT

MANIFEST = PROJECT/"docs"/"data"/"compatibility"/"legacy.csv"
LENGTHS = ("final8","final8e","final32","final128","final256","final512","final1m")


def metadata():
    with MANIFEST.open(encoding="utf-8") as f:
        return {key:list(rows) for key,rows in groupby(csv.DictReader(f),key=lambda r:r["trial"])}


def edits():
    stem=voyage(8457,0,651138)
    note="\nDay 12: The rain began after lunch. We recorded the ship’s position by the red light.\n"
    extra=stem+note*32+"\nこの新しい情報を踏まえて航海日誌の続きを書いてください。"
    return [stem,stem,extra,extra,stem+note*18+"日英の併記で。",stem,
            stem[:-12]+"英語で応答してください。",stem,stem+note*9,stem+note*121,stem+note*17]


def length_inputs(name,n):
    lang=int(name in ("final8e","final32","final256"))
    text=voyage(n,lang,958037+LENGTHS.index(name),EN if lang else TAIL)
    if name=="final1m":
        a=text+"\n当直者「まだ霧は晴れません。港の灯が見えました」"
        b=a[:-8]+"近くから船のベルが聞こえます」"
        c=b+"\n続きは必ず日本語で。"
        from .fixtures import ids, OVERHEAD
        last=c+" sea"*(1048576-64-OVERHEAD-len(ids(c)))
    else:
        a=text+("\nDetails at the next port: the blue flag was lowered. Send the pilot before dusk."
                if lang else "\n引継ぎ「東の浅瀬に船がいます。青い旗が降りる前に伝えてください」")
        b=a+("\nDay 6. On duty." if lang else "\n灯台守の当直交代。")*85
        last=b[:-17]+("\nEnd with their next observation." if lang else "\n交代は夜明けの前に。")
    return [text,text,text,a,b,last]


def tasks(section):
    rng=random.Random(430911+section*745)
    if section==0:
        for role,obj,word,theme in ROLES:
            user=(f"あの話を聞かせて。{theme}が知りたいな。180字程度の日本語で、私が渡した品の名前と"
                  f"「{word}」をどちらもそのまま入れてください。私の行動や台詞は書かず、最後は私への質問で全角の？を末尾に。")
            system=f"あなたは{role}です。時々訪ねてくる客の私と、役になりきって話してください。景色や音の描写を交えてください。"
            messages=[dict(role="system",content=system),
                      dict(role="user",content=f"約束していた「{obj}」だよ。受け取って。"),
                      dict(role="assistant",content="ありがとう。これを見ると思い出すことがあります。"),
                      dict(role="user",content=user)]
            yield user,dict(messages=messages)
    elif section==1:
        lines=[f'記録{k:03}｜{rng.choice(["灯台","橋","川辺","駅前"])}｜管理番号{rng.randrange(1000,9999)}｜担当{rng.choice(["吉野","橘","上川","村瀬"])}'
               for k in range(1,49)]
        yield "\n".join(lines)+"\n\n記録012から記録019の8行を区切り記号も含めてそのまま抜き出してください。空行、説明、引用記号、Markdownは不要です。",{}
        for n,at in ((8192,20),(32768,832)):
            tag=f"CX-{rng.randrange(7050,9719)}"
            value=f"T{rng.randrange(1300,9800)}-{rng.randrange(201,750)}"
            entries=[f"棚{j:05d} 伝票{rng.randrange(13000,69000)} 受付番号DX-{rng.randrange(1001,9999)} 部品T{rng.randrange(1200,9987)}-{rng.randrange(101,774)}\n"
                     for j in range(n//12)]
            entries[at]=f"棚{at:05d} 伝票50121 受付番号{tag} 部品{value}\n"
            prefix="倉庫の控え。部品の番号を確認してください。\n"+"".join(entries)
            tail=f"\n登録済みの受付番号{tag}に対応する部品番号だけを半角で1つ答えてください。先頭のTを含め、ラベルや句読点は不要です。"
            yield fit(prefix,tail,n),{}
        lines=[f'Trip {k:02} | west dock | {rng.randrange(11,79)} crates | {rng.choice(["low","high"])} tide' for k in range(1,21)]
        yield "\n".join(lines)+"\n\nChange west to east on every line and dock to pier on Trip 07 only. Preserve everything else. Return all twenty lines without fences or explanation.",{}
    elif section==2:
        for name in ("price_04","price_09"):
            code="\n\n".join(f"def price_{j:02}(costs):\n    shipping = {rng.randrange(6,99)}\n    return max(costs) + shipping"
                             for j in range(1,12))
            yield f"次のPythonファイルの {name} 関数だけ max(costs) を min(costs) に置き換え、他の文字・空白・改行を保ったファイル全体を返してください。説明、Markdownの囲みや前後の空行は不要です。\n\n"+code,{}
        seats=rng.randrange(31,97)
        yield f"確定した会場名は白樺、座席は当初案の120から{seats}に変更。屋外で開催と決まった。JSONオブジェクトだけを出力。キーは venue（会場名の文字列）、seats（座席数の整数）、indoor（屋内ならtrue、屋外ならfalse）。",{}
        boxes=[dict(id=101+j,count=rng.randrange(2,23)) for j in range(5)]
        yield encode(boxes).decode()+"\nReturn only the records with even id values, in the same order and with the two original fields and types. Wrap the result in a JSON object with keys rows (array) and total (sum of their counts). No markdown.",{}
    elif section==3:
        for i,(_,[(meta,raw)]) in enumerate(inventory_tasks()):
            if i==4:
                break
            data=json.loads(raw)
            text=data["messages"][0]["content"].rsplit("\n資料ここまで。\n",1)[1]
            yield text,dict(tools=data["tools"],tool_choice="auto",expected=meta["expected_call"])
    else:
        raise ValueError("Unknown archive section")


def fixture_texts(series,rows):
    n,cap=int(rows[0]["prompt"]),int(rows[0]["exact_cap"])
    if series in LENGTHS:
        return length_inputs(series,n)
    if series=="pageEdge":
        return edits()
    if series=="decEdge":
        short=voyage(2047,1,37045,EN)
        return [short,short,voyage(5600,0,37049)]
    if series in ("modes","single"):
        group=3541 if series=="single" else 70013
        return [voyage(n,0,group)]*(len(rows)//2)+[voyage(n,1,group,EN)]*(len(rows)//2)
    if series in ("finalshare","finallong"):
        text=voyage(n,0,173961+n+cap)
        return [text]*(1+cap*2)+[
            text+chr(65+i)+"\n航海日誌に追記。白い旗が見えます。"+" ship"*(8*i) for i in range(cap)]
    if series=="finalind":
        inputs=[]
        for i in range(cap):
            text=voyage(n,i,853006+cap,EN if i%2 else TAIL)
            inputs.append(fit(chr(65+i)+"\n"+text,text[-143:],n))
        return inputs
    raise ValueError(series)


def groups(trial):
    rows=metadata()[trial]
    series=rows[0]["series"]
    natural=series.startswith("practice")
    if natural:
        inputs=list(tasks(int(series[8])))
    else:
        inputs=[(text,{}) for text in fixture_texts(series,rows)]
    schedule=[]
    for r,(text,extra) in zip(rows,inputs,strict=True):
        options=dict(temperature=float(r["temperature"]),top_p=float(r["top_p"]),top_k=int(r["top_k"]),
                     reasoning_effort="xhigh")
        wave=int(r["wave"])
        if wave==len(schedule):
            schedule.append((r["label"],[]))
        label,items=schedule[-1]
        if wave!=len(schedule)-1 or r["label"]!=label:
            raise ValueError("Invalid archive order")
        call=extra.pop("expected",None)
        meta,raw=request(int(r["prompt"]),text,int(r["seed"]),index=len(items),limit=int(r["max_tokens"]),
                         natural=natural,**options,**extra)
        if sha(raw)!=r["request_sha"]:
            raise ValueError((trial,wave,r["seed"],"HTTP payload differs from archive"))
        if call:
            meta["expected_call"]=call
        meta["archive_sampling"]=options
        meta["archive_trial"]=trial
        if r["label"] in ("independent","branch"):
            meta["archive_delay_ms"]=len(items)*18
        items.append((meta,raw))
    if [len(g) for _,g in schedule for _ in g]!=[int(r["exact_c"]) for r in rows]:
        raise ValueError("Incorrect number of clients")
    return schedule


def check_history(trial, reference, draws):
    """Cross-check the new ordinary baseline and the old raw-row digest chain."""
    panel=[]
    for r in metadata()[trial]:
        seed=int(r["seed"])
        a=reference[seed]
        h=hashlib.sha256()
        for i in range(len(a["ids"])):
            h.update(bytes.fromhex(draws[seed,a["prompt"]+i]["sha256"]))
        equal=(a["request_sha"]==r["request_sha"] and a["id_sha"]==r["id_sha"] and
               a["cached"]==int(r["cached"]) and a["prompt"]==int(r["prompt"]) and
               a["finish"]==r["finish"] and len(a["ids"])==int(r["ids"]))
        panel.append(dict(trial=trial,seed=seed,same_free=int(equal),
                          same_rows=int(h.hexdigest()==r["score_digest_chain"]),
                          archive_chain=r["score_digest_chain"],replay_chain=h.hexdigest()))
    return panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",choices=tuple(metadata()),help="Check just one trial ID")
    args=p.parse_args()
    count=0
    hashes=set()
    for name in ([args.trial] if args.trial else metadata()):
        replay=groups(name)
        digests=[sha(raw) for _,entries in replay for meta,raw in entries]
        hashes.update(digests)
        print(name,len(digests),"matching request bodies")
        count+=len(digests)
    print(count,"verified HTTP bodies,",len(hashes),"distinct. No inference.")


if __name__=="__main__":
    main()
