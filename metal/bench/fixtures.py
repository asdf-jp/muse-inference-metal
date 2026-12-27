"""Reproducible synthetic prompts. Text, seeds and sampling are independent of variant."""
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer
from scripts.core import stock

SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64, reasoning_effort="low")
OVERHEAD = 152
DATE = "2026-12-22"
TAIL = ("\n以上は過去の航海記録です。航海士と灯台守の対話を日本語で創作してください。"
        "あなたは灯台守です。船が港に戻るまでの手助けをしてください。"
        "航海士「ここから岸は見えますか？」\n灯台守「")
QUESTIONS = (
    ("浜港船島橋山岩塔", "は見えますか"),
    ("雲月海灯波星森川", "を探せますか"),
    ("村町街湖丘谷道家", "は遠いですか"),
    ("門城舟池湾陸砂駅", "に着きますか"),
    ("宿館里寺店林庭国", "へ戻れますか"),
)


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


@lru_cache(1)
def tokenizer():
    tok = Tokenizer.from_file(str(stock() / "tokenizers/glimmer_1_5/tokenizer.json"))
    tok.no_truncation()
    return tok


def ids(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


def fit(text, tail, n):
    size = n - OVERHEAD
    prefix = tokenizer().decode(ids(text)[:size-len(ids(tail))-5])
    for _ in range(8):
        delta = size - len(ids(prefix + tail))
        if not delta:
            return prefix + tail
        prefix = prefix + " sea" * delta if delta > 0 else tokenizer().decode(ids(prefix)[:delta])
    raise ValueError(f"Cannot reach {n} tokens")


def voyage(n, index, group, tail=TAIL):
    key = index + 1000 * group
    rng = random.Random(621 + key)
    heading = f"{key+100000} Coastal log, voyage {key}.\n"
    days = "".join(f"Day {i}: We sailed {rng.randrange(2,99)} miles past station {rng.randrange(211)}. "
                   f"The crew reported a temperature of {rng.randrange(8,27)} degrees and a steady "
                   f"wind from the {rng.choice(('north','south','east','west'))}.\n"
                   for i in range(n//24 + 10))
    return fit(heading + days, tail, n)


def request(n, text, seed, *, index=0, limit=256, natural=False, session=None, **extra):
    payload = dict(model="glimmer_1_5", messages=[dict(role="user", content=text)],
                   max_tokens=limit, ignore_eos=not natural, stream=True,
                   stream_options=dict(include_usage=True), chat_template_kwargs=dict(current_date=DATE),
                   seed=seed, **SAMPLING)
    if session:
        payload["session_id"] = session
    payload.update(extra)
    raw = encode(payload)
    return dict(n=n, index=index, seed=seed, limit=limit, natural=natural, session=session,
                input_sha=sha(encode(payload["messages"])), request_sha=sha(raw)), raw


def tail_for(trial, index):
    nouns, suffix = QUESTIONS[trial]
    tail = TAIL.replace("岸は見えますか", nouns[index] + suffix)
    if len(ids(tail)) != len(ids(TAIL)):
        raise ValueError(f"Unequal question length at trial {trial}, index {index}")
    return tail


@lru_cache(4)
def common(k, batch=0):
    group = 958037 + {8: 0, 64: 10, 512: 5}.get(k, 22) + 101 * batch
    return voyage(k * 1024, 0, group)


def first(k, trial=0, repeat=False, register=False):
    j = {8: 0, 64: 10, 512: 5}.get(k, 22)
    seed = 31920070 + 1003*j + 103*repeat + 50000*trial
    return [request(k*1024, common(k, trial), seed, limit=1 if register else 256)]


def wave(k, trial, *, shared=True, named=False, batch=0):
    n = k * 1024
    body = common(k, batch)[:-len(TAIL)] if shared else ""
    items = []
    for i in range(8):
        tail = tail_for(trial, i)
        if shared:
            text = body + tail
        else:
            source = voyage(n, i, 315576 + k + 101 * batch)
            text = fit(chr(ord("A") + i) + source[1:-len(TAIL)], tail, n)
        seed = 62000000 + n + 17*i + trial * 1000000
        items.append(request(n, text, seed, index=i,
                             session=f"low512-occupant-{i}" if named else None))
    return items

