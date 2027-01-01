"""Reconstruct the fixed, fictional supervision set in memory.

Never read sessions or supply answers to the live proposal policy.
"""

import hashlib
import json
from time import perf_counter

from ..dialogue import prepare, prepare_pair, turn
from ..runtime import Runtime, Sampling, token_digest
from .scenes import JOURNALS, ask, follow, opening, seed_for

TURNS = (0, 1, 3, 6)


def progress(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def cases():
    for index in JOURNALS:
        for replica in range(2):
            yield index, replica


def dialogues(target, draft):
    """Regenerate the original histories in natural turn order with Standard."""
    rt = Runtime(target, draft)
    histories = {}
    start = perf_counter()
    for i, replica in cases():
        save = None
        answer = ""
        messages = opening(rt, i)
        seed = seed_for(i, replica)
        digest = hashlib.sha256()
        for j, question in enumerate(ask(JOURNALS[i])):
            if j:
                messages = follow(messages, answer, question)
            save, result, cost = turn(
                rt,
                messages,
                2048,
                ancestors=(save,) if save else (),
                seeds=(seed + j,),
                sampling=Sampling(0.8, 0.95, 0),
            )
            (lane,) = result["lanes"]
            if lane["reason"] != "stop" or lane["seed"] != seed + j or (j and not cost["reuse"]):
                raise RuntimeError("Incomplete calibration conversation")
            answer = rt.text(lane["ids"])
            histories[i, replica, j] = (lane["ids"], lane["prompt_sha"], answer)
            for key in ("prompt_sha", "output_sha"):
                digest.update(bytes.fromhex(lane[key]))
            save.check()
        progress(
            "dialogue",
            index=i,
            replica=replica,
            sha256=digest.hexdigest(),
            seconds=perf_counter() - start,
            peak=result["peak"],
        )
    return histories


def collect(target, draft, histories):
    from .teacher import data

    rt = Runtime(target, draft, _teacher=True)
    start = perf_counter()
    examples = []
    for i, replica in cases():
        save = None
        answer = ""
        messages = opening(rt, i)
        for j, question in enumerate(ask(JOURNALS[i])):
            if j:
                messages = follow(messages, answer, question)
            ids, source, answer = histories[i, replica, j]
            prompt, stable = prepare(rt, messages, 2048)
            if token_digest(prompt) != source or rt.text(ids) != answer:
                raise RuntimeError("Synthetic calibration input mismatch")
            save, state = prepare_pair(rt, prompt, stable, 2048, save)
            if j in TURNS:
                examples.append(data(rt, state, ids, f"{i}-{replica}-{j}"))
            save.check()
            state.check()
            del state
        progress(
            "collect",
            index=i,
            replica=replica,
            sequences=len(examples),
            seconds=perf_counter() - start,
            peak=rt.mx.get_peak_memory(),
        )
    if len(examples) != 72:
        raise RuntimeError("Missing calibration examples")
    return rt.draft, examples
