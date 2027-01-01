"""Check full verification rows, tree parents, draws and emitted ID sequences.

These fingerprints describe specific synthetic runs on the tested M5 Ultra.
They measure repeatability of each configuration, not agreement across
profiles or an accuracy guarantee. Never time a run with this observer.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from optimizations.gemma4.dialogue import turn
from optimizations.gemma4.prepare import locate
from optimizations.gemma4.runtime import PROFILES, Runtime, Sampling, token_digest
from optimizations.gemma4.weights import VOCAB

from .examples import ENGLISH, SCENES, follow, opening, user

EXPECTED = Path(__file__).with_name("fingerprints.json")


def fixtures(rt, full):
    yield "warm", [user("七足す一は？　答えだけ。")], (), 1999, 32
    yield (
        "short",
        [user("月が二つある街の朝を、旅人になりきって120字で語って。")],
        ("朝ご飯は？", "誰と食べたの？"),
        7873,
        2048,
    )
    yield "english", [user(ENGLISH[0])], ENGLISH[1:], 9713, 2048
    long = [(1, 32)]
    if not full:
        long = [(0, 16), (0, 32), (1, 32)] if rt.layout == "mixed" else [(1, 32), (0, 32)]
    for idx, k in long:
        scene = SCENES[idx]
        yield (
            f"ja-{idx}-{k}",
            opening(rt.render, scene, k * 1024),
            scene.requests[1:],
            382271 + idx * 35 + k,
            2048,
        )


class Fingerprint:
    """Hash a single tree at a time, including all rejected siblings."""

    def __init__(self):
        self.scores = sha256()
        self.decisions = sha256()
        self.history = sha256()
        self.rows = self.turns = self.generated = 0

    def tree(self, scores, parents, draws):
        if len(scores) != len(parents) or len(draws) != len(scores) or parents[0] != -1:
            raise ValueError("Incorrect trace dimensions")
        self.rows += len(scores)
        for digest in scores:
            self.scores.update(bytes.fromhex(digest))
        self.decisions.update(json.dumps([parents, draws], separators=(",", ":")).encode())

    def reply(self, prompt_sha, output_sha, generated):
        self.turns += 1
        self.generated += generated
        self.history.update(bytes.fromhex(prompt_sha))
        self.history.update(bytes.fromhex(output_sha))

    def result(self):
        return dict(
            turns=self.turns,
            generated=self.generated,
            rows=self.rows,
            scores=self.scores.hexdigest(),
            decisions=self.decisions.hexdigest(),
            history=self.history.hexdigest(),
        )


def observe(rt, history, questions, seed, maximum):
    fingerprint = Fingerprint()
    traced = []

    def trace(scores, parents, draws, path):
        host = np.asarray(scores.astype(rt.mx.float32), dtype="<f4", order="C")
        assert host.shape == (len(parents), VOCAB) and np.isfinite(host).all()
        fingerprint.tree([sha256(row).hexdigest() for row in host], parents, draws)
        last = -1
        for index in path:
            assert parents[index] == last
            last = index
            traced.append(draws[index])

    saved = None
    answer = ""
    for i, question in enumerate((None, *questions)):
        if question is not None:
            history = follow(history, answer, question)
        traced.clear()
        saved, response, _ = turn(
            rt,
            history,
            maximum,
            ancestors=(saved,) if saved else (),
            seeds=(seed + i,),
            sampling=Sampling(0.8, 0.95, 0),
            _trace=trace,
        )
        saved.check()
        (lane,) = response["lanes"]
        assert lane["prompt_sha"] == token_digest(rt.render(history))
        assert lane["ids"] == traced and lane["output_sha"] == token_digest(traced)
        fingerprint.reply(lane["prompt_sha"], lane["output_sha"], len(traced))
        answer = rt.text(traced)
    return fingerprint.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--draft", choices=("japanese", "full"), default="japanese")
    parser.add_argument("--short", action="store_true", help="Skip the long Japanese fixtures")
    parser.add_argument(
        "--observe", action="store_true", help="Report digests without checking recorded runs"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use active assertions")
    rt = Runtime(args.model, locate(args.drafts, args.profile, args.draft), profile=args.profile)
    info = rt.settings()
    key = "/".join([rt.layout, args.profile, args.draft, info["draft"]["teacher"] or "none"])
    print(json.dumps(dict(config=key, settings=info)), flush=True)
    expected = {} if args.observe else json.loads(EXPECTED.read_text())[key]
    for name, history, questions, seed, maximum in fixtures(rt, args.draft == "full"):
        if args.short and name.startswith("ja-"):
            break
        actual = observe(rt, history, questions, seed, maximum)
        print(json.dumps(dict(case=name, **actual)), flush=True)
        if not args.observe and actual != expected[name]:
            fields = [k for k, value in actual.items() if value != expected[name].get(k)]
            raise AssertionError(f"Mismatch for {key} {name} at {fields}")
    print(json.dumps(dict(config=key, verified=not args.observe, short=args.short)))


if __name__ == "__main__":
    main()
