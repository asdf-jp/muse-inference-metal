"""The checked macOS wheel supplies the tokenizer. No model download or inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.fixtures import first, wave, ids, OVERHEAD, SAMPLING
from bench.client import validate
from regress import compare


class Requests(unittest.TestCase):
    def test_long_system(self):
        from bench.observer import strength
        directive = "Reasoning strength: 8."
        for length in (0, 2982, 3000, 32000):
            self.assertEqual(strength("海" * length + directive), ["8"])
        self.assertEqual(strength("海" * 3500), [])
        self.assertEqual(strength("海" * 3500 + "Reasoning strength: 32."), ["32"])

    def test_synthetic_first(self):
        (meta, body), = first(8)
        self.assertEqual(meta["request_sha"],
                         "0596e1ab0fa9a0ca4cfc69f8520aee51e5c55a978abe52716f784adb21c95e0b")
        payload = json.loads(body)
        self.assertEqual(8192, len(ids(payload["messages"][0]["content"])) + OVERHEAD)
        self.assertTrue(SAMPLING.items() <= payload.items())
        self.assertTrue(payload["ignore_eos"])
        (again, _), = first(8, repeat=True)
        self.assertEqual(meta["input_sha"], again["input_sha"])
        self.assertNotEqual(meta["seed"], again["seed"])

    def test_eight_branches(self):
        keys = []
        for trial in range(5):
            rows = wave(8, trial)
            self.assertEqual(len(rows), 8)
            for m, raw in rows:
                text = json.loads(raw)["messages"][0]["content"]
                keys.append((m["seed"], m["input_sha"], tuple(ids(text[-80:]))))
                self.assertEqual(len(ids(text)) + OVERHEAD, 8192)
        for i in range(3):
            self.assertEqual(len({k[i] for k in keys}), 40)

    def test_independent(self):
        independent = wave(8, 0, shared=False)
        shared = wave(8, 0)
        starts = []
        for (meta, raw), (other, common) in zip(independent, shared, strict=True):
            self.assertEqual(meta["seed"], other["seed"])
            self.assertNotEqual(meta["input_sha"], other["input_sha"])
            s = json.loads(raw)["messages"][0]["content"]
            t = json.loads(common)["messages"][0]["content"]
            starts.append(ids(s[:128])[0])
            self.assertEqual(s[-50:], t[-50:])
        self.assertEqual(len(set(starts)), 8)

    def test_prompt_accounting(self):
        row = dict(seed=4, n=8192, usage={"prompt_tokens": 8192, "completion_tokens": 1,
                                      "prompt_tokens_details": {"cached_tokens": 8191}},
                   limit=1, session=None, finish="length", natural=False, start=0, end=5)
        wire = dict(seed=4, prefilled_prompt_tokens=1, reused_prompt_tokens=8191, ids=[451],
                    prompt_tokens=8192, completion_tokens=1, cancelled=False, code=None, submitted=1,
                    done=4, session_id=None, ignore_eos=True, max_new_tokens=1, strength=["8"], **SAMPLING)
        validate(row, wire)
        for override in (dict(strength=["32"]), dict(ids=[]), dict(reused_prompt_tokens=0),
                         dict(seed=3), dict(temperature=0), dict(cancelled=True)):
            with self.assertRaises(ValueError):
                validate(row, {**wire, **override})

    def test_order_independent_alignment(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / x for x in ("a", "b")]
            for i, p in enumerate(paths):
                p.mkdir()
                requests = [dict(index=k, seed=10+k, request_sha=str(k), reason_sha="",
                                 text_sha="v", tool_sha="", finish="stop") for k in range(2)]
                group = dict(c=2, label="test", requests=requests)
                (p / "groups.jsonl").write_text(json.dumps(group) + "\n")
                wire = [dict(seed=10+k, ids=[k, 18+i*k], prompt_sha="a", reused_prompt_tokens=0)
                        for k in range(2)]
                if i:
                    wire.reverse()
                (p / "wire.jsonl").write_text("".join(json.dumps(r) + "\n" for r in wire))
            a, b = compare(*paths)
            self.assertTrue(a["match"])
            self.assertEqual(b["first_diff"], 1)
            self.assertFalse(b["match"])


if __name__ == "__main__":
    unittest.main()
