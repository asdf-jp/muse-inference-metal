"""Fast checks for package boundaries, replay semantics and chat state."""

import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from optimizations.gemma4 import assistant_affine, build, files, prepare, runtime
from optimizations.gemma4.chat import Config, Inference, Options, TextStream, validate_messages
from optimizations.gemma4.dialogue import longest, stable_prefix
from optimizations.gemma4.runtime import TooLong
from optimizations.gemma4.weights import LIMIT, VOCAB


class Contracts(unittest.TestCase):
    def test_stream_byte_runs_and_hidden_channels(self):
        from tokenizers import Tokenizer, decoders, models

        vocab = {f"<0x{x:02X}>": 238 + x for x in range(256)}
        vocab.update({"海": 10, "猫": 11, "▁波": 12})
        tokenizer = Tokenizer(models.WordLevel(vocab))
        tokenizer.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        )
        rt = SimpleNamespace(
            tokenizer=SimpleNamespace(backend_tokenizer=tokenizer),
            stop={106},
            start_channel=100,
            end_channel=101,
        )
        # The first emoji is valid on its own. The next byte can force the
        # decoder to replace the entire span when the output cap intervenes.
        raw = [238 + b for b in "🍅猫".encode()]
        for end in range(len(raw) + 1):
            for suffix in ([], [106, 10], [12, 11]):
                tokens = [10, *raw[: min(end, 4)], 100, 11, 101, *raw[4:end], *suffix]
                final = tokenizer.decode(
                    list(runtime.Runtime.visible(rt, tokens)), skip_special_tokens=False
                )
                for width in range(1, len(tokens) + 1):
                    sent = []
                    stream = TextStream(rt, sent.append)
                    for start in range(0, len(tokens), width):
                        block = tokens[start : start + width]
                        stream.push(0, block)
                        self.assertTrue(final.startswith("".join(sent)))
                        if 106 in block:
                            break
                    stream.finish(final)
                    self.assertEqual("".join(sent), final)
        sent = []
        stream = TextStream(rt, sent.append)
        stream.push(0, [10, *raw[:4]])
        self.assertEqual(sent, ["海"])
        stream.push(0, [12])
        self.assertEqual(sent, ["海", "🍅 波"])

    def test_reference_gate(self):
        from checks.gemma4.reference import pinned

        with tempfile.TemporaryDirectory() as root:
            archive = Path(root) / "mlx-lm.tar.gz"
            archive.write_bytes(b"truncated")
            path = list(sys.path)
            with self.assertRaisesRegex(ValueError, "pinned"):
                with pinned(archive):
                    self.fail("unverified import")
            with patch.dict("sys.modules", {"mlx_lm": object()}):
                with self.assertRaisesRegex(RuntimeError, "fresh"):
                    with pinned(archive):
                        self.fail("unverified library")
            self.assertEqual(path, sys.path)

    def test_dialogue_workloads(self):
        from checks.gemma4.benchmark import cases

        def prompts(extra, offset):
            args = SimpleNamespace(
                language="all", lengths=[16, 32], extra_scenes=extra, seed_offset=offset
            )
            # A character-level stand-in only checks the harness and seed allocation.
            rt = SimpleNamespace(render=lambda h: sum((list(m["content"]) for m in h), []))
            return list(cases(rt, args))

        short = prompts(False, 0)
        expanded = prompts(True, 0)
        again = prompts(True, 12345)
        self.assertEqual(len(expanded), 13)
        self.assertTrue(all(case in expanded for case in short))
        self.assertEqual([x[:-1] for x in expanded], [x[:-1] for x in again])
        self.assertEqual([x[-1] + 12345 for x in expanded], [x[-1] for x in again])
        self.assertEqual(len({x[0] for x in expanded}), len(expanded))
        used = set()
        for name, history, requests, seed in expanded:
            self.assertEqual(history[-1]["content"], requests[0])
            self.assertEqual(len(requests), 2 if name == "en" else 5)
            values = set(range(seed, seed + len(requests)))
            self.assertTrue(used.isdisjoint(values))
            used.update(values)

    def test_pool_uses_elapsed_time_and_complete_runs(self):
        import json

        from checks.gemma4.timings import combine

        def log(path, seconds, profile="standard", complete=True):
            records = [dict(event="ready", settings=dict(profile=profile))]
            for turn in (0, 1):
                records.append(
                    dict(
                        event="turn",
                        case="en",
                        turn=turn,
                        decode_ids=10,
                        generated=11,
                        stop="length" if turn else "stop",
                        characters=9,
                        calls=4,
                        decode_s=seconds,
                        ttft_s=0.25,
                        body_s=None if turn else 0.5,
                        prompt=12,
                        checkpoint_s=0.2,
                        wall_s=seconds + 0.25,
                        peak=2**30,
                        text="private",
                    )
                )
            if complete:
                records.append(dict(event="summary", group="en", turns=2, decode_ids=20))
            path.write_text("".join(json.dumps(row) + "\n" for row in records))

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            log(a, 1)
            log(b, 3)
            (result,) = combine([a, b])
            self.assertEqual(result["rate"], 5)
            self.assertEqual(result["completed"], 2)
            self.assertEqual(result["two_s"], 4.5)
            self.assertIsNone(result["body_ms"])
            self.assertNotIn("private", json.dumps(result))
            log(b, 3, profile="turbo")
            self.assertRaises(ValueError, combine, [a, b])
            log(b, 3, complete=False)
            self.assertRaises(ValueError, combine, [a, b])

    def test_sibling_fingerprint(self):
        from checks.gemma4.fingerprint import Fingerprint

        def run(sibling="11", draw=4, parent=0):
            f = Fingerprint()
            f.tree(["01" * 32, "03" * 32, sibling * 32], [-1, 0, parent], [5, 7, draw])
            f.reply("02" * 32, "0a" * 32, 1)
            return f.result()

        a = run()
        self.assertEqual(a["rows"], 3)
        self.assertEqual(a["generated"], 1)
        self.assertNotEqual(a["scores"], run("22")["scores"])
        self.assertEqual(a["history"], run("22")["history"])
        self.assertNotEqual(a["decisions"], run(draw=9)["decisions"])
        self.assertNotEqual(a["decisions"], run(parent=1)["decisions"])

    def test_checked_boundary(self):
        runtime.budget([VOCAB - 1], LIMIT - 1)
        with self.assertRaises(TooLong):
            runtime.budget([0, 1], LIMIT - 1)
        for prompt in ([], [-1], [VOCAB], ["1"], [True]):
            self.assertRaises(ValueError, runtime.budget, prompt, 1)
        for k in (-1, True, 655360):
            self.assertRaises(ValueError, Options, top_k=k)
        for x in (-1.0, float("nan"), float("inf")):
            self.assertRaises(ValueError, Options, temperature=x)
        self.assertRaises(ValueError, Config, Path("m"), Path("d"), profile="exact")

    def test_cli_defaults_and_first_run(self):
        import gemma4

        cli = vars(gemma4.parse(["chat"]))
        http = vars(gemma4.parse(["serve"]))
        for key in set(cli).intersection(http) - {"action"}:
            self.assertEqual(cli[key], http[key], key)
        self.assertEqual((cli["profile"], cli["draft"]), ("standard", "japanese"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertRaisesRegex(ValueError, "model --download", files.identify, path)
            self.assertRaisesRegex(
                ValueError, "BF16 Assistant", files.verify, path / "missing", "assistant"
            )
            with (
                patch.object(build, "environment"),
                patch.object(build, "location", return_value=path),
            ):
                self.assertRaisesRegex(
                    ValueError, "gemma4.py build", gemma4.main, gemma4.parse(["check"])
                )
                (path / "current.json").write_text("{}")
                with patch.object(files, "identify", return_value="standard"):
                    for action in ("chat", "serve", "check"):
                        args = gemma4.parse([action, "--drafts", tmp, "--profile", "turbo"])
                        self.assertRaisesRegex(ValueError, "--calibration-model", gemma4.main, args)

    def test_draft_constraints(self):
        base = Path("output")
        self.assertEqual(prepare.locate(base, "standard", "japanese"), base / "japanese")
        self.assertEqual(prepare.locate(base, "standard", "full"), base / "full")
        self.assertEqual(prepare.locate(base, "turbo", "japanese"), base / "turbo")
        self.assertRaises(ValueError, prepare.locate, base, "turbo", "full")
        self.assertRaises(ValueError, prepare.prepare, base, base, "turbo", None)
        self.assertEqual(
            len({assistant_affine.JAPANESE, assistant_affine.FULL, assistant_affine.MIXED_DRAFT}), 3
        )
        self.assertRaises(ValueError, assistant_affine.spec, {}, base)

    def test_distinct_calibrations(self):
        for sha, target in (
            (assistant_affine.MIXED_DRAFT, "mixed"),
            (assistant_affine.IT_DRAFT, "standard"),
        ):
            recipe = {"sha256": sha}
            assistant_affine.require_teacher(recipe, target)
            self.assertRaises(
                ValueError,
                assistant_affine.require_teacher,
                recipe,
                "mixed" if target == "standard" else "standard",
            )
        self.assertIsNone(assistant_affine.teacher({"sha256": assistant_affine.FULL}))

    def test_incompatible_inputs(self):
        check = assistant_affine.compatible
        choice = dict(sha256=assistant_affine.IT_DRAFT, selection="japanese")
        self.assertRaises(ValueError, check, choice, "turbo", "turbo", "mixed")
        check(choice, "turbo", "turbo", "standard")
        check(
            dict(sha256=assistant_affine.MIXED_DRAFT, selection="japanese"),
            "turbo",
            "turbo",
            "standard",
        )
        self.assertRaises(ValueError, check, {}, "standard", "japanese", "mixed")
        self.assertRaises(
            ValueError, check, dict(selection="japanese"), "standard", "full", "standard"
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for a, b in ((base, base), (base / "target", base), (base, base / "assistant")):
                self.assertRaises(ValueError, prepare.verify_or_fetch, a, b, True)
            self.assertEqual(list(base.iterdir()), [])

    def test_source_isolation(self):
        base = build.inventory("baseline")
        fast = build.inventory("turbo")
        self.assertLess(base.items(), fast.items())
        self.assertFalse(any(name.endswith((".metal", ".msl")) for name in base))
        self.assertEqual(
            {name for name in fast if "glimmer/" in name},
            {
                "optimizations/glimmer/common/hardware.inc",
                "optimizations/glimmer/common/qualify.inc",
            },
        )
        self.assertFalse(any(name.startswith("checks/") for name in fast))

    def test_unpublished(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "source"
            source.mkdir()
            dest = folder / "pending"
            with self.assertRaises(ValueError), files.unpublished(source / "a", source):
                self.fail("Must reject writing inside an input")
            with self.assertRaises(InterruptedError), files.unpublished(dest, source) as pending:
                pending.mkdir()
                raise InterruptedError()
            self.assertFalse(dest.exists())
            with files.unpublished(dest, source) as pending:
                pending.mkdir()
                (pending / "file").write_text("good")
            with self.assertRaises(FileExistsError), files.unpublished(dest, source):
                self.fail("Must not overlay")
            self.assertEqual((dest / "file").read_text(), "good")

    def test_roles(self):
        def m(role):
            return dict(role=role, content="one")

        for roles in (("user",), ("system", "user"), ("user", "assistant", "user")):
            validate_messages(list(map(m, roles)))
        for roles in (
            (),
            ("system",),
            ("user", "assistant"),
            ("user", "user"),
            ("developer", "user"),
        ):
            self.assertRaises(ValueError, validate_messages, list(map(m, roles)))

    def test_ancestors(self):
        shared = [2, 21, 31, 41, 7]
        parent = SimpleNamespace(prompt=tuple(shared))
        sibling = SimpleNamespace(prompt=(2, 21, 31, 41, 6))
        short = SimpleNamespace(prompt=(2, 21))
        stable = stable_prefix([*shared, 7], [*shared, 8])
        self.assertEqual(stable, shared)
        self.assertIs(longest([*shared, 9], [parent, sibling, short]), parent)
        self.assertIs(longest([2, 21, 30], [parent, sibling, short]), short)
        self.assertIsNone(longest([2, 20, 30], [parent, sibling, short]))
        parents = [-1, 0, 0, 0, 1, 1, 1, 4, 4, 4]
        self.assertEqual(runtime.tree_depth(parents), 3)
        self.assertEqual(
            runtime.draw_positions([10, 11, 12, 13, 14], 1, 10, parents),
            [11, 12, 12, 12, 13, 13, 13, 14, 14, 14],
        )
        self.assertRaises(ValueError, runtime.tree_depth, [-1, 1])

    def test_full_replay_cancelled_before_publication(self):
        rt = runtime.Runtime.__new__(runtime.Runtime)
        rt.mx = SimpleNamespace(reset_peak_memory=lambda: None)
        state = SimpleNamespace(logits=None)
        rt.prefill = lambda *args: (state, 1)
        rt.checked_argmax = lambda *args: 106
        rt.stop = {106}
        sent = []
        polls = iter([False, True])
        with self.assertRaises(InterruptedError):
            rt.generate([2], 1, cancel=lambda: next(polls), notify=lambda _, ids: sent.extend(ids))
        self.assertFalse(sent)

    def test_failed_turn_never_publishes_a_checkpoint(self):
        worker = Inference.__new__(Inference)
        worker.config = Config(Path("m"), Path("d"))
        worker.saved = {"id": [object()]}
        worker.rt = object()
        before = worker.saved
        with patch("optimizations.gemma4.chat.turn", side_effect=InterruptedError):
            self.assertRaises(
                InterruptedError, worker.reply, [dict(role="user", content="a")], Options(), "id"
            )
        self.assertIs(worker.saved, before)

    def test_kv_budget_and_eviction(self):
        def storage(items):
            return {"unique": sum(v for v in set(items))}

        worker = Inference.__new__(Inference)
        worker.rt = SimpleNamespace(ext=SimpleNamespace(cache_storage=storage))
        worker.config = Config(Path("m"), Path("d"), keep=2, cache_gib=1)
        mb = 1 << 20

        def entry(ids, size, replay=None):
            return runtime.Snapshot(worker, ids, size * mb, None, replay=replay)

        first = entry((0,), 500, entry((0, 1), 200))
        second = entry((2,), 400)
        worker.saved = OrderedDict(A=[first])
        nextset = worker._commit("B", second)
        self.assertIsNone(nextset["A"][0].replay)
        self.assertIsNotNone(first.replay)
        worker.saved = nextset
        worker.saved = worker._commit("C", entry((1,), 100))
        self.assertEqual(list(worker.saved), ["B", "C"])
        worker.saved = worker._commit("C", entry((12,), 1100))
        self.assertFalse(worker.saved)
        for i in range(7):
            worker.saved = worker._commit("D", entry((i,), 300))
        self.assertEqual([x.prompt for x in worker.saved["D"]], [(6,), (5,), (4,), (3,)])
