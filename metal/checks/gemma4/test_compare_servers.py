"""Offline checks for the Gemma text-server comparison. No weights or GPU needed."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from checks.gemma4.compare_servers import ENGINES, read_stream, request
from results.gemma4_servers import DATA, best_measured, from_json, load, rate, summarize


def delta(text, finish=None):
    return b"data: " + json.dumps(
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}
    ).encode()


class CompareServers(unittest.TestCase):
    def test_sampling(self):
        for engine in ENGINES:
            payload = request(engine, "example", [{"role": "user", "content": "test"}], 71, 2048)
            keys = ("seed", "temperature", "top_p", "top_k", "max_tokens")
            self.assertEqual([payload[k] for k in keys], [71, 0.8, 0.95, 0, 2048])
            self.assertTrue(payload["stream"] and payload["stream_options"]["include_usage"])
            self.assertEqual("session_id" in payload, engine in ("standard", "turbo"))

    def test_nonblank_timing_and_done(self):
        reply = [
            b": keep-alive", delta(""), delta(" "), delta("日本"), delta("語。", "stop"),
            b'data: {"choices":[],"usage":{"completion_tokens":5}}', b"data: [DONE]",
        ]
        text, prefix, stats = read_stream(reply, 10, iter(range(11, 18)).__next__)
        self.assertEqual((text, prefix), (" 日本語。", " 日本"))
        self.assertEqual((stats["body_s"], stats["wall_s"], stats["last_s"]), (4, 7, 5))
        self.assertEqual(stats["usage"]["completion_tokens"], 5)

    def test_invalid_stream(self):
        for reply in (
            [delta("text", "stop")],
            [delta("text", "stop"), b"data: [DONE]"],
            [b'data: {"error":{"message":"bad"}}'],
            [b'data: {"choices":[{"delta":{"reasoning_content":"bad"}}]}'],
        ):
            with self.assertRaises(ValueError):
                read_stream(reply, 0)

    def test_sum_counts_over_corresponding_seconds(self):
        rows = [
            dict(visible=21, initial=1, wall_s=22, body_s=20),
            dict(visible=62, initial=2, wall_s=3.25, body_s=0.25),
        ]
        self.assertEqual(rate(rows), 16)

    def test_complete_series(self):
        with (DATA / "server-turns.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        samples = load(rows)
        for sample in samples.values():
            summary = summarize(sample)
            self.assertEqual(summary["replies"], 60)
            self.assertGreater(summary["five_s"], summary["two_s"])
        with self.assertRaises(ValueError):
            load(rows[:-1])
        with self.assertRaises(ValueError):
            load(rows + rows[:1])
        for override in (
            dict(cached=1024),
            dict(engine="unknown"),
            dict(pronoun=2),
            dict(retained=1),
            dict(changed=1),
            dict(visible=17.5),
            dict(sent_sha="0" * 64),
            dict(prompt_sha="bad"),
            dict(seed=1),
            dict(server_prompt=0),
            dict(stop="error"),
            dict(body_s="nan"),
            dict(wall_s="inf"),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load([dict(rows[0], **override), *rows[1:]])
    def test_single_configuration(self):
        with (DATA / "server-turns.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        single = [r for r in rows if (r["target"], r["engine"]) == ("IT", "standard")]
        full = load(rows)
        self.assertEqual(load(reversed(single), single=True), {("IT", 32, "standard"): full["IT", 32, "standard"]})
        for invalid in ([], single[:-1], rows, [dict(row, engine="unknown") for row in single]):
            with self.assertRaises(ValueError):
                load(invalid, single=True)
        with self.assertRaises(ValueError):
            load(single)

    def test_trial_integrity(self):
        from checks.gemma4.compare_servers import digest

        common = dict(engine="standard", target="IT", k=32, offset=0)
        warm = dict(common, role=-1, turn=0, seed=7, event="warmup")
        turns = [
            dict(common, role=i // 5, turn=i % 5, event="turn",
                 answer="俺", characters=1, output_sha=digest("俺".encode()))
            for i in range(30)
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial.jsonl"

            def read(rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                return list(from_json([path]))

            valid = read([warm, *turns])
            self.assertEqual(len(valid), 30)
            self.assertEqual(valid[0]["pronoun"], 1)
            with self.assertRaises(ValueError):
                read(turns)
            with self.assertRaises(ValueError):
                read([dict(warm, seed=1), *turns])
            for change in (
                dict(turn=1), dict(output_sha="a" * 64), dict(characters=2), dict(pronoun=0),
                dict(engine="turbo"), dict(offset=12345),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    read([warm, dict(turns[0], **change), *turns[1:]])

    def test_configuration_selection(self):

        times = {
            "standard": dict(visible_rate=35, first_s=13, next_ms=210),
            "turbo": dict(visible_rate=34, first_s=9, next_ms=80),
            "mlx-lm": dict(visible_rate=36, first_s=19, next_ms=3000),
        }
        self.assertEqual(best_measured(times), ["mlx-lm", "standard"])
        self.assertEqual(times[best_measured(times)[1]]["next_ms"], 210)
        times["turbo"]["visible_rate"] = 35  # Tie keeps the first row.
        self.assertEqual(best_measured(times), ["mlx-lm", "standard"])

    def test_text_parts_are_strings_for_the_template(self):
        from types import SimpleNamespace

        from checks.gemma4.serve_mlx_vlm import template_adapter, text_only

        msg = dict(role="system", content=[dict(type="text", text="a  b\n")])
        pair = [msg, dict(role="user", content="text")]
        expected = [dict(role="system", content="a  b\n"), pair[1]]
        self.assertEqual(text_only(pair), expected)
        self.assertIsInstance(msg["content"], list)
        for part in ([], [dict(type="image")], msg["content"] * 2, None):
            with self.subTest(part=part), self.assertRaises(ValueError):
                text_only([dict(msg, content=part)])

        def template(tokenizer, messages, prompt, tokenize, **kw):
            return tokenizer, messages, prompt, tokenize, kw

        render = template_adapter(template)
        self.assertEqual(
            render(SimpleNamespace(tokenizer="tok"), pair, True, enable_thinking=False),
            ("tok", expected, True, False, dict(enable_thinking=False)),
        )

    def test_positioned_draws_forward_budget_and_stop(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from checks.gemma4.serve_mlx_vlm import install_block_walk

        original = Mock()
        draw = Mock(return_value=[[19, 20, 21]])
        consume = Mock(return_value=([1], [[19, 20]]))
        module = SimpleNamespace(
            _speculative_walk_batch_deferred_greedy=original,
            _positioned_target_tokens=draw,
            _speculative_walk_batch=consume,
        )
        with patch("atexit.register"):
            stats = install_block_walk(module)
        walk = module._speculative_walk_batch_deferred_greedy
        draft = [[19, 42]]
        args = ("lm", "hidden", draft, "sampler")
        self.assertEqual(walk(*args, [2], [3], [99]), ([1], [[19, 20]]))
        draw.assert_called_once_with("lm", "hidden", "sampler", row_id=3, base_position=99)
        consume.assert_called_once_with(draft, draw.return_value, [2])
        original.assert_not_called()
        self.assertEqual(stats, {"blocks": 1, "accepted": 1})
        for spec in (([1],), ([1, 2], [0, 1], [1, 2])):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                walk(*args, *spec)
        draw.return_value = None
        with self.assertRaises(ValueError):
            walk(*args, [1], [0], [1])

    def test_term_counts_use_the_recall_turn_only(self):
        from checks.gemma4.compare_servers import markers

        self.assertEqual(markers(0, 2, "俺なら薄紫に風車"), dict(pronoun=1, changed=0, retained=0))
        self.assertEqual(markers(0, 4, "俺なら薄紫に風車"), dict(pronoun=1, changed=1, retained=1))
        self.assertEqual(markers(0, 4, "水色に風車"), dict(pronoun=0, changed=0, retained=1))
        self.assertEqual(markers(2, 4, "３番に若草色"), dict(pronoun=0, changed=1, retained=1))
        self.assertEqual(markers(-1, 0, "warm-up"), {})
