"""Gemma text inference. A runtime and all its MLX values belong to a single worker."""

import hashlib
import json
import math
import os
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter as now

from . import assistant_affine, build, files, weights

PROFILES = ("standard", "turbo")


def token_digest(ids):
    import numpy as np

    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


class TooLong(ValueError):
    def __init__(self, count, maximum, limit):
        self.count = count
        self.maximum = maximum
        self.limit = limit
        super().__init__(f"{count} prompt IDs plus {maximum} requested output IDs exceed {limit}")


def budget(ids, maximum, *, scan=None, closed=None):

    if not ids or type(maximum) is not int or maximum < 1:
        raise ValueError("Expected a prompt and a positive output budget")
    if len(ids) + maximum > weights.LIMIT:
        raise TooLong(len(ids), maximum, weights.LIMIT)
    if (
        scan is not None
        and type(ids) in (list, tuple)
        and type(closed) in (list, tuple, type(None))
    ):
        return scan(ids, () if closed is None else closed)
    if any(type(i) is not int or i < 0 or i >= weights.VOCAB for i in ids):
        raise ValueError("Bad token ID")


def check_cancel(cancel):
    """Poll even on a cache hit and before publishing any completed block."""
    if cancel is not None and cancel():
        raise InterruptedError("Inference cancelled")


def tree_depth(parents):
    """Count edges from the pending ID, independently of physical row order."""
    if not parents or parents[0] != -1:
        raise ValueError("Expected a rooted tree")
    depths = [0]
    for i, parent in enumerate(parents[1:], 1):
        if not 0 <= parent < i:
            raise ValueError("Expected an earlier parent")
        depths.append(depths[parent] + 1)
    return max(depths)


def draw_positions(uniforms, start, rows, parents):
    """Index an existing sequence of independent uniforms by logical depth."""
    if not parents:
        return list(uniforms[start : start + rows])
    if len(parents) != rows or parents[0] != -1:
        raise ValueError("Bad tree geometry")
    depths = [0]
    for parent in parents[1:]:
        if parent < 0 or parent >= len(depths):
            raise ValueError("Bad proposal parent")
        depths.append(depths[parent] + 1)
    return [uniforms[start + d] for d in depths]


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    top_k: int

    def __post_init__(self):
        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
            or not 0 < self.top_p <= 1
            or type(self.top_k) is not int
            or not 0 <= self.top_k <= weights.VOCAB
        ):
            raise ValueError("Invalid temperature, top_p or top_k")


GREEDY = Sampling(0.0, 1.0, 0)


class ChannelTimes:
    """Track the first decoded content of each channel at block boundaries."""

    def __init__(self):
        self.thought = self.body = None
        self.inside = self.header = self.stopped = False
        self.partial = []

    def observe(self, rt, block, stamp):
        if self.body is not None or self.stopped:
            return
        for token in block:
            if token in rt.stop:
                self.stopped = True
                return
            if token == rt.start_channel or token == rt.end_channel:
                self.inside = self.header = token == rt.start_channel
                self.partial.clear()
                continue
            if self.inside and self.thought is not None:
                continue
            # A UTF-8 character may span several byte fallback IDs. Mark
            # the notification completing it, even across separate blocks.
            self.partial.append(token)
            part = rt.tokenizer.decode(self.partial)
            if part.strip() == "\ufffd" and len(self.partial) < 4:
                continue
            self.partial.clear()
            if self.header:
                _, newline, part = part.partition("\n")
                self.header = not newline
            if part.replace("\ufffd", "").strip():
                if self.inside:
                    self.thought = stamp
                else:
                    self.body = stamp
                    return


@dataclass
class Snapshot:
    owner: object
    prompt: tuple
    kv: object
    logits: object
    draft: object = None
    encoding: object = None
    # The open generation template is a different token sequence. A named
    # session may retain it for exact prompt replay, never as a chat ancestor.
    replay: "Snapshot | None" = None

    def fork(self):
        cache = self.kv.fork()
        return Snapshot(self.owner, self.prompt, cache, self.logits, self.draft.fork(cache))

    def check(self):
        if self.kv.offset != self.draft.offset or self.kv is not self.draft.kv:
            raise RuntimeError("Draft and target caches have different positions")


class Runtime:
    chunk = 2560
    taps = [60]
    scan_chat = None

    def __init__(self, model, draft, *, profile="standard", _teacher=False):
        if profile not in PROFILES or (_teacher and profile != "standard"):
            raise ValueError("Expected standard or turbo")
        self.profile = profile
        self.turbo = profile == "turbo"
        self.tree_buffers = self.turbo or _teacher
        self.model = Path(model)
        self.layout = files.verify(self.model)
        recipe = assistant_affine.inspect(draft, profile, target=self.layout)
        if _teacher and recipe["sha256"] != assistant_affine.JAPANESE:
            raise ValueError("Calibration requires an unadjusted Japanese draft")

        os.environ["MLX_ENABLE_INT8_QMM"] = "1"
        import mlx.core as mx
        from transformers import AutoTokenizer

        from .assistant import Assistant

        mx.config.update("MLX_ENABLE_INT8_QMM", 1)
        self.mx = mx
        self.ext, self.manifest = build.native("turbo")
        mx.set_cache_limit(4 << 30)
        if self.turbo:
            self.scan_chat = self.ext._scan_chat
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model, local_files_only=True, trust_remote_code=False
        )
        gen = json.loads((self.model / "generation_config.json").read_text())
        self.stop = frozenset(gen["eos_token_id"])
        self.bos = gen["bos_token_id"]
        self.end_channel = self.tokenizer.convert_tokens_to_ids("<channel|>")
        self.start_channel = self.tokenizer.convert_tokens_to_ids("<|channel>")
        if self.stop != {1, 106, 50} or self.bos != 2:
            raise ValueError("Unexpected token contract")
        w, bits = weights.load(self.model)
        self.coverage = weights.coverage(bits)
        self.engine = self.ext.Engine(w, bits, "teacher" if _teacher else profile)
        del w
        self.draft = Assistant(
            Path(draft), self.engine, self.ext, recipe, self.turbo, teacher=_teacher
        )

    @classmethod
    def describe(cls, profile, layout, recipe, manifest):
        """Public, path-free contract shared by check, chat and serve."""
        return dict(
            profile=profile,
            target=layout,
            revision=files.MODELS[layout]["rev"],
            kv="shared-kv8",
            recent=512,
            chunk=cls.chunk,
            vocabulary=weights.VOCAB,
            context=weights.LIMIT,
            thinking=False,
            sampling="target",
            tree="reach_budget" if profile == "turbo" else "frontier_lean",
            mixed_byte_projection=profile == "turbo" and layout == "mixed",
            draft=dict(
                kind=recipe.get("selection", "full"),
                rows=recipe["rows"],
                body_bits=recipe["body"],
                head_bits=recipe["head"],
                sha256=recipe["sha256"],
                calibration=recipe.get("channels", {}).get("gains"),
                teacher=assistant_affine.teacher(recipe),
            ),
            native=manifest["files"],
        )

    def settings(self):
        return self.describe(self.profile, self.layout, self.draft.recipe, self.manifest)

    def render(self, messages, thinking=False):
        if any(not isinstance(m["content"], str) for m in messages):
            raise ValueError("This runtime accepts text messages only")
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        if ids[:1] != [self.bos] or ids[1:2] == [self.bos]:
            raise ValueError("Expected exactly one leading BOS")
        return ids

    def _begin_prefill(self, prompt, maximum, saved):
        """Reserve a private continuation without evaluating any input rows."""
        budget(prompt, maximum, scan=self.scan_chat)
        if saved is not None:
            if (
                saved.owner is not self
                or saved.kv.offset != len(saved.prompt)
                or tuple(prompt[: len(saved.prompt)]) != saved.prompt
            ):
                raise ValueError("Incompatible prefix. Supply a shorter matching snapshot.")
            saved.check()
            state = saved.fork()
        else:
            reserve = len(prompt) + maximum
            state = Snapshot(self, (), self.ext.Cache(reserve), None)
            state.draft = self.draft.new_cache(state.kv)
        state.prompt = tuple(prompt)
        return state

    def prefill(self, prompt, maximum, prefix=None, cancel=None):
        """Extend a request-private fork. Poll even on a complete cache hit."""
        check_cancel(cancel)
        state = self._begin_prefill(prompt, maximum, prefix)
        used = state.kv.offset
        while state.kv.offset < len(prompt):
            check_cancel(cancel)
            self._prefill_chunk(state, self.chunk)
        check_cancel(cancel)
        if not state.kv.sealed_kind:
            self.mx.eval(self.freeze_history(state.kv))
        check_cancel(cancel)
        state.check()
        return state, used

    def freeze_history(self, kv, pending=0):
        return self.engine.seal_global(kv, 512, pending)

    def _verification_scope(self, parents, multi, rows):
        if self.tree_buffers and multi and parents and 8 <= rows <= 16:
            return self.mx.config.scoped_update(
                MLX_MAX_MB_PER_BUFFER=896, MLX_MAX_OPS_PER_BUFFER=256
            )
        return nullcontext()

    def activation_scope(self, offset, rows):
        # MLX evaluation is lazy. Keep each scoped override active through eval().
        if rows >= 1024:
            return nullcontext()
        sizes = {}
        if self.turbo and rows >= 17 and 8192 <= offset <= 40960:
            sizes = dict(MLX_MAX_MB_PER_BUFFER=128, MLX_MAX_OPS_PER_BUFFER=256)
        return self.mx.config.scoped_update(
            MLX_ENABLE_INT8_QMM=0, GEMMA4_CUSTOM_A8=int(rows >= 17), **sizes
        )

    def _prefill_chunk(self, state, width):
        mx = self.mx
        off = state.kv.offset
        block = state.prompt[off : off + width]
        n = len(block)
        ready = off + n == len(state.prompt)
        with self.activation_scope(off, n):
            if not ready and n > 32:
                # An interior block has no visible logit or hidden row.
                mx.eval(*self.engine._interior(state.kv, block))
                state.logits = state.draft.hidden = None
                state.draft.offset += n
            else:
                scores, features = self.engine.forward(
                    [state.kv], [block], "last" if ready else "none", self.taps
                )
                copies = state.kv.window_snapshot() if ready else []
                self.draft.absorb([state.draft], features, [n])
                mx.eval(scores, state.draft.arrays(), copies)
                if ready:
                    state.logits = scores[0]
        state.check()

    def checked_argmax(self, logits, *features):
        """Check every scored row, including any unselected verifier suffix."""
        mx = self.mx
        greedy = mx.argmax(logits, axis=-1)
        finite = mx.all(mx.isfinite(logits))
        mx.eval(greedy, finite, *features)
        if not finite.item():
            raise RuntimeError("Non-finite score")
        return greedy.tolist()

    def generate(
        self,
        prompt,
        maximum,
        sampling=GREEDY,
        seed=0,
        *,
        prefix=None,
        notify=None,
        cancel=None,
        _trace=None,
    ):
        """Verify one tree at a time. Only the sampled path is committed.

        The uniform at each logical output position is shared by siblings.
        Planning sees the pending ID and past commits, never a future uniform.
        """
        import numpy as np

        if type(seed) is not int or not 0 <= seed < 1 << 64:
            raise ValueError("Expected an unsigned 64-bit seed")
        check_cancel(cancel)
        mx = self.mx
        start = now()
        mx.reset_peak_memory()
        state, reused = self.prefill(prompt, maximum, prefix, cancel)
        uniforms = np.random.Generator(np.random.PCG64(seed)).random(maximum)
        params = sampling.temperature, sampling.top_p, sampling.top_k
        sampled = sampling.temperature > 0
        output, completed = [], []
        channels = ChannelTimes()
        rows, timers = Counter(), Counter()
        history = None
        indexed = accepted = proposed = 0

        def emit(block):
            check_cancel(cancel)
            if notify:
                notify(0, list(block))
                check_cancel(cancel)
            stamp = now() - start
            channels.observe(self, block, stamp)
            return stamp

        logits = state.logits
        check_cancel(cancel)
        word = (
            self.ext.draw(logits, *params, float(uniforms[0]))
            if sampled
            else self.checked_argmax(logits)
        )
        if _trace:
            _trace(logits[None], [-1], [word], [0])
        output.append(word)
        end = first = emit([word])

        while len(output) < maximum and output[-1] not in self.stop:
            check_cancel(cancel)
            t0 = now()
            pending = output[-1]
            capacity = min(16, maximum - len(output))
            if capacity >= 8:
                if history is None:
                    history = self.ext.ConfirmedSuffix(prompt)
                    if (
                        self.tree_buffers
                        and not completed
                        and reused == len(prompt)
                        and reused >= 8192
                        and state.kv.sealed_kind == 8
                    ):
                        self.ext._resume_tail(state.kv, 256, 256)
                history.extend(output[indexed:])
                indexed = len(output)
                ids, parents, _ = self.draft.frontier(
                    state.draft, pending, capacity, history, completed
                )
            elif capacity > 1:
                ids, parents, _ = self.draft.branches(state.draft, pending, capacity)
            else:
                ids, parents = [], []
            edges = {(p, w): k for k, (p, w) in enumerate(zip(parents[1:], ids, strict=True), 1)}
            if len(edges) != len(ids) or len(ids) >= capacity:
                raise RuntimeError("Bad proposal geometry")
            check_cancel(cancel)
            t1 = now()
            tokens = [pending, *ids]
            width = len(tokens)
            rows[width] += 1
            multi = sampled and width > 1
            with self._verification_scope(parents, multi, width):
                if parents:
                    scores, features = self.engine.tree(state.kv, tokens, parents, self.taps)
                else:
                    scores, features = self.engine.forward([state.kv], [tokens], "all", self.taps)
                if scores.shape != (width, weights.VOCAB):
                    raise RuntimeError("Expected a full score row for each tree node")
                if sampled:
                    mx.eval(scores, features)
                else:
                    realised = self.checked_argmax(scores, features)
            check_cancel(cancel)
            t2 = now()
            if multi:
                positions = draw_positions(uniforms, len(output), width, parents)
                realised = self.ext.draw_rows(scores, positions, *params)
            elif sampled:
                realised = [self.ext.draw(scores[0], *params, float(uniforms[len(output)]))]

            path, block = [0], []
            while True:
                parent = path[-1]
                word = realised[parent]
                block.append(word)
                child = edges.get((parent, word))
                accepted += int(child is not None)
                if child is None or word in self.stop:
                    break
                path.append(child)
            proposed += len(ids)
            completed.append(len(block))
            output.extend(block)
            t3 = now()
            if _trace:
                _trace(scores, parents or [-1], realised, path)
            if parents:
                state.kv.select(path)
            else:
                state.kv.accept(1)
            state.draft.hidden = features[path[-1] : path[-1] + 1]
            state.draft.offset += len(block)
            mx.eval(state.draft.hidden)
            state.check()
            if state.kv.offset != len(prompt) + len(output) - 1:
                raise RuntimeError("Incorrect committed prefix")
            end = emit(block)
            timers.update(draft=t1 - t0, target=t2 - t1, sampling=t3 - t2, commit_notify=now() - t3)

        check_cancel(cancel)
        n = len(output)
        lane = dict(
            prompt=len(prompt),
            prompt_sha=token_digest(prompt),
            reuse=reused,
            new=len(prompt) - reused,
            seed=seed,
            ids=output,
            output_sha=token_digest(output),
            generated=n,
            ttft=first,
            thought=channels.thought,
            body=channels.body,
            elapsed=end,
            reason="stop" if output[-1] in self.stop else "length",
            decode=(n - 1) / (end - first) if n > 1 else None,
            proposed=proposed,
            accepted=accepted,
            calls=len(completed),
            target_kv_bytes=state.kv.bytes,
            prefix_kv_bytes=state.kv.prefix_bytes,
        )
        return dict(
            lanes=[lane],
            rows=dict(rows),
            timers=dict(timers),
            active=mx.get_active_memory(),
            peak=mx.get_peak_memory(),
        )

    def visible(self, ids):
        """Filter channel markers and hidden content before UTF-8 decoding."""
        inside = False
        for token in ids:
            if token in self.stop:
                break
            if token in (self.start_channel, self.end_channel):
                inside = token == self.start_channel
            elif not inside:
                yield token

    def text(self, ids):
        return self.tokenizer.decode(list(self.visible(ids)), skip_special_tokens=False)
