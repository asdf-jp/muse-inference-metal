"""The same text request, tokenizer and snapshot lifecycle for CLI and HTTP."""

import math
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

from .dialogue import turn
from .runtime import PROFILES, Runtime, Sampling, TooLong, check_cancel
from .weights import LIMIT, VOCAB


def integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


@dataclass(frozen=True)
class Options:
    maximum: int = 2048
    seed: int | None = None
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 0

    def __post_init__(self):
        integer("max_tokens", self.maximum, 1, LIMIT)
        integer("top_k", self.top_k, 0, VOCAB)
        if self.seed is not None:
            integer("seed", self.seed, 0, 2**64 - 1)
        for name, value, high in (("temperature", self.temperature, 2), ("top_p", self.top_p, 1)):
            if (
                type(value) not in (float, int)
                or not 0 <= value <= high
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number from 0 to {high}")
            if value and value < 1e-6:
                raise ValueError(f"{name} must be at least 0.000001 when positive")
        if self.top_p == 0:
            raise ValueError("top_p must be positive")


@dataclass(frozen=True)
class Config:
    model: Path
    draft: Path
    profile: str = "standard"
    defaults: Options = field(default_factory=Options)
    context: int = LIMIT
    keep: int = 2
    cache_gib: int = 24
    queue: int = 4

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError("Expected standard or turbo")
        integer("context", self.context, 2, LIMIT)
        integer("keep", self.keep, 0, 32)
        integer("cache_gib", self.cache_gib, 1, 48)
        integer("queue", self.queue, 0, 32)


def validate_messages(messages):
    if type(messages) is not list or not messages:
        raise ValueError("Expected a nonempty messages array")
    want = "user"
    for i, message in enumerate(messages):
        if type(message) is not dict or set(message) != {"role", "content"}:
            raise ValueError("Each message must contain just role and content")
        content = message["content"]
        if type(content) is not str or (message["role"] != "assistant" and not content.strip()):
            raise ValueError("Expected nonempty text content")
        try:
            content.encode()
        except UnicodeError as e:
            raise ValueError("Invalid Unicode in message") from e
        role = message["role"]
        if i == 0 and role == "system":
            continue
        if role != want:
            raise ValueError("Use an optional system message, then alternating user and assistant")
        want = "assistant" if want == "user" else "user"
    if want != "assistant":
        raise ValueError("The last message must have role user")


@dataclass(frozen=True)
class ReplyStats:
    """Local accounting only. Public HTTP usage never includes content hashes."""

    prompt_sha: str
    output_sha: str
    render_s: float
    checkpoint_s: float
    calls: int
    accepted: int
    proposed: int
    peak: int


@dataclass(frozen=True)
class Reply:
    content: str
    reason: str
    prompt: int
    generated: int
    reused: int
    seed: int
    prefill_s: float = 0
    decode_s: float = 0
    stats: ReplyStats | None = None


class TextStream:
    """Buffer byte fallbacks across notifications, suppress non-visible channels."""

    def __init__(self, runtime, publish):
        self.rt = runtime
        self.hidden = False
        self.publish = publish
        self.sent = []
        self.pending = []

    def push(self, lane, ids):
        ready = 0
        for token in ids:
            if token in self.rt.stop:
                break
            if token in (self.rt.start_channel, self.rt.end_channel):
                self.hidden = token == self.rt.start_channel
            elif not self.hidden:
                self.pending.append(token)
                # Both pinned vocabularies map <0x00> through <0xFF> to
                # 238..493. ByteFallback decodes adjacent bytes *together*.
                # A later incomplete character can turn every previous byte
                # in this run into a replacement character, even after a valid
                # UTF-8 prefix. Only a non-byte or the final decode closes it.
                if not 238 <= token < 238 + 256:
                    ready = len(self.pending)
        if ready:
            part = self.rt.tokenizer.backend_tokenizer.decode(
                self.pending[:ready], skip_special_tokens=False
            )
            del self.pending[:ready]
            if part:
                self.sent.append(part)
                self.publish(part)

    def finish(self, text):
        visible = "".join(self.sent)
        if not text.startswith(visible):
            raise RuntimeError("Incremental and final decoding disagree")
        if len(visible) < len(text):
            # An output cap can land inside the final UTF-8 character.
            self.publish(text[len(visible) :])


class Inference:
    """Created, used and released on one worker thread. No process-wide session store."""

    def __init__(self, config):
        self.config = config
        self.rt = Runtime(config.model, config.draft, profile=config.profile)
        self.saved = OrderedDict()

    def clear(self, name):
        self.saved.pop(name, None)

    def _commit(self, name, checkpoint):
        # The most recent four prompts cover retries and branch points.
        # Count real backing buffers (including shared prefixes) once across
        # all sessions. Never discard a part of the submitted conversation.
        previous = [p for p in self.saved.get(name, ()) if p.prompt != checkpoint.prompt]
        new = self.saved.copy()
        new[name] = [checkpoint, *previous[:3]]
        new.move_to_end(name)
        while len(new) > self.config.keep:
            new.popitem(last=False)
        while new:
            caches = [
                state.kv
                for snapshots in new.values()
                for s in snapshots
                for state in (s, s.replay)
                if state is not None
            ]
            size = self.rt.ext.cache_storage(caches)["unique"]
            if size <= self.config.cache_gib << 30:
                break
            oldest = next(iter(new))
            snapshots = new[oldest]
            if snapshots[-1].replay is not None:
                # Prefer a reusable closed checkpoint to a duplicate prompt
                # marker. Never modify the old mapping before cancellation.
                new[oldest] = [*snapshots[:-1], replace(snapshots[-1], replay=None)]
            else:
                new[oldest] = snapshots[:-1]
            if not new[oldest]:
                del new[oldest]
        return new

    def reply(self, messages, options, name=None, *, ready=None, publish=None, cancel=None):
        check_cancel(cancel)
        validate_messages(messages)
        seed = secrets.randbits(64) if options.seed is None else options.seed
        output = TextStream(self.rt, publish) if publish else None

        def admitted(count):
            if count + options.maximum > self.config.context:
                raise TooLong(count, options.maximum, self.config.context)
            if ready:
                ready()

        checkpoint, result, cost = turn(
            self.rt,
            messages,
            options.maximum,
            ancestors=self.saved.get(name, ()),
            seeds=(seed,),
            cancel=cancel,
            sampling=Sampling(options.temperature, options.top_p, options.top_k),
            notify=output.push if output else None,
            on_prompt=admitted,
            retain_open=bool(name and self.config.keep),
        )
        (lane,) = result["lanes"]
        text = self.rt.text(lane["ids"])
        if output:
            output.finish(text)
        check_cancel(cancel)
        if name and self.config.keep:
            updated = self._commit(name, checkpoint)
            check_cancel(cancel)
            self.saved = updated
        return Reply(
            text,
            lane["reason"],
            lane["prompt"],
            lane["generated"],
            cost["reuse"],
            seed,
            cost["ttft"],
            lane["elapsed"] - lane["ttft"],
            ReplyStats(
                lane["prompt_sha"],
                lane["output_sha"],
                cost["tokenization"],
                cost["checkpoint_s"],
                lane["calls"],
                lane["accepted"],
                lane["proposed"],
                cost["peak"],
            ),
        )
