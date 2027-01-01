"""Exact reuse of a rendered text prefix in the Gemma tokenizer.

Check both complete templates on every turn. An indivisible, unnormalized
added token is a BPE boundary, including when it is embedded in user text.
The marker and its preceding text must be identical. The runtime's normal
prompt/owner checks on the resulting token IDs are still required.
"""

import json
from dataclasses import dataclass

END = "<turn|>"


@dataclass(frozen=True)
class Encoded:
    text: str
    ids: tuple


def supported(tok):
    b = getattr(tok, "backend_tokenizer", None)
    if (
        b is None
        or b.truncation
        or b.padding
        or getattr(b, "encode_special_tokens", False)
        or getattr(tok, "split_special_tokens", False)
        or type(b.model).__name__ != "BPE"
        or b.model.dropout is not None
        or b.normalizer is None
        or b.pre_tokenizer is None
        or b.post_processor is None
    ):
        return False
    if json.loads(b.normalizer.__getstate__()) != {
        "type": "Replace",
        "pattern": {"String": " "},
        "content": "▁",
    }:
        return False
    if json.loads(b.pre_tokenizer.__getstate__()) != {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": False,
    }:
        return False
    post = json.loads(b.post_processor.__getstate__())
    if post.get("type") != "TemplateProcessing" or post.get("single") != [
        {"Sequence": {"id": "A", "type_id": 0}}
    ]:
        return False
    special = b.get_added_tokens_decoder()
    # No added token can start before the delimiter and consume a
    # substring of it, or start inside the delimiter and continue past it.
    if 106 not in special or special[106].content != END:
        return False
    for item in special.values():
        x = item.content
        if (
            not item.special
            or item.lstrip
            or item.rstrip
            or item.normalized
            or item.single_word
            or not x.startswith("<")
            or not x.endswith(">")
            or "<" in x[1:]
            or ">" in x[:-1]
        ):
            return False
    return True


def encode_anchor(rt, text, saved):
    """The caller must establish supported(rt.tokenizer) and an atomic end."""
    tok = rt.tokenizer
    use = None
    for snapshot in saved:
        prior = getattr(snapshot, "encoding", None)
        if (
            snapshot is not None
            and snapshot.owner is rt
            and isinstance(prior, Encoded)
            and (use is None or len(use.text) < len(prior.text))
            and prior.text.endswith(END)
            and prior.ids[-1:] == (106,)
            and text.startswith(prior.text)
            and snapshot.prompt[: len(prior.ids)] == prior.ids
        ):
            use = prior

    def encode(buf):
        return tok.encode(buf, add_special_tokens=False) if buf else []

    ids = list(use.ids) + encode(text[len(use.text) :]) if use else encode(text)
    if ids[:1] != [rt.bos] or ids[1:2] == [rt.bos] or ids[-1:] != [106]:
        return None
    return Encoded(text, tuple(ids)), len(use.ids) if use else 0


def render_pair(rt, messages, thinking, saved):
    """Return None to delegate unknown contracts to the original renderer."""
    tok = rt.tokenizer
    if not supported(tok):
        return None
    if any(not isinstance(m["content"], str) for m in messages):
        raise ValueError("This runtime accepts text messages only")
    opts = dict(tokenize=False, enable_thinking=thinking)
    opened = tok.apply_chat_template(messages, add_generation_prompt=True, **opts)
    closed = tok.apply_chat_template(
        [*messages, dict(role="assistant", content="")], add_generation_prompt=False, **opts
    )
    marker = opened.rfind(END)
    if marker < 0:
        return None
    cut = marker + len(END)
    text = opened[:cut]
    if not closed.startswith(text):
        return None
    pair = encode_anchor(rt, text, saved)
    if pair is None:
        return None
    hint, used = pair
    ids = list(hint.ids)

    def encode(buf):
        return tok.encode(buf, add_special_tokens=False) if buf else []

    return ids + encode(opened[cut:]), ids + encode(closed[cut:]), hint, used
